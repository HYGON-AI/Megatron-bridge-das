# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Train Qwen4-35B-A3B text on two BW1101 nodes with eight HCUs each.

Use a clean Bridge checkout and its pinned Core. Both modes checkpoint layers
with PyTorch (early_stop=False). The baseline uses the original model and
operators. Only the optimized mode requires Megatron-LM-das on PYTHONPATH
and HCU builds of TileLang, fla_cuda and flash_attn. On each node run:

    uv run python -m torch.distributed.run --nnodes=2 --nproc_per_node=8 \
        --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
        examples_hcu/qwen4_35b_a3b/train_packed.py --mode baseline --model "$MODEL" --data "$DATA" --steps 12

Each rank reads <rank>.pt, a list of CPU tensor dictionaries. Each row has
tokens, shifted labels (-100 for ignored positions), position_ids [3, T],
cu_seqlens and cu_seqlens_padded. Physical offsets include right padding.
"""

import argparse
import json
import logging
import os
import time
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Iterator

import torch
import torch.distributed as dist
from torch import Tensor
from torch.utils.checkpoint import checkpoint


if TYPE_CHECKING:
    from megatron.bridge.models.qwen.modeling_qwen4_exp.model import Qwen4ExpHybridModel
    from megatron.bridge.models.qwen.modeling_qwen4_exp.model_config import Qwen4ExpModelConfig

    from .packed_attention import PackedAttention


_LOG = logging.getLogger(__name__)
_ROW_LENGTH = 8192


@contextmanager
def _checkpoint_path(path: Path) -> Iterator[Path]:
    """Expose legacy MoE checkpoints to Transformers without editing the original files."""
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") != "qwen4_moe":
        yield path
        return
    config.update(model_type="qwen4_exp", architectures=["Qwen4ExpForConditionalGeneration"])
    config["text_config"]["model_type"] = "qwen4_exp_text"
    config["vision_config"]["model_type"] = "qwen4_exp_vision"
    with TemporaryDirectory(prefix="qwen4-text-") as directory:
        alias = Path(directory)
        for f in path.glob("*.safetensors*"):
            (alias / f.name).symlink_to(f.resolve())
        (alias / "config.json").write_text(json.dumps(config))
        yield alias


@contextmanager
def _model_path(path: Path) -> Iterator[Path]:
    """Keep the optional HCU local-path override from bypassing the selected checkpoint."""
    with _checkpoint_path(path) as checkpoint_path:
        previous = os.environ.pop("LOCAL_HF_PATH", None)
        try:
            yield checkpoint_path
        finally:
            if previous is not None:
                os.environ["LOCAL_HF_PATH"] = previous


def _configure(cfg: "Qwen4ExpModelConfig", *, merge: bool) -> None:
    cfg.bf16 = True
    cfg.params_dtype = cfg.pipeline_dtype = torch.bfloat16
    cfg.tensor_model_parallel_size = cfg.expert_tensor_parallel_size = 1
    cfg.pipeline_model_parallel_size = cfg.context_parallel_size = 1
    cfg.expert_model_parallel_size = 8
    cfg.sequence_parallel = False
    cfg.seq_length = _ROW_LENGTH * (2 if merge else 1)
    cfg.ple_embedding_sharding = "ep"
    cfg.ple_freeze_ngram_embeddings = True
    cfg.perform_initialization = False
    cfg.moe_aux_loss_coeff = 0.0
    cfg.moe_router_load_balancing_type = "none"
    cfg.moe_token_dispatcher_type = "alltoall"
    cfg.moe_grouped_gemm = True
    cfg.moe_shared_expert_overlap = False
    # Avoid the fused routing/permutation combination that corrupts alternating rows on BW1101.
    cfg.moe_permute_fusion = cfg.moe_router_fusion = False
    cfg.bias_activation_fusion = True
    cfg.gradient_accumulation_fusion = False
    cfg.gdn_pre_gated_delta_rule_fusion = False
    cfg.cross_entropy_loss_fusion = False
    cfg.calculate_per_token_loss = True
    cfg.finalize()
    if cfg.num_layers != 40 or cfg.num_moe_experts != 256 or cfg.moe_router_topk != 8:
        raise ValueError("This recipe expects Qwen4-35B-A3B with 40 layers and 256 top-8 experts")


def _optimize(net: "Qwen4ExpHybridModel", *, inverse_routing: bool) -> "PackedAttention":
    if TYPE_CHECKING or __package__:
        from .packed_attention import PackedAttention
    else:
        from packed_attention import PackedAttention

    from fla_cuda import chunk_gated_delta_rule
    from flash_attn import flash_attn_varlen_func
    from hcu_megatron.core.transformer.moe.packed_dispatcher import PackedAllToAllDispatcher

    if net.share_embeddings_and_output_weights or net.output_layer.bias is not None or net.config.mtp_num_layers:
        raise ValueError("The packed loss requires an untied, bias-free output head without MTP")
    # Return the normalized decoder output. Keep the original DDP-owned vocabulary
    # parameter for the compact projection and its optimizer state.
    net.post_process = False
    layout = None
    for layer in net.decoder.layers:
        attn = layer.self_attention
        if hasattr(attn, "gated_delta_rule"):
            attn.gated_delta_rule = chunk_gated_delta_rule
        else:
            if attn.config.qsa_force_sparse or attn.config.attention_dropout:
                raise ValueError("Packed QSA requires zero attention dropout and automatic block selection")
            if layout is None:
                layout = PackedAttention(
                    flash_attn_varlen_func,
                    block_topk=attn.indexer.block_topk,
                    ratio=attn.indexer.compress_ratio,
                    scale=attn.core_attention.softmax_scale,
                )
            attn._can_skip_indexer = layout.can_skip_indexer
            attn.core_attention._flex_forward = layout.mixed
        if inverse_routing:
            moe = layer.mlp
            moe.token_dispatcher = PackedAllToAllDispatcher(
                moe.num_local_experts, moe.local_expert_indices, config=moe.config, pg_collection=net.pg_collection
            )
    if layout is None:
        raise ValueError("Expected Qwen sparse attention layers")
    return layout


def _read_rows(path: Path, *, steps: int, vocab: int) -> list[dict[str, Tensor]]:
    rows: list[dict[str, Tensor]] = torch.load(path, map_location="cpu", weights_only=True)
    if len(rows) < 2 * steps:
        raise ValueError(f"{path} needs two packed rows per step")
    rows = rows[: 2 * steps]
    for row in rows:
        t = row["tokens"].numel()
        offsets, physical = row["cu_seqlens"], row["cu_seqlens_padded"]
        labels = row["labels"]
        if (
            not 0 < t <= _ROW_LENGTH
            or offsets.ndim != 1
            or offsets.numel() < 2
            or offsets.dtype not in (torch.int32, torch.int64)
            or physical.dtype not in (torch.int32, torch.int64)
            or row["tokens"].shape != (t,)
            or labels.shape != (t,)
            or row["position_ids"].shape != (3, t)
            or offsets.shape != physical.shape
            or offsets[0] != 0
            or physical[0] != 0
            or physical[-1] != t
            or (offsets.diff() <= 0).any()
            or (offsets.diff() > physical.diff()).any()
        ):
            raise ValueError(f"Invalid packed layout in {path}")
        if labels.dtype != torch.long or ((labels != -100) & ((labels < 0) | (labels >= vocab))).any():
            raise ValueError(f"Invalid target IDs in {path}")
        for start, end, length in zip(physical[:-1], physical[1:], offsets.diff()):
            if (labels[start + length : end] != -100).any():
                raise ValueError("Right padding must use ignored labels")
        if "loss_mask" in row and not torch.equal(row["loss_mask"].bool(), labels != -100):
            raise ValueError("Expected ignored labels to match the loss mask")
    return rows


def _train(args: argparse.Namespace, path: Path, device: torch.device) -> None:
    if args.mode == "optimized":
        from hcu_megatron.core.fusions.packed_linear_cross_entropy import packed_linear_cross_entropy

        if TYPE_CHECKING or __package__:
            from .packed_attention import merge_rows
        else:
            from packed_attention import merge_rows

    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from megatron.core.packed_seq_params import PackedSeqParams

    from megatron.bridge import AutoBridge

    bridge = AutoBridge.from_hf_pretrained(str(path), text_only=True, torch_dtype=torch.bfloat16)
    cfg = bridge.get_model_config()
    _configure(cfg, merge=args.merge)
    ddp = DistributedDataParallelConfig(
        grad_reduce_in_fp32=False,
        use_distributed_optimizer=True,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
    )
    models = bridge.get_model(cfg, load_weights=True, ddp_config=ddp, wrap_with_ddp=True)
    model = models[0]
    net = model.module.module
    if net.decoder.config.recompute_granularity is not None:
        raise ValueError("The packed example already checkpoints each layer")
    layout = _optimize(net, inverse_routing=args.inverse_routing) if args.mode == "optimized" else None
    # Use the same activation memory policy in both modes. Native GDN chooses
    # its training kernel via grad mode, including on the first pass.
    for layer in net.decoder.layers:
        layer.forward = partial(checkpoint, layer.forward, use_reentrant=False, early_stop=False)
    weight = net.output_layer.weight
    opt_cfg = OptimizerConfig(
        optimizer="adam",
        lr=args.lr,
        min_lr=args.lr,
        weight_decay=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_distributed_optimizer=True,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        clip_grad=1.0,
    )
    optimizer = get_megatron_optimizer(opt_cfg, models)
    model.train()
    rank = dist.get_rank()
    rows = _read_rows(args.data / f"{rank}.pt", steps=args.steps, vocab=weight.size(0))
    if rank == 0:
        _LOG.info("mode=%s merge=%s inverse_routing=%s", args.mode, args.merge, args.inverse_routing)
        _LOG.info("model=%s dispatcher=%s", type(net), type(net.decoder.layers[0].mlp.token_dispatcher))
    torch.cuda.empty_cache()
    for step in range(1, args.steps + 1):
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.zero_grad_buffer()
        optimizer.zero_grad()
        batch = rows[2 * step - 2 : 2 * step]
        counts = torch.tensor(
            [
                sum(int(r["cu_seqlens"][-1]) for r in batch),
                sum(int((r["labels"] != -100).sum()) for r in batch),
                sum(r["tokens"].numel() for r in batch),
                sum(r["cu_seqlens"].numel() - 1 for r in batch),
            ],
            device=device,
            dtype=torch.long,
        )
        dist.all_reduce(counts)
        if counts[1].item() == 0:
            raise ValueError("No labeled tokens in the global batch")
        total = torch.zeros((), device=device)
        if args.merge:
            batch = [merge_rows(*batch)]
        for i, row in enumerate(batch):
            bounds = row["cu_seqlens_padded"]
            if layout is None:
                cu = bounds.to(device=device, dtype=torch.int32)
                max_length = int(bounds.diff().max())
            else:
                cu = layout.begin(bounds, device)
                max_length = layout.max_length
            packed = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu,
                cu_seqlens_kv=cu,
                max_seqlen_q=max_length,
                max_seqlen_kv=max_length,
            )
            tokens = row["tokens"].to(device).view(1, -1)
            pos = row["position_ids"][0].to(device).view(1, -1)
            labels = row["labels"].to(device)
            with model.no_sync() if i + 1 < len(batch) else nullcontext():
                if layout is None:
                    # Core's vocabulary-parallel loss needs valid class IDs even
                    # where the caller discards the loss.
                    targets = labels.clamp_min(0).view(1, -1)
                    losses = model(tokens, pos, None, labels=targets, packed_seq_params=packed)
                    loss_sum = (losses.float().view(-1) * (labels != -100)).sum()
                else:
                    hidden = model(tokens, pos, None, packed_seq_params=packed, fp32_output=False)
                    loss_sum = packed_linear_cross_entropy(hidden.squeeze(1), weight, labels)
                loss = loss_sum / counts[1]
                total += loss.detach()
                loss.backward()
        model.finish_grad_sync()
        ok, norm, _ = optimizer.step()
        dist.all_reduce(total)
        dist.barrier()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not ok or not torch.isfinite(total) or not norm > 0:
            raise RuntimeError(f"Invalid update at step {step}")
        if rank == 0:
            n, labeled, physical, docs = counts.tolist()
            metrics = dict(
                step=step,
                seconds=elapsed,
                tokens=n,
                labels=labeled,
                pad=physical - n,
                docs=docs,
                loss=total.item(),
                grad=float(norm),
                tps=n / elapsed,
                max_alloc=torch.cuda.max_memory_allocated() / 2**30,
            )
            _LOG.info("STEP %s", json.dumps(metrics))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen4 HF checkpoint directory")
    parser.add_argument("--data", type=Path, required=True, help="Directory of per-rank packed PyTorch tensor files")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--mode", choices=["baseline", "optimized"], default="optimized")
    parser.add_argument("--lr", type=float, default=5e-7)
    parser.add_argument("--merge", action=argparse.BooleanOptionalAction)
    parser.add_argument("--inverse-routing", action=argparse.BooleanOptionalAction)
    parser.add_argument("--allocator-gib", type=float, help="Per-rank PyTorch caching allocator cap")
    args = parser.parse_args(argv)
    if args.mode == "baseline" and (args.merge or args.inverse_routing):
        parser.error("row merging and inverse routing require --mode optimized")
    if args.merge is None:
        args.merge = args.mode == "optimized"
    if args.inverse_routing is None:
        args.inverse_routing = args.mode == "optimized"
    if args.steps < 1 or args.lr <= 0:
        parser.error("steps and lr must be positive")
    if args.allocator_gib is not None and args.allocator_gib <= 0:
        parser.error("allocator-gib must be positive")
    return args


def main() -> None:
    """Run packed training with a fixed global batch of 32 rows on 16 ranks."""
    args = _parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if args.allocator_gib is not None:
        fraction = args.allocator_gib * 2**30 / torch.cuda.get_device_properties(device).total_memory
        if not 0 < fraction <= 1:
            raise ValueError("allocator-gib must fit on a single device")
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.manual_seed(1234)
    logging.basicConfig(level=logging.INFO)
    _LOG.setLevel(logging.INFO)
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 16:
            raise ValueError("This BW1101 example expects two nodes with eight ranks each")
        with _model_path(args.model) as path:
            _train(args, path, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
