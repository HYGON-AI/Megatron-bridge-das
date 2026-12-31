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

Use the Qwen4 HCU patch shipped beside this example and Bridge's pinned Core.
Add Megatron-LM-das to PYTHONPATH for its hcu_megatron operators. Launch with
uv run python -m torch.distributed.run and pass --model, --data and --steps.
The training path requires the HCU builds of TileLang, fla_cuda and flash_attn
and PyTorch checkpoint support for early_stop. For example, on each node:

    uv run python -m torch.distributed.run --nnodes=2 --nproc_per_node=8 \
        --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
        examples_hcu/qwen4_35b_a3b/train_packed.py --model "$MODEL" --data "$DATA" --steps 12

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


if TYPE_CHECKING or __package__:
    from .packed_attention import PackedAttention, merge_rows
else:
    from packed_attention import PackedAttention, merge_rows

if TYPE_CHECKING:
    from megatron.bridge.models.qwen.modeling_qwen4_exp.model import Qwen4ExpHybridModel
    from megatron.bridge.models.qwen.modeling_qwen4_exp.model_config import Qwen4ExpModelConfig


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


def _optimize(net: "Qwen4ExpHybridModel", *, inverse_routing: bool) -> PackedAttention:
    from fla_cuda import chunk_gated_delta_rule
    from flash_attn import flash_attn_varlen_func
    from hcu_megatron.core.transformer.moe.packed_dispatcher import PackedAllToAllDispatcher

    if net.share_embeddings_and_output_weights or net.output_layer.bias is not None or net.config.mtp_num_layers:
        raise ValueError("The packed loss requires an untied, bias-free output head without MTP")
    if net.decoder.config.recompute_granularity is not None:
        raise ValueError("The packed example already checkpoints each layer")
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
        # Native GDN selects its training kernel via grad mode, including on the first pass.
        layer.forward = partial(checkpoint, layer.forward, use_reentrant=False, early_stop=False)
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
    from hcu_megatron.core.fusions.packed_linear_cross_entropy import packed_linear_cross_entropy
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
    layout = _optimize(net, inverse_routing=args.inverse_routing)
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
            cu = layout.begin(row["cu_seqlens_padded"], device)
            packed = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu,
                cu_seqlens_kv=cu,
                max_seqlen_q=layout.max_length,
                max_seqlen_kv=layout.max_length,
            )
            tokens = row["tokens"].to(device).view(1, -1)
            pos = row["position_ids"][0].to(device).view(1, -1)
            labels = row["labels"].to(device)
            with model.no_sync() if i + 1 < len(batch) else nullcontext():
                hidden = model(tokens, pos, None, packed_seq_params=packed, fp32_output=False)
                loss = packed_linear_cross_entropy(hidden.squeeze(1), weight, labels) / counts[1]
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


def main() -> None:
    """Run packed training with a fixed global batch of 32 rows on 16 ranks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen4 HF checkpoint directory")
    parser.add_argument("--data", type=Path, required=True, help="Directory of per-rank packed PyTorch tensor files")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=5e-7)
    parser.add_argument("--merge", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--inverse-routing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allocator-gib", type=float, help="Per-rank PyTorch caching allocator cap")
    args = parser.parse_args()
    if args.steps < 1 or args.lr <= 0:
        parser.error("steps and lr must be positive")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if args.allocator_gib is not None:
        fraction = args.allocator_gib * 2**30 / torch.cuda.get_device_properties(device).total_memory
        if not 0 < fraction <= 1:
            parser.error("allocator-gib must fit on a single device")
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    logging.basicConfig(level=logging.INFO)
    _LOG.setLevel(logging.INFO)
    dist.init_process_group("nccl")
    try:
        if dist.get_world_size() != 16:
            raise ValueError("This BW1101 example expects two nodes with eight ranks each")
        with _checkpoint_path(args.model) as path:
            _train(args, path, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
