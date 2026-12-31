"""CPU checks for the Qwen4 packed training example."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from examples_hcu.qwen4_35b_a3b.packed_attention import PackedAttention, merge_rows


def _dense(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
    keys, values = [x.repeat_interleave(2, dim=1).transpose(0, 1) for x in (k, v)]
    return F.scaled_dot_product_attention(q.transpose(0, 1), keys, values, attn_mask=mask).transpose(0, 1)


def _causal(q: Tensor, k: Tensor, v: Tensor, cu: Tensor, *_args: object, **_kwargs: object) -> Tensor:
    doc = torch.repeat_interleave(torch.arange(len(cu) - 1), cu.diff())
    return _dense(q, k, v, (doc[:, None] == doc[None, :]).tril())


@pytest.mark.unit
def test_merge_preserves_positions() -> None:
    row = dict(
        tokens=torch.arange(5),
        labels=torch.tensor([1, -100, 2, 3, -100]),
        position_ids=torch.tensor([[0, 1, 0, 1, 2]]).expand(3, 5),
        cu_seqlens_padded=torch.tensor([0, 2, 5]),
    )
    merged = merge_rows(row, row)
    assert merged["cu_seqlens_padded"].tolist() == [0, 2, 5, 7, 10]
    for key in ("tokens", "labels", "position_ids"):
        torch.testing.assert_close(merged[key], torch.cat([row[key], row[key]], dim=-1))
    with pytest.raises(ValueError, match="boundaries"):
        merge_rows(dict(row, cu_seqlens_padded=torch.tensor([0, 5, 4])))


@pytest.mark.unit
@pytest.mark.parametrize("length", [15, 16, 43, 277])
def test_sparse_tail_forward_backward(length: int) -> None:
    # Three full 4-token blocks plus a three-token partial block fit without selection.
    layout = PackedAttention(_causal, block_topk=3, ratio=4, scale=8**-0.5)
    lengths = torch.tensor([5, length, 9, length])
    total = int(lengths.sum())
    bounds = F.pad(lengths.cumsum(0), (1, 0))
    layout.begin(bounds, torch.device("cpu"))
    assert layout.can_skip_indexer(torch.empty(total, 1, 8)) == (length <= 15)
    doc = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
    pos = torch.arange(total) - bounds[doc]
    generator = torch.Generator().manual_seed(42)
    width = (int(lengths.max()) // 4 + 8) // 8
    bits = torch.randint(0, 256, (total, width), dtype=torch.uint8, generator=generator)
    bits[pos < 15] = 255
    selection = SimpleNamespace(selected_bits=bits, bits_per_row=width, compress_ratio=4)
    # Direct document-wise causal mask, with one always-selected complete block.
    bits[:, 0] |= 1
    block = pos // 4
    visible = ((bits[:, block // 8].long() >> (block % 8)) & 1).bool()
    tail = pos[None, :] >= (pos[:, None] + 1) // 4 * 4
    expected_mask = (doc[:, None] == doc[None, :]).tril() & (tail | visible)
    inputs = [torch.randn(total, h, 8, dtype=torch.double, requires_grad=True, generator=generator) for h in (2, 1, 1)]
    q, k, v = inputs
    expected = _dense(q, k, v, expected_mask).flatten(1)
    actual = layout.mixed(q, k, v, selection, True)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn(actual.shape, dtype=actual.dtype, generator=generator)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
    )


@pytest.mark.unit
def test_read_rows_rejects_supervised_padding(tmp_path: Path) -> None:
    from examples_hcu.qwen4_35b_a3b.train_packed import _read_rows

    path = tmp_path / "0.pt"
    row = dict(
        tokens=torch.arange(6),
        labels=torch.tensor([1, 2, -100, 3, -100, -100]),
        position_ids=torch.tensor([[0, 1, 2, 0, 1, 2]]).expand(3, 6),
        cu_seqlens=torch.tensor([0, 2, 5]),
        cu_seqlens_padded=torch.tensor([0, 3, 6]),
    )
    torch.save([row, row], path)
    rows = _read_rows(path, steps=1, vocab=6)
    assert len(rows) == 2
    row["labels"][2] = 4
    torch.save([row, row], path)
    with pytest.raises(ValueError, match="padding"):
        _read_rows(path, steps=1, vocab=6)


@pytest.mark.unit
def test_training_modes() -> None:
    from examples_hcu.qwen4_35b_a3b.train_packed import _parse_args

    args = ["--data", "data", "--steps", "12", "--model", "model"]
    baseline = _parse_args([*args, "--mode", "baseline"])
    optimized = _parse_args([*args, "--mode", "optimized"])
    assert not baseline.merge and not baseline.inverse_routing
    assert optimized.merge and optimized.inverse_routing
    assert baseline.lr == optimized.lr
    for flag in ("--merge", "--inverse-routing"):
        with pytest.raises(SystemExit):
            _parse_args([*args, "--mode", "baseline", flag])


@pytest.mark.unit
@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool) -> None:
    from examples_hcu.qwen4_35b_a3b.train_packed import _model_path

    monkeypatch.setenv("LOCAL_HF_PATH", "other-model")
    config: dict[str, object] = {
        "model_type": "qwen4_moe" if legacy else "qwen4_exp",
        "text_config": {},
        "vision_config": {},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    weight = tmp_path / "model.safetensors"
    weight.touch()
    with (
        pytest.raises(RuntimeError, match="load failed"),
        _model_path(tmp_path) as path,
    ):
        assert "LOCAL_HF_PATH" not in os.environ
        assert (path != tmp_path) == legacy
        assert json.loads((path / "config.json").read_text())["model_type"] == "qwen4_exp"
        assert (path / weight.name).samefile(weight)
        raise RuntimeError("load failed")
    assert os.environ["LOCAL_HF_PATH"] == "other-model"
    assert json.loads((tmp_path / "config.json").read_text()) == config
    if legacy:
        assert not path.exists()
