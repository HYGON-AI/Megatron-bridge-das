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

"""Document-aware QSA and THD packing for the HCU Qwen4 training example."""

from collections.abc import Callable
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor


class _Selection(Protocol):
    selected_bits: Tensor
    bits_per_row: int
    compress_ratio: int


def merge_rows(*rows: dict[str, Tensor]) -> dict[str, Tensor]:
    """Concatenate packed rows, retaining each document's positions and boundaries.

    Args:
        rows: CPU rows with shifted labels and physical (padded) THD boundaries.
    """
    if not rows:
        raise ValueError("Expected at least one packed row")
    out = {key: torch.cat([r[key] for r in rows], dim=-1) for key in ("tokens", "labels", "position_ids")}
    lengths = torch.cat([r["cu_seqlens_padded"].diff() for r in rows])
    out["cu_seqlens_padded"] = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    if out["cu_seqlens_padded"][-1] != out["tokens"].numel() or (lengths <= 0).any():
        raise ValueError("Invalid THD document boundaries")
    return out


def _tail_mask(selection: _Selection, *, start: int, end: int, limit: int) -> Tensor:
    bits = selection.selected_bits.view(-1, selection.bits_per_row)[start + limit : end]
    q = torch.arange(limit, end - start, device=bits.device).view(-1, 1)
    k = torch.arange(end - start, device=bits.device).view(1, -1)
    ratio = selection.compress_ratio
    blocks = k // ratio
    selected = (bits.long()[:, (blocks >> 3).flatten()] >> (blocks & 7)) & 1
    # The incomplete current block is visible without consuming the top-k budget.
    return (k <= q) & ((k >= (q + 1) // ratio * ratio) | selected.bool())


class PackedAttention:
    """Route complete documents to causal attention, retaining sparse QSA tails.

    Each instance belongs to a single rank processing one microbatch and its
    backward at a time. The same boundaries remain valid during recomputation.
    """

    def __init__(self, flash: Callable[..., Tensor], *, block_topk: int, ratio: int, scale: float) -> None:
        self._flash = flash
        self._scale = scale
        self._limit = (block_topk + 1) * ratio - 1
        self._bounds: list[int] = []
        self._cu: Tensor | None = None
        self.max_length = 0

    def begin(self, boundaries: Tensor, device: torch.device) -> Tensor:
        """Cache host document lengths and transfer the THD offsets once per forward."""
        self._bounds = boundaries.tolist()
        self.max_length = int(boundaries.diff().max())
        self._cu = boundaries.to(device=device, dtype=torch.int32)
        return self._cu

    def can_skip_indexer(self, hidden_states: Tensor) -> bool:
        """All visible blocks fit if the longest document fits the budget."""
        if not self._bounds or hidden_states.shape[0] != self._bounds[-1]:
            raise ValueError("Expected packed offsets for the active microbatch")
        return self.max_length <= self._limit

    def mixed(self, query: Tensor, key: Tensor, value: Tensor, selection: _Selection, is_thd: bool) -> Tensor:
        """Compute causal prefixes and replace only the rows with a sparse selection."""
        if not is_thd or self._cu is None or query.shape[0] != self._bounds[-1]:
            raise ValueError("Packed QSA requires THD inputs matching the active boundaries")
        causal = self._flash(
            query,
            key,
            value,
            self._cu,
            self._cu,
            self.max_length,
            self.max_length,
            dropout_p=0.0,
            softmax_scale=self._scale,
            causal=True,
        )
        # Concatenating disjoint slices routes gradients only to the chosen implementation.
        parts = []
        cursor = 0
        for start, end in zip(self._bounds, self._bounds[1:]):
            first = start + self._limit
            if end <= first:
                continue
            parts.append(causal[cursor:first])
            mask = _tail_mask(selection, start=start, end=end, limit=self._limit)
            q = query[first:end].transpose(0, 1)
            repeat = q.shape[0] // key.shape[1]
            k, v = [x[start:end].transpose(0, 1).repeat_interleave(repeat, dim=0) for x in (key, value)]
            for qi, mi in zip(q.split(256, dim=1), mask.split(256)):
                y = F.scaled_dot_product_attention(qi, k, v, attn_mask=mi, scale=self._scale)
                parts.append(y.transpose(0, 1))
            cursor = end
        parts.append(causal[cursor:])
        return torch.cat(parts).flatten(1)
