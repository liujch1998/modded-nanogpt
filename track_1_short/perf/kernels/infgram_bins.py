"""Classify a method-5 lookup by match length, available suffixes and the size of the largest vote."""
import torch
import triton
import triton.language as tl

from track_1_short.config import HINT_COLUMNS

NUM_CLASSES = 8 * 5 * 5


@triton.jit
def _classify(IDS, OUT, N, STRIDE: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, 32)
    meta = tl.load(IDS + row * STRIDE + 20, row < N, other=0)
    length, available = meta // 33, meta % 33
    tokens = tl.load(IDS + row[:, None] * STRIDE + k[None, :], (row[:, None] < N) & (k[None, :] < 20), other=-1)
    votes = tl.sum((tokens[:, :, None] == tokens[:, None, :]).to(tl.int32), 2)
    top = tl.max(tl.where(k[None, :] < 20, votes, 0), 1)

    length_bin = tl.full((ROWS,), 0, tl.int32)
    count_bin = tl.full((ROWS,), 0, tl.int32)
    vote_bin = tl.full((ROWS,), 0, tl.int32)
    for edge in tl.static_range(0, 7):
        length_bin += (length >= (3, 4, 5, 6, 8, 12, 20)[edge]).to(tl.int32)
    for edge in tl.static_range(0, 4):
        count_bin += (available >= (2, 3, 6, 16)[edge]).to(tl.int32)
        vote_bin += (top >= (6, 10, 15, 20)[edge]).to(tl.int32)
    tl.store(OUT + row, (length_bin * 5 + count_bin) * 5 + vote_bin, row < N)


@torch.library.custom_op("nanogpt::infgram_class", mutates_args=())
def infgram_class(ids: torch.Tensor) -> torch.Tensor:
    assert ids.is_contiguous() and ids.dtype == torch.int32 and ids.size(1) == HINT_COLUMNS
    out = ids.new_empty(ids.size(0), dtype=torch.int64)
    _classify[(triton.cdiv(ids.size(0), 4),)](ids, out, ids.size(0), ids.size(1), 4, num_warps=4)
    return out


@infgram_class.register_fake
def _(ids):
    return ids.new_empty(ids.size(0), dtype=torch.int64)
