"""Join packed prefix votes with shortlisted candidates on the GPU."""

import triton
import triton.language as tl

from track_1_short.config import PREFIX_BASE, PREFIX_WORDS, SCORE_COLUMNS


@triton.jit
def _promote(TAGS, DATA, P: tl.constexpr, M: tl.constexpr, S: tl.constexpr, BASE: tl.constexpr, CUT: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, M)
    block = DATA + row * S + BASE
    ids = tl.load(block + i)
    # Byte 16 is the gap to the best single hit, in tenths of a point.
    gap = tl.load(block + M + i * 8 + 4) & 255
    valid = (ids >= 0) & (gap <= CUT)
    w = tl.where(valid, ids, 0)
    tl.atomic_or(TAGS + row * P + (w & (P - 1)), 1 << (w // P), valid, sem="relaxed")


@triton.jit
def _insert(X, IDS, MAP, DATA, K: tl.constexpr, P: tl.constexpr, M: tl.constexpr, S: tl.constexpr, BASE: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, M)
    block = DATA + row * S + BASE
    word = tl.load(block + i)
    slot = tl.load(MAP + row * P + (word & (P - 1))).to(tl.int32)
    pos = row * K + slot
    valid = (word >= 0) & (tl.load(IDS + pos) == word)
    j = tl.arange(0, 32)
    packed = tl.load(block + M + i[:, None] * 8 + j[None, :] // 4)
    byte = (packed >> (8 * (j[None, :] % 4))) & 255
    tl.store(X + pos[:, None] * 192 + 64 + j[None, :], byte.to(tl.float32) * .025, valid[:, None])


def promote(tags, full):
    n, buckets = tags.shape
    assert full.shape == (n, SCORE_COLUMNS) and full.is_contiguous()
    _promote[(n,)](tags, full, buckets, PREFIX_WORDS, SCORE_COLUMNS, PREFIX_BASE, 40, num_warps=2)


def add_prefix(x, winners, mapping, full):
    n, k = winners.shape
    assert x.shape == (n, k, 192) and full.shape == (n, SCORE_COLUMNS)
    x[:, :, 64:96].zero_()
    _insert[(n,)](x, winners, mapping, full, k, mapping.size(1), PREFIX_WORDS, SCORE_COLUMNS, PREFIX_BASE, num_warps=4)
