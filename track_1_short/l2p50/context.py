"""Join candidate IDs to suffix counts and lexical-overlap evidence."""

import torch
import triton
import triton.language as tl
from track_1_short.l2p50.features import _pack
from track_1_short.config import SCORE_COLUMNS


@triton.jit
def _counts(
    IDS,
    DATA,
    AUX,
    MAP,
    WIDTH: tl.constexpr,
    N,
    K: tl.constexpr,
    S: tl.constexpr,
    BASE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = j // 192
    lev = j // 48 % 4
    code = tl.load(DATA + row * S + BASE + lev * 52 + 4 + j % 48, row < N, other=-1)
    token = code & 65535
    p = row * K + tl.load(MAP + row * WIDTH + (token & (WIDTH - 1)), row < N, other=0).to(tl.int32)
    ok = (code >= 0) & (tl.load(IDS + p, row < N, other=-1) == token)
    tl.store(AUX + lev * N * K + p, code >> 16, ok)


@triton.jit
def _context(
    DATA,
    IDS,
    BUFFER,
    META,
    MAP,
    WIDTH: tl.constexpr,
    N,
    K: tl.constexpr,
    S: tl.constexpr,
    BASE: tl.constexpr,
    M: tl.constexpr,
    T,
    CC,
    P,
):
    i = tl.program_id(0)
    row = i // 3
    level = i % 3
    head = DATA + row * S
    h = head + BASE + level * 52
    n = tl.load(h)
    if n <= 0:
        return
    a = tl.arange(0, M)
    ref = head + BASE + 208 + tl.where(level == 0, 0, tl.where(level == 1, 128, 216)) * 2
    width = tl.where(level == 0, 128, tl.where(level == 1, 88, 48))
    slot = tl.load(ref + a * 2, a < width, other=-1)
    values = tl.load(ref + a * 2 + 1, a < width, other=0)
    y = slot & 65535
    pos = row * K + tl.load(MAP + row * WIDTH + (y & (WIDTH - 1))).to(tl.int32)
    valid = slot >= 0
    keep = valid & (tl.load(IDS + pos) == y)
    before = (tl.load(h + 3) >> 20).to(tl.float32)
    length = ((slot >> 16) & 127).to(tl.float32)
    words = (values & 127).to(tl.float32)
    rare = ((values >> 7) & 2047).to(tl.float32)
    local = (values >> 18).to(tl.float32)
    phrase = (slot >> 23).to(tl.float32)
    den = tl.rsqrt(tl.maximum(1.0, before * length))
    cosine = tl.minimum(20.0, rare * den * CC)
    score = tl.minimum(24.0, local * T + phrase * P)
    # Discount the most common words and upweight recent overlaps.
    weight = tl.where(valid, tl.exp(score), 0.0)
    weight = weight / tl.maximum(1.0, tl.sum(weight, axis=0))
    align = tl.where(valid, tl.exp(cosine), 0.0)
    align = align / tl.maximum(1.0, tl.sum(align, axis=0))
    p = BUFFER + level * 9 * N * K + pos
    tl.atomic_add(p, 1.0, keep, sem="relaxed")
    tl.atomic_add(p + N * K, score, keep, sem="relaxed")
    tl.atomic_max(p + 2 * N * K, score, keep, sem="relaxed")
    tl.atomic_add(p + 3 * N * K, weight, keep, sem="relaxed")
    tl.atomic_max(p + 4 * N * K, cosine, keep, sem="relaxed")
    tl.atomic_add(p + 5 * N * K, cosine, keep, sem="relaxed")
    tl.atomic_add(p + 6 * N * K, align, keep, sem="relaxed")
    tl.atomic_max(p + 7 * N * K, phrase, keep, sem="relaxed")
    tl.atomic_max(p + 8 * N * K, words * den, keep, sem="relaxed")
    tl.store(META + i * 4, tl.sum(valid.to(tl.float32), 0))
    tl.store(META + i * 4 + 1, tl.max(tl.where(valid, score, 0.0), 0))
    tl.store(META + i * 4 + 2, tl.max(tl.where(valid, cosine, 0.0), 0))
    tl.store(META + i * 4 + 3, tl.max(tl.where(valid, score, 0.0), 0) * 0.15)


@triton.jit
def _mix(
    OUT, DATA, COUNTS, BUFFER, META, N, K: tl.constexpr, S: tl.constexpr, BASE: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0)
    i = tl.program_id(1) * B + tl.arange(0, B)
    pos = row * K + i
    h = DATA + row * S + BASE
    vals = ()
    zeros = tl.full((B,), 0.0, tl.float32)
    for lev in tl.static_range(4):
        n = tl.maximum(0, tl.load(h + lev * 52))
        p = tl.maximum(0, tl.load(h + lev * 52 + 1))
        q = tl.maximum(0, tl.load(h + lev * 52 + 2))
        take = tl.maximum(1, p & 65535).to(tl.float32)
        distinct = (p >> 16).to(tl.float32)
        best = (q & 65535).to(tl.float32)
        single = (q >> 16).to(tl.float32)
        cnt = tl.load(COUNTS + lev * N * K + pos).to(tl.float32)
        vals += (
            (cnt > 0.0).to(tl.float32),
            tl.log(1.0 + cnt) * 0.5,
            tl.sqrt(cnt / take) * 2,
            tl.log(1.0 + n) * 0.16,
            best / take,
            distinct / take,
            single / take,
            tl.sqrt(cnt / tl.maximum(best, 1.0)),
        )
    for lev in tl.static_range(3):
        data = BUFFER + lev * 9 * N * K + pos
        num = tl.load(data)
        den = tl.maximum(1.0, num)
        m = META + row * 12 + lev * 4
        size = tl.load(m)
        vals += (
            tl.log(1.0 + num) * 0.5,
            num / tl.maximum(1.0, size) * 2.0,
            tl.load(data + N * K) / den * 0.25,
            tl.load(data + 2 * N * K) * 0.25,
            tl.log(1.0 + tl.load(data + 3 * N * K) * 64) * 0.4,
            tl.load(data + 4 * N * K) * 0.25,
            tl.load(data + 5 * N * K) / den * 0.25,
            tl.log(1.0 + tl.load(data + 6 * N * K) * 64) * 0.4,
            tl.load(data + 7 * N * K) * 0.04,
            tl.load(data + 8 * N * K) * 2.5,
        )
    vals += (tl.load(META + row * 12 + 3) * 2.0, tl.load(META + row * 12 + 7) * 2.0)
    out = ()
    for j in tl.static_range(64):
        out += ((vals[j] + zeros).to(tl.bfloat16),)
    idx = tl.arange(0, B * 64)
    tl.store(OUT + (row * K + tl.program_id(1) * B) * 192 + idx // 64 * 192 + 64 + idx % 64, _pack(out, B, 64))


def add_context(x, winners, extra, mapping):
    """Fill features 64 to 127 from the four histograms and three sets of individual votes."""
    n, K = winners.shape
    S = extra.size(1)
    assert S == SCORE_COLUMNS and extra.is_contiguous()
    counts = winners.new_zeros((4, n, K), dtype=torch.int16)
    _counts[(triton.cdiv(n * 192, 256),)](winners, extra, counts, mapping, mapping.size(1), n, K, S, 156, 256)
    buf = x.new_zeros((3, 9, n, K), dtype=torch.float32)
    meta = x.new_zeros((n, 3, 4), dtype=torch.float32)
    _context[(3 * n,)](
        extra, winners, buf, meta, mapping, mapping.size(1), n, K, S, 156, 128, 0.028, 2.8, 0.045, num_warps=4
    )
    B = min(128, K)
    _mix[(n, K // B)](x, extra, counts, buf, meta, n, K, S, 156, B, num_warps=4)
