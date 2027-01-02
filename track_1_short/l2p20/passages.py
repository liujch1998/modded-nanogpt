"""Index the words between an earlier matching anchor and a proposed continuation.

A block of the query contains observed inputs, ending at the prediction
position. Its counterpart in the index stops before the proposed word.
Two sets of 64 bits summarize each span. Compare their intersections
against the random-collision baseline before combining them with the
alignment evidence. Neither hash selects a next word.
"""

import torch
import triton
import triton.language as tl
from track_1_short.config import REFERENCE_BASE, REFERENCE_COUNT, REFERENCE_HORIZON
from track_1_short.l2p50.features import _pack
from triton.language.extra.cuda import libdevice

START_COL = tl.constexpr(REFERENCE_BASE)
GROUP = tl.constexpr(4)
WINDOW = tl.constexpr(128)
ROLLING = tl.constexpr(0)
CUT = -3.2
SECOND_CUT = -2.7

# For frequent words, require a two-token match far from both anchors
# and away from the same-offset diagonal.
COMMON = tl.constexpr(-1.33)
NEAR = tl.constexpr(64)
BAND = tl.constexpr(6)


@triton.jit
def _pair_filter(
    WORDS,
    DOC,
    FLAGS,
    BASE,
    LIST,
    COUNTER,
    START,
    STEPS,
    DELTA,
    PRIOR,
    X: tl.constexpr,
    B: tl.constexpr,
    PLANES: tl.constexpr,
):
    # A query token's 32 possible positions share a word of the filter.
    # Masked loads never examine an anchor at or after the row.
    row = tl.program_id(0)
    t = tl.program_id(1) * X + tl.arange(0, X)
    lag = t // PLANES + 1
    here = START + row
    anchor = here - lag
    doc = tl.load(DOC + anchor, anchor >= 0, other=-1)
    good = (lag <= STEPS) & (anchor >= 0) & (doc == tl.load(DOC + here))
    key = tl.load(WORDS + here) & (B - 1)
    at = (anchor - BASE) * (B * PLANES + 1) + (t % PLANES) * B + key
    hits = tl.load(FLAGS + at, good, other=0).to(tl.uint32)
    if PRIOR is not None:
        if tl.load(PRIOR + tl.load(WORDS + here)) >= COMMON:
            # When a whole 32-word block requires two tokens, test
            # the preceding word as well. At a block boundary or on a
            # possible hash collision leave the exact check to _align.
            before = tl.load(WORDS + here - 1, here > 0, other=0) & (B - 1)
            previous = tl.load(FLAGS + at + before - key, good, other=0).to(tl.uint32)
            first = (t % PLANES) * 32 + 1
            gap = tl.maximum(first - lag, lag - first - 31)
            restrict = (lag > NEAR) & (first > NEAR) & (gap >= BAND)
            hits = tl.where(restrict, hits & ((previous << 1) | 1), hits).to(tl.uint32)
    if tl.max((hits != 0).to(tl.int32), 0) > 0:
        k = tl.arange(0, 32)
        s = tl.program_id(1) * X * 32 + tl.arange(0, X * 32)
        u = s // (PLANES * 32) + 1
        v = (s % (PLANES * 32)) + 1
        keep = (tl.reshape(hits[:, None] >> k[None, :], (X * 32,)) & 1) & (tl.abs(v - u) <= DELTA)
        n = keep.to(tl.int32)
        size = tl.sum(n, 0)
        origin = tl.atomic_add(COUNTER, size, sem="relaxed")
        pos = tl.cumsum(n, 0) - 1
        packed = (row << 24) | ((v - 1) << 13) | ((u - 1) << 2)
        tl.store(LIST + origin + pos, packed, keep != 0)


@triton.jit
def _cat(a, b):
    return a | b


@triton.jit
def _bits(words, PRIOR, RARE: tl.constexpr, OTHER: tl.constexpr):
    value = tl.load(PRIOR + words, words < 50256, 3.0)
    k1 = ((words * 0x1E35A7BD).to(tl.uint32) >> 26).to(tl.int64)
    k2 = ((words * 0x27100001).to(tl.uint32) >> 26).to(tl.int64)
    one = tl.full((), 1, tl.int64)
    return (
        tl.where((words < 50256) & (value < RARE), one << k1, 0),
        tl.where((words < 50256) & (value < OTHER), one << k2, 0),
    )


@triton.jit
def _passages(
    FULL,
    PRIOR,
    CACHE,
    BASE,
    M: tl.constexpr,
    J: tl.constexpr,
    S: tl.constexpr,
    Z: tl.constexpr,
    RARE: tl.constexpr,
    OTHER: tl.constexpr,
    A: tl.constexpr,
    Q: tl.constexpr,
    L: tl.constexpr,
    ROLL: tl.constexpr,
):
    # Groups are laid out in steps of Q tokens. In the rolling version each
    # fingerprint includes one complete block preceding this group's start.
    i = tl.program_id(0)
    off = tl.program_id(1) * Q
    lane = tl.program_id(2) * A + tl.arange(0, A)
    ref = FULL + (BASE + i) * S + START_COL + lane[None, :]
    j = off + tl.arange(0, L)
    jump = (J // Z + 1) * M
    ptr = CACHE + i * jump * 2 + lane
    pack = tl.load(ref + ((j[:, None] + 1) // 2) * M, j[:, None] < J, -1)
    w = (pack >> tl.where((j[:, None] > 0) & ((j[:, None] & 1) == 0), 16, 0)) & 65535
    a, b = _bits(w, PRIOR, RARE, OTHER)
    c = tl.reduce(tl.reshape(a, (L // Z, Z, A)), 1, _cat)
    d = tl.reduce(tl.reshape(b, (L // Z, Z, A)), 1, _cat)
    a0 = tl.associative_scan(c, 0, _cat)
    a1 = tl.associative_scan(d, 0, _cat)
    if ROLL:
        p = j - Q
        ss = tl.load(ref + ((p[:, None] + 1) // 2) * M, p[:, None] >= 0, -1)
        ww = (ss >> tl.where((p[:, None] > 0) & ((p[:, None] & 1) == 0), 16, 0)) & 65535
        e, f = _bits(ww, PRIOR, RARE, OTHER)
        a0 = a0 | tl.reduce(e, 0, _cat)[None, :]
        a1 = a1 | tl.reduce(f, 0, _cat)[None, :]
    k = off // Z + tl.arange(0, L // Z) + 1
    dest = ptr[None, :] + k[:, None] * M
    tl.store(dest, a0, k[:, None] <= J // Z)
    tl.store(dest + jump, a1, k[:, None] <= J // Z)
    if off == 0:
        tl.store(ptr, 0)
        tl.store(ptr + jump, 0)


@triton.jit
def _vis(WORDS, PRIOR, CACHE, START, Z: tl.constexpr, RARE: tl.constexpr, OTHER: tl.constexpr, W: tl.constexpr):
    row = tl.program_id(0)
    j = START + row - tl.arange(0, W)
    w = tl.load(WORDS + j, j >= 0, 50256)
    a, b = _bits(w, PRIOR, RARE, OTHER)
    c = tl.reduce(tl.reshape(a, (W // Z, Z)), 1, _cat)
    d = tl.reduce(tl.reshape(b, (W // Z, Z)), 1, _cat)
    f = tl.associative_scan(c, 0, _cat)
    g = tl.associative_scan(d, 0, _cat)
    jump = W // Z + 1
    ptr = CACHE + row * jump * 2
    k = tl.arange(0, W // Z) + 1
    tl.store(ptr + k, f)
    tl.store(ptr + jump + k, g)
    tl.store(ptr, 0)
    tl.store(ptr + jump, 0)


@triton.jit
def _affinity(
    X,
    Y,
    BASE,
    row,
    anchor,
    u,
    v,
    M: tl.constexpr,
    J: tl.constexpr,
    Z: tl.constexpr,
    SPAN: tl.constexpr,
    ROLL: tl.constexpr,
):
    count = tl.minimum(u, SPAN)
    if ROLL > 0:
        whole = (v // Z) * Z
        width = whole - tl.maximum(0, (whole - 1) // ROLL - 1) * ROLL
        count = tl.minimum(count, tl.maximum(0, width) + 16)
    query = X + 2 * row * (SPAN // Z + 1) + count // Z
    a = tl.load(query)
    c = tl.load(query + (SPAN // Z + 1))
    idx = (2 * (anchor - BASE) * (J // Z + 1) + v // Z) * M + tl.arange(0, M)
    b = tl.load(Y + idx)
    d = tl.load(Y + idx + (J // Z + 1) * M)
    na = libdevice.popc(a).to(tl.float32)
    nb = libdevice.popc(b).to(tl.float32)
    both = libdevice.popc(a & b).to(tl.float32)
    expected = na * nb * 0.015625
    overlap = tl.maximum(both - expected, 0.0)
    fraction = overlap / tl.sqrt(1.0 + na * nb)
    nc = libdevice.popc(c).to(tl.float32)
    nd = libdevice.popc(d).to(tl.float32)
    twoboth = libdevice.popc(c & d).to(tl.float32)
    twobase = nc * nd * 0.015625
    two = tl.maximum(twoboth - twobase, 0.0)
    best = two / tl.sqrt(1.0 + nc * nd)
    return overlap, fraction, both / tl.sqrt(1.0 + expected), two, best, twoboth / tl.sqrt(1.0 + twobase)


@triton.jit
def record_overlap(
    X,
    Y,
    BASE,
    row,
    anchor,
    u,
    v,
    M: tl.constexpr,
    J: tl.constexpr,
    score,
    suffix,
    valid,
    BUF,
    N,
    K: tl.constexpr,
    pos,
):
    Z: tl.constexpr = GROUP
    overlap, fraction, similarity, two, second, jointly = _affinity(
        X, Y, BASE, row, anchor, u, v, M, J, GROUP, WINDOW, ROLLING
    )
    continuity = 0.49 * overlap + 2.9 * fraction + 0.8 * similarity
    secondary = 0.57 * two + 3.0 * second + 0.75 * jointly
    if (u >= Z) & (v >= Z):
        output = BUF + 48 * N * K + pos
        support = score + 0.65 * continuity + 0.72 * secondary
        logits = tl.exp(tl.minimum(30.0, support * 0.62))
        tl.atomic_max(output, overlap, valid, sem="relaxed")
        tl.atomic_max(output + N * K, fraction, valid, sem="relaxed")
        tl.atomic_max(output + 2 * N * K, similarity, valid, sem="relaxed")
        tl.atomic_max(output + 3 * N * K, secondary, valid, sem="relaxed")
        tl.atomic_max(output + 4 * N * K, support, valid, sem="relaxed")
        tl.atomic_max(output + 5 * N * K, two, valid, sem="relaxed")
        tl.atomic_max(output + 6 * N * K, second * 12.0, valid, sem="relaxed")
        tl.atomic_max(output + 7 * N * K, jointly, valid, sem="relaxed")
        tl.atomic_add(output + 8 * N * K, logits, valid, sem="relaxed")
        tl.atomic_add(output + 9 * N * K, logits, valid & (suffix >= 2), sem="relaxed")
        tl.atomic_add(output + 10 * N * K, logits, valid & (overlap >= 0.5), sem="relaxed")
        tl.atomic_add(output + 11 * N * K, logits, valid & (two >= 1.0), sem="relaxed")
        tl.atomic_add(output + 12 * N * K, overlap, valid, sem="relaxed")
        tl.atomic_add(output + 13 * N * K, two, valid, sem="relaxed")
        tl.atomic_add(output + 14 * N * K, fraction, valid, sem="relaxed")
        tl.atomic_add(output + 15 * N * K, second, valid, sem="relaxed")


@triton.jit
def _reduce_overlap(X, BUF, N, B: tl.constexpr):
    idx = tl.program_id(0)
    i = idx * B + tl.arange(0, B)
    a = ()
    for j in tl.static_range(16):
        a += (tl.load(BUF + (j + 48) * N + i, i < N, 0.0),)
    f = (a[0] * 0.37, a[1] * 3.0, a[2] * 0.5, a[3] * 0.28, a[4] * 0.071, a[5] * 0.138, a[6] * 0.128, a[7] * 0.4)
    out = ()
    for j in tl.static_range(8):
        out += (f[j].to(tl.bfloat16),)
    for j in tl.static_range(8):
        out += ((tl.log(1.0 + a[8 + j]) * (0.15 if j < 4 else 0.33)).to(tl.bfloat16),)
    io = tl.arange(0, B * 16)
    word = idx * B + io // 16
    tl.store(X + word * 192 + 144 + io % 16, _pack(out, B, 16), word < N)


def sketches(words, full, start, n, cache, prior):
    m, j = REFERENCE_COUNT, REFERENCE_HORIZON
    z, w, roll = GROUP.value, WINDOW.value, ROLLING.value
    q = roll or triton.next_power_of_2(j)
    tile = min(m, 4096 // q)
    assert m % tile == j % z == w % z == 0
    xx = words.new_empty((n, 2, w // z + 1), dtype=torch.int64)
    if cache.sketches is None:
        yy = words.new_empty((cache.valid.size(0), 2, j // z + 1, m), dtype=torch.int64)
        _passages[(cache.valid.size(0), triton.cdiv(j, q), m // tile)](
            full, prior, yy, cache.base, m, j, full.size(1), z, CUT, SECOND_CUT, tile, q, q, int(roll > 0), num_warps=4
        )
        cache.sketches = yy
    _vis[(n,)](words, prior, xx, start, z, CUT, SECOND_CUT, w, num_warps=1)
    return xx, cache.sketches


def finish(x, buf):
    size = x.size(0) * x.size(1)
    _reduce_overlap[(triton.cdiv(size, 256),)](x, buf, size, 256, num_warps=4)
