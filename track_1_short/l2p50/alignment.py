"""Additional votes from the indexed continuations of earlier prefixes.

Index the current input by i. We consider an earlier input at a=i-u and
an indexed passage with the same suffix through a. Let y[0] be the first
token after that suffix in the index. The proposed continuation is y[v].

Require a difference that rules out the occurrence being scored.
L2p50 checks the first continuation. L2p20 also checks the preceding
word and the first few continuations strictly before the proposal.
When the offsets differ, check the alignment that would put y[v] at
i+1 as well. If v>u, the word at a would occur at y[v-u-1]. If u>v,
the same word would occur at i-v. A discrepancy at that location, at
the following word or in the aligned tail rules out the shifted match.
Only input positions through i can affect the result. Stop at document boundaries.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from track_1_short.l2p20.passages import (
    BAND, COMMON, NEAR, _cat, _pair_filter, finish, record_overlap, sketches,
)
from track_1_short.l2p50.features import _pack
from track_1_short.config import HINT_COLUMNS, L2P20, REFERENCE_BASE, REFERENCE_COUNT, REFERENCE_HORIZON, SCORE_COLUMNS

# Each reference points to one of the four suffix lengths that were
# sampled. L2p50 keeps those lengths in its histogram headers.
REF_START = tl.constexpr(REFERENCE_BASE)
LENGTH_START = tl.constexpr(HINT_COLUMNS if L2P20 else HINT_COLUMNS + 3)
LENGTH_STRIDE = tl.constexpr(1 if L2P20 else 52)


@triton.jit
def _vote(
    Y, OK, lev, probs, z, order, group, row, IDS, MAP, BUF, N, K: tl.constexpr, P: tl.constexpr, M: tl.constexpr
):
    ok = OK & (Y <= 50256)
    pos = row * K + tl.load(MAP + row * P + (Y & (P - 1))).to(tl.int32)
    keep = ok & (tl.load(IDS + pos) == Y)
    weight = tl.full((M,), 0.0, tl.float32)
    density = tl.full((M,), 0.0, tl.float32)
    for i in tl.static_range(3):
        part = ok & (lev == i)
        denom = tl.sum(tl.where(part, probs, 0.0), 0)
        size = tl.sum(part.to(tl.float32), 0)
        weight += tl.where(part, probs / tl.maximum(1.0, denom), 0.0)
        density += tl.where(part, 1.0 / tl.maximum(1.0, size), 0.0)
    ptr = BUF + group * 5 * N * K + pos
    tl.atomic_add(ptr, 1.0, keep, sem="relaxed")
    tl.atomic_add(ptr + N * K, weight, keep, sem="relaxed")
    tl.atomic_add(ptr + 2 * N * K, density, keep, sem="relaxed")
    tl.atomic_max(ptr + 3 * N * K, z, keep, sem="relaxed")
    tl.atomic_max(ptr + 4 * N * K, order.to(tl.float32), keep, sem="relaxed")


@triton.jit
def _lookup(
    WORDS,
    DATA,
    IDX,
    MAP,
    BUF,
    START,
    N,
    K: tl.constexpr,
    P: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    J: tl.constexpr,
    MODE: tl.constexpr,
    SCALE: tl.constexpr,
):
    task = tl.program_id(0)
    row = task // J
    lag = 1 + task % J
    anchor = START + row - lag
    if anchor < 0:
        return
    prev = tl.load(WORDS + anchor)
    first = tl.load(WORDS + anchor + 1)
    if first == 50256:
        return
    # Offsets are relative to the retrieved suffix at the EARLIER position.
    # All observations are from WORDS[anchor:START+row+1].
    ref = DATA + anchor * S
    h = ref + REF_START + tl.arange(0, M)
    v = tl.load(h)
    y0 = v & 65535
    good = (v >= 0) & (y0 < 50256) & (y0 != first)
    if tl.sum(good.to(tl.int32), 0) == 0:
        return
    lev = (v >> 26) & 3
    size = tl.load(ref + LENGTH_START + lev * LENGTH_STRIDE, good, other=0) & 65535
    length = tl.minimum(32, size) + lag
    z = tl.minimum(21.0, ((v >> 16) & 1023) * SCALE)
    wt = tl.exp(z)
    seq = (y0,)
    for i in tl.static_range(4):
        t = tl.load(h + (1 + i) * M)
        seq += (t & 65535, (t >> 16) & 65535)
    cond = good
    delete = good & (y0 != prev)
    insert = good & (first != prev)
    partial = good
    target = seq[1]
    sub = seq[0]
    extra = seq[2]
    for j in tl.static_range(1, J + 1):
        word = tl.load(WORDS + anchor + j, lag >= j, other=0)
        if (j <= lag) & (word == 50256):
            return
        if j > 1:
            cond = cond & ((j > lag) | (seq[j - 1] == word))
            insert = insert & ((j > lag) | (seq[j - 2] == word))
        delete = delete & ((j > lag) | (seq[j] == word))
        partial = partial & ((j >= lag) | (seq[j] < 50256))
        target = tl.where(j == lag, seq[j], target)
        sub = tl.where(j == lag, seq[j - 1], sub)
        if j < 8:
            extra = tl.where(j == lag, seq[j + 1], extra)
    if MODE & 1:
        if lag <= 5:
            _vote(target, partial, lev, wt, z, length, (lag > 1).to(tl.int32), row, IDX, MAP, BUF, N, K, P, M)
    if MODE & 2:
        if lag >= 2:
            _vote(target, cond, lev, wt, z, length, 2 + (lag > 2).to(tl.int32), row, IDX, MAP, BUF, N, K, P, M)
    if MODE & 4:
        if lag <= 7:
            _vote(extra, delete, lev, wt, z, length, 4, row, IDX, MAP, BUF, N, K, P, M)
    if MODE & 8:
        if lag >= 2:
            _vote(sub, insert, lev, wt, z, length, 5, row, IDX, MAP, BUF, N, K, P, M)


@triton.jit
def _finish(X, BUF, N, B: tl.constexpr):
    tid = tl.program_id(0)
    i = tid * B + tl.arange(0, B)
    vals = ()
    for j in tl.static_range(6):
        base = BUF + j * 5 * N + i
        count = tl.load(base, i < N, other=0.0)
        prob = tl.load(base + N, i < N, other=0.0)
        density = tl.load(base + N * 2, i < N, other=0.0)
        score = tl.load(base + N * 3, i < N, other=0.0)
        length = tl.load(base + N * 4, i < N, other=0.0)
        vals += (
            tl.log(1.0 + count) * 0.35,
            tl.log(1.0 + 64.0 * prob) * 0.36,
            tl.log(1.0 + 64.0 * density) * 0.36,
            0.17 * score,
            tl.log(1.0 + length) * 0.55,
        )
    vals += (tl.maximum(vals[11], vals[16]), tl.maximum(vals[21], vals[26]))
    out = ()
    for k in tl.static_range(32):
        out += (vals[k].to(tl.bfloat16),)
    io = tl.arange(0, B * 32)
    word = tid * B + io // 32
    tl.store(X + word * 192 + 128 + io % 32, _pack(out, B, 32), word < N)


def add_edits(x, idx, words, start, full, mapping):
    """Look for one edit or a single skipped span after a matching anchor."""
    n, k = idx.shape
    assert x.shape == (n, k, 192) and full.shape[1] == SCORE_COLUMNS and full.is_contiguous()
    buf = x.new_zeros((6, 5, n, k), dtype=torch.float32)
    _lookup[(n * 8,)](
        words,
        full,
        idx,
        mapping,
        buf,
        start,
        n,
        k,
        mapping.size(1),
        SCORE_COLUMNS,
        REFERENCE_COUNT,
        8,
        15,
        0.031,
        num_warps=4,
    )
    _finish[(triton.cdiv(n * k, 256),)](x, buf, n * k, 256, num_warps=4)


HORIZON = REFERENCE_HORIZON
MAX_LAG = 704 if L2P20 else 192
MAX_DELTA = MAX_LAG - 4
MAX_GAP = 3 if L2P20 else 5

RADIUS = 4
HASH_SIZE = 4096


CHECK_LATER = tl.constexpr(L2P20)
LEAD = tl.constexpr(64)
TAIL = tl.constexpr(3)


@triton.jit
def _word(h, offset, M: tl.constexpr):
    # The low half of the header is y[0]. Subsequent words are
    # stored in pairs with the earlier token in the low half.
    packed = tl.load(h + ((offset + 1) // 2) * M)
    shift = tl.where((offset > 0) & ((offset & 1) == 0), 16, 0)
    return (packed >> shift) & 65535


@triton.jit
def _first_mismatch(WORDS, FULL, VALID, BASE, STOP, M: tl.constexpr, S: tl.constexpr, W: tl.constexpr):
    # Store the first divergence from each passage. A prediction at
    # anchor + u tests only first < min(u, v), so changing anything
    # beyond the visible prefix cannot affect the answer. The low
    # half of VALID still holds the number of usable reference words.
    row = tl.program_id(0)
    anchor = BASE + row
    lane = tl.arange(0, M)
    ref = FULL + anchor * S + REF_START + lane
    offsets = tl.arange(0, W)
    at = anchor + 1 + offsets
    observed = tl.load(WORDS + at, at < STOP, other=-1)
    packed = tl.load(ref[None, :] + ((offsets[:, None] + 1) // 2) * M)
    upper = (offsets > 0) & ((offsets & 1) == 0)
    other = (packed >> tl.where(upper[:, None], 16, 0)) & 65535
    mismatch = (other != observed[:, None]) & (observed[:, None] >= 0)
    first = tl.min(tl.where(mismatch, offsets[:, None], 4096), 0)
    # A different preceding word already proves that the two anchors
    # are distinct, including when their first continuations agree.
    known = (tl.load(ref) & (1 << 28)) != 0
    ptr = VALID + row * M + lane
    tl.store(ptr, tl.load(ptr) | (tl.where(known, 0, first) << 16))


@triton.jit
def _distinct(WORDS, h, here, u, v, previous, blocked, end, M: tl.constexpr):
    anchor = here - u
    header = tl.load(h)
    first = header & 65535
    observed = tl.load(WORDS + anchor + 1)
    different = (end >> 16) < tl.minimum(u, v)

    # For unequal offsets the two anchors themselves can differ from
    # the proposed alignment. Require independent evidence for that case.
    shifted = (header >= 0) & ~blocked
    if u > v:
        shifted = shifted | (first != tl.load(WORDS + here - v + 1))
    if v > u:
        shifted = (_word(h, v - u - 1, M) != previous) | (_word(h, v - u, M) != observed)
    for t in tl.static_range(1, TAIL + 1):
        inside = (u >= t) & (v >= t)
        x = tl.load(WORDS + here + 1 - t, inside, other=-1)
        y = _word(h, tl.maximum(v - t, 0), M)
        shifted = shifted | (inside & (x != y))
    return different & shifted


@triton.jit
def _encode(WORDS, FULL, VALID, FLAGS, BASE, M: tl.constexpr, J: tl.constexpr, S: tl.constexpr, B: tl.constexpr):
    # Each row here is an earlier anchor, used only for later positions.
    # Bit j records whether some valid reference has token t at y[j].
    # A hash collision only schedules work. _align checks the token ID.
    ix = tl.program_id(0)
    row = BASE + ix
    first = tl.load(WORDS + row + 1)
    col = tl.arange(0, M)
    ref = FULL + row * S + REF_START + col
    record = tl.load(ref)
    # For L2p20 each lag has its own exclusion test in _align.
    active = (record >= 0) & (first < 50256)
    if not CHECK_LATER:
        active = active & ((record & 65535) != first)
    entries = tl.full((M,), 0, tl.int32)
    planes: tl.constexpr = (J + 31) // 32
    ptr = FLAGS + ix * (B * planes + 1)
    # Unroll one group at a time to keep the compiled kernel small.
    for part in tl.range(J // 16, num_stages=1):
        for k in tl.static_range(16):
            j = part * 16 + k
            packed = tl.load(ref + ((j + 1) // 2) * M)
            y = (packed >> tl.where((j > 0) & ((j & 1) == 0), 16, 0)) & 65535
            active = active & (y < 50256)
            bit = tl.full((M,), 1, tl.int32) << (j % 32)
            tl.atomic_or(ptr + (j // 32) * B + (y & (B - 1)), bit, active, sem="relaxed")
            entries += active.to(tl.int32)
    tl.store(ptr + B * planes, tl.max(entries, 0))
    tl.store(VALID + ix * M + col, entries)


@triton.jit
def _unpack(task):
    # L2p20 work item. Top 8 bits for the slab row, 11 bits each
    # for the zero-based lags, low two bits for the feature group.
    row = (task >> 24) & 255
    group = task & 3
    u = ((task >> 2) & 2047) + 1
    v = ((task >> 13) & 2047) + 1
    mind = tl.where(group == 0, 1, tl.where(group == 2, 255, 0))
    return row, group, u, v, mind


@triton.jit
def _filter(WORDS, DOC, FLAGS, BASE, TASKS, LIST, COUNTER, START, NT, B: tl.constexpr, X: tl.constexpr, PLANES: tl.constexpr,
            PACKED: tl.constexpr):
    # Emit a dense list of (prediction row, task) pairs. When a task
    # requires no matching suffix, test only its length and boundaries.
    row = tl.program_id(0)
    t = tl.program_id(1) * X + tl.arange(0, X)
    code = tl.load(TASKS + t, t < NT, other=0)
    if PACKED:
        _, _, u, v, mind = _unpack(code)
    else:
        u = code & 4095
        v = (code >> 12) & 127
        mind = (code >> 22) & 255
    here = START + row
    token = tl.load(WORDS + here)
    anchor = here - u
    doc = tl.load(DOC + anchor, anchor >= 0, other=-1)
    active = (t < NT) & (anchor >= 0) & (doc == tl.load(DOC + here))
    key = tl.where(mind == 0, B * PLANES, ((v - 1) // 32) * B + (token & (B - 1)))
    value = tl.load(FLAGS + (anchor - BASE) * (B * PLANES + 1) + key, active, other=0)
    keep = active & tl.where(mind == 0, value >= v, (value & (1 << ((v - 1) & 31))) != 0)
    m = keep.to(tl.int32)
    size = tl.sum(m, 0)
    if size > 0:
        origin = tl.atomic_add(COUNTER, size, sem="relaxed")
        pos = tl.cumsum(m, 0) - 1
        job = (row << 24) | code if PACKED else row * NT + t
        tl.store(LIST + origin + pos, job, keep)


@triton.jit
def _add_support(buf, pos, numel, u, v, rec, length, suffix, aligned, streak, valid):
    # Compare every location with a shared score. The original weights
    # are normalized independently at each anchor and suffix order.
    distance = tl.abs(v - u)
    affinity = tl.minimum(700, (rec >> 16) & 1023) * .014
    strength = tl.minimum(length, 20) * .94 + affinity
    evidence = suffix * 1.52 + (aligned - suffix) * .61 + .47 * streak
    penalty = .29 * tl.log(1. + u) + .25 * tl.log(1. + v) + .42 * tl.log(1. + distance)
    score = tl.maximum(.05, strength + evidence - penalty)
    weight = tl.exp(tl.minimum(29., .77 * score))
    near = tl.exp(-.033 * distance - .018 * tl.minimum(u, v))
    key = buf + 32 * numel + pos
    tl.atomic_max(key, score, valid, sem="relaxed")
    tl.atomic_max(key + numel, strength, valid, sem="relaxed")
    tl.atomic_max(key + 2 * numel, evidence, valid, sem="relaxed")
    tl.atomic_max(key + 3 * numel, streak.to(tl.float32), valid, sem="relaxed")
    tl.atomic_add(key + 4 * numel, weight, valid, sem="relaxed")
    tl.atomic_add(key + 5 * numel, weight * near, valid, sem="relaxed")
    tl.atomic_add(key + 6 * numel, near, valid, sem="relaxed")
    tl.atomic_max(key + 7 * numel, near, valid, sem="relaxed")
    tl.atomic_add(key + 8 * numel, 1., valid & (suffix >= 2), sem="relaxed")
    tl.atomic_add(key + 9 * numel, 1., valid & (suffix >= 3), sem="relaxed")
    tl.atomic_add(key + 10 * numel, 1., valid & (distance <= 3), sem="relaxed")
    tl.atomic_add(key + 11 * numel, 1., valid & (v > u), sem="relaxed")
    tl.atomic_add(key + 12 * numel, weight, valid & (suffix >= 2), sem="relaxed")
    tl.atomic_add(key + 13 * numel, weight, valid & (v == u), sem="relaxed")
    tl.atomic_add(key + 14 * numel, weight, valid & (streak > suffix), sem="relaxed")
    tl.atomic_max(key + 15 * numel, tl.minimum(20., length.to(tl.float32)) + evidence, valid, sem="relaxed")
    return score


@triton.jit
def _reduce_support(X, BUF, N, B: tl.constexpr):
    idx = tl.program_id(0)
    i = idx * B + tl.arange(0, B)
    a = ()
    for j in tl.static_range(16):
        a += (tl.load(BUF + (j + 32) * N + i, i < N, 0.),)
    f = (
        a[0] * .1, a[1] * .15, a[2] * .147, a[3] * .31,
        tl.log(1. + a[4]) * .13, tl.log(1. + a[5]) * .13, tl.log(1. + a[6]) * .6, a[7] * 2.,
        tl.log(1. + a[8]) * .6, tl.log(1. + a[9]) * .6, tl.log(1. + a[10]) * .5, tl.log(1. + a[11]) * .5,
        tl.log(1. + a[12]) * .13, tl.log(1. + a[13]) * .13, tl.log(1. + a[14]) * .13, a[15] * .10,
    )
    out = ()
    for j in tl.static_range(16):
        out += (f[j].to(tl.bfloat16),)
    io = tl.arange(0, B * 16)
    word = idx * B + io // 16
    tl.store(X + word * 192 + 112 + io % 16, _pack(out, B, 16), word < N)


@triton.jit
def _align(
    WORDS,
    DATA,
    VALID,
    BASE,
    IDS,
    MAP,
    TASKS,
    BUF,
    START,
    N,
    NT,
    K: tl.constexpr,
    P: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    J: tl.constexpr,
    R: tl.constexpr,
    LIST,
    COUNTER,
    PACKED: tl.constexpr,
    PRIOR=None,
    QUERY=None,
    PASSAGES=None,
    MASKS=None,
):
    # Consume the GPU-generated list without copying its size to the host.
    lo = tl.program_id(0)
    stride = tl.num_programs(0)
    end_list = tl.load(COUNTER)
    for job in tl.range(lo, end_list, stride, num_stages=1):
        task = tl.load(LIST + job)
        if PACKED:
            row, group, u, v, mind = _unpack(task)
        else:
            row = task // NT
            code = tl.load(TASKS + task % NT)
            u = code & 4095
            v = (code >> 12) & 127
            group = (code >> 19) & 7
            mind = (code >> 22) & 255
        here = START + row
        anchor = here - u
        ref = DATA + anchor * S
        h = ref + REF_START + tl.arange(0, M)
        # Shortlisting and scoring use the same test for each passage.
        # Save one bit per lane so the second pass can reuse the result.
        if IDS is None or MASKS is None:
            prev = tl.load(WORDS + anchor)
            current = tl.load(WORDS + here)
            # When u>v the reference would start at a later observed index.
            blocked = (u > v) & (tl.load(WORDS + here - v, u > v, other=-1) == prev)
            end = tl.load(VALID + (anchor - BASE) * M + tl.arange(0, M))
            if PACKED:
                good = (v <= (end & 65535)) & _distinct(WORDS, h, here, u, v, prev, blocked, end, M)
            else:
                good = (v <= end) & ~blocked
                if v > u:
                    good = good & (_word(h, v - u - 1, M) != prev)
            if PRIOR is not None:
                restrict = (group == 0) & (tl.load(PRIOR + current) >= COMMON)
                restrict = restrict & (tl.minimum(u, v) > NEAR) & (tl.abs(u - v) >= BAND)
                if restrict:
                    pair = tl.load(h + ((v - 1) // 2) * M)
                    previous = (pair >> tl.where((v > 2) & ((v & 1) == 0), 16, 0)) & 65535
                    good = good & (previous == tl.load(WORDS + here - 1))
            last = tl.load(h + ((v + 1) // 2) * M)
            target = (last >> tl.where((v & 1) == 0, 16, 0)) & 65535
            tail = tl.load(h + (v // 2) * M)
            prior = (tail >> tl.where((v > 1) & ((v & 1) == 1), 16, 0)) & 65535
            good = good & ((mind == 0) | (prior == current)) & (target <= 50256)
            if MASKS is not None:
                bits = tl.full((M,), 1, tl.uint32 if M <= 32 else tl.uint64) << tl.arange(0, M)
                tl.store(MASKS + job, tl.reduce(tl.where(good, bits, 0), 0, _cat))
        if IDS is None:
            # Priority for shortlist selection. Use the same exclusion
            # tests as for the score, with a matching final input token.
            keep = good & (prior == current) & (group == 0)
            chosen = tl.where(keep, target, 0)
            tl.atomic_or(BUF + row * P + (chosen & (P - 1)), 1 << (chosen // P), keep, sem="relaxed")
        else:
            if MASKS is None:
                active = True
            else:
                mask = tl.load(MASKS + job)
                active = mask != 0
            if active:
                if MASKS is not None:
                    good = ((mask >> tl.arange(0, M)) & 1) != 0
                    last = tl.load(h + ((v + 1) // 2) * M)
                    target = (last >> tl.where((v & 1) == 0, 16, 0)) & 65535
                pos = row * K + tl.load(MAP + row * P + (target & (P - 1))).to(tl.int32)
                possible = good & (tl.load(IDS + pos) == target)
                if tl.sum(possible.to(tl.int32), 0) > 0:
                    rec = tl.load(h)
                    lev = (rec >> 26) & 3
                    streak = tl.full((M,), 0, tl.int32)
                    aligned = tl.full((M,), 0, tl.int32)
                    suffix = tl.full((M,), 0, tl.int32)
                    # Compare at most R tokens immediately before the proposal.
                    for j in tl.static_range(R):
                        d = R - j
                        i = v - d
                        item = tl.load(h + ((tl.maximum(0, i) + 1) // 2) * M)
                        word = (item >> tl.where((i > 0) & ((i & 1) == 0), 16, 0)) & 65535
                        same = (word == tl.load(WORDS + here + 1 - d, d <= u, other=-1)) & (d <= v)
                        aligned += same.to(tl.int32)
                        suffix = tl.where(same, suffix + 1, 0)
                        if PACKED:
                            streak = tl.maximum(streak, suffix)
                    requires = tl.where(mind == 255, tl.minimum(u, v), mind)
                    good = good & (suffix >= requires)
                    valid = possible & (suffix >= requires)
                    size = tl.load(ref + LENGTH_START + lev * LENGTH_STRIDE, good, other=0) & 65535
                    length = tl.minimum(size, 32)
                    z = tl.minimum(20.0, ((rec >> 16) & 1023) * 0.031) + 0.8 * aligned + 1.5 * suffix
                    z = tl.minimum(z, 60.0)
                    probs = tl.exp(z)
                    weight = tl.full((M,), 0.0, tl.float32)
                    density = tl.full((M,), 0.0, tl.float32)
                    for i in tl.static_range(3):
                        part = good & (lev == i)
                        denom = tl.sum(tl.where(part, probs, 0.0), 0)
                        size0 = tl.sum(part.to(tl.float32), 0)
                        weight += tl.where(part, probs / tl.maximum(1.0, denom), 0.0)
                        density += tl.where(part, 1.0 / tl.maximum(1.0, size0), 0.0)
                    ptr = BUF + group * 8 * N * K + pos
                    tl.atomic_add(ptr, 1.0, valid, sem="relaxed")
                    tl.atomic_add(ptr + N * K, weight, valid, sem="relaxed")
                    tl.atomic_add(ptr + 2 * N * K, density, valid, sem="relaxed")
                    tl.atomic_max(ptr + 3 * N * K, z, valid, sem="relaxed")
                    tl.atomic_max(
                        ptr + 4 * N * K, (length + tl.minimum(u, 8) + suffix).to(tl.float32), valid, sem="relaxed"
                    )
                    tl.atomic_add(ptr + 5 * N * K, weight * (length + 3 * suffix), valid, sem="relaxed")
                    tl.atomic_add(ptr + 6 * N * K, weight * (u + 1), valid, sem="relaxed")
                    tl.atomic_max(ptr + 7 * N * K, (aligned + suffix).to(tl.float32), valid, sem="relaxed")
                    if PACKED:
                        if group == 0:
                            score = _add_support(BUF, pos, N * K, u, v, rec, length, suffix, aligned, streak, valid)
                            record_overlap(QUERY, PASSAGES, BASE, row, anchor, u, v, M, J, score, suffix, valid, BUF, N, K, pos)


@triton.jit
def _reduce(X, BUF, N, B: tl.constexpr):
    tid = tl.program_id(0)
    i = tid * B + tl.arange(0, B)
    vals = ()
    for j in tl.static_range(4):
        base = BUF + j * 8 * N + i
        a = ()
        for k in tl.static_range(8):
            a += (tl.load(base + N * k, i < N, other=0.0),)
        vals += (
            tl.log(1.0 + a[0]) * 0.3,
            tl.log(1.0 + 64.0 * a[1]) * 0.4,
            tl.log(1.0 + 64.0 * a[2]) * 0.4,
            0.17 * a[3],
            tl.log(1.0 + a[4]) * 0.5,
            tl.log(1.0 + a[5] * 20.0) * 0.4,
            tl.log(1.0 + a[6] * 20.0) * 0.3,
            a[7] * 0.25,
        )
    out = ()
    for k in tl.static_range(32):
        out += (vals[k].to(tl.bfloat16),)
    io = tl.arange(0, B * 32)
    word = tid * B + io // 32
    tl.store(X + word * 192 + 160 + io % 32, _pack(out, B, 32), word < N)


def matching_tasks(device):
    """Enumerate the short shifts. The L2p20 kernels handle arbitrary gaps in parallel."""
    if L2P20:
        assert MAX_LAG <= 2048 and HORIZON <= 2048 and HORIZON % 32 == 0
    else:
        assert MAX_LAG < 4096 and HORIZON < 128
    entries = []

    def use(u, v, group, required):
        if L2P20:
            entries.append(((v - 1) << 13) | ((u - 1) << 2) | group)
        else:
            entries.append(u + (v << 12) + (group << 19) + (required << 22))

    radius = max(MAX_GAP, 6) if L2P20 else max(MAX_GAP, MAX_DELTA, 6)
    limit = min(MAX_LAG, HORIZON + radius)
    if L2P20:
        # The arbitrary-gap scan covers all distances. Limit the
        # extra work for short shifts with an unmatched final word.
        limit = min(limit, 96)
    for u in range(1, limit + 1):
        for v in range(max(1, u - radius), min(HORIZON, u + radius) + 1):
            delta = abs(v - u)
            if not L2P20 and delta <= MAX_DELTA:
                use(u, v, 0, 1)
            if 1 <= delta <= MAX_GAP:
                use(u, v, 1, 0)
            if 2 <= delta <= 6 and min(u, v) <= RADIUS:
                use(u, v, 2, 255)
            if delta == 0 and u >= 6:
                use(u, v, 3, 0)
    return torch.tensor(entries, device=device, dtype=torch.int32)


@dataclass(slots=True)
class PassageCache:
    """Reusable metadata for a block of expanded index references.

    Early encoding contains no query-dependent predictions. The filter
    still restricts each row to strictly earlier anchors in its document.
    """
    base: int = 0
    stop: int = 0
    doc: torch.Tensor | None = None
    valid: torch.Tensor | None = None
    flags: torch.Tensor | None = None
    sketches: torch.Tensor | None = None


def _matching_plan(words, start, full, entries, n, tags=None, prior=None, cache=None):
    """Filter the task list once per slab, before either scoring pass."""
    planes = (HORIZON + 31) // 32
    j, slots, unit = HORIZON, HASH_SIZE, 512
    if cache is None:
        cache = PassageCache()
        stop = start + n
    else:
        stop = min(start + 8 * n, len(words))
    if start + n > cache.stop:
        base = max(0, start - MAX_LAG)
        # The last row cannot serve as its own anchor.
        batch = stop - 1 - base
        if batch <= 0:
            return None
        cache.flags = cache.sketches = None
        cache.base, cache.stop = base, stop
        cache.doc = (words == 50256).cumsum(0, dtype=torch.int32)
        cache.flags = words.new_zeros((batch, slots * planes + 1), dtype=torch.int32)
        cache.valid = words.new_empty((batch, REFERENCE_COUNT), dtype=torch.int32)
        _encode[(batch,)](
            words, full, cache.valid, cache.flags, base, REFERENCE_COUNT, j, full.size(1), slots, num_warps=1,
        )
        if L2P20:
            _first_mismatch[(batch,)](
                words, full, cache.valid, base, stop, REFERENCE_COUNT, full.size(1), LEAD, num_warps=4,
            )
    base, doc, flags, valid = cache.base, cache.doc, cache.flags, cache.valid
    count = words.new_zeros(1, dtype=torch.int32)
    bound = len(entries) + (MAX_LAG * HORIZON if L2P20 else 0)
    assert n * bound < 2147483648
    queue = words.new_empty((n, bound), dtype=torch.int32)
    if L2P20:
        assert n <= 256
        block = 64
        _pair_filter[(n, triton.cdiv(MAX_LAG * planes, block))](
            words, doc, flags, base, queue, count, start, MAX_LAG, MAX_DELTA, prior, block, slots, planes,
            num_warps=4,
        )
    if len(entries):
        _filter[(n, triton.cdiv(len(entries), unit))](
            words, doc, flags, base, entries, queue, count, start, len(entries), slots, unit, planes, L2P20,
            num_warps=4,
        )
    masks = None
    if tags is not None:
        # Fixed shifts share the pass that checks eligibility, but only
        # exact last-word matches in group zero set priority bits.
        dtype = torch.uint32 if REFERENCE_COUNT <= 32 else torch.uint64
        masks = words.new_empty(n * bound, dtype=dtype)
        _align[(min(n * bound, 65536),)](
            words, full, valid, base, None, None, entries, tags, start, n, len(entries),
            0, tags.size(1), full.shape[1], REFERENCE_COUNT, j, RADIUS, queue, count, True,
            PRIOR=prior, MASKS=masks, num_warps=1,
        )
    return cache, queue, count, masks


def propose(words, start, full, entries, n, buckets, prior=None, cache=None):
    """Mark proposals for both shortlist passes, reusing this plan for the correction."""
    assert L2P20 and buckets & (buckets - 1) == 0 and buckets >= 2048
    tags = words.new_zeros((n, buckets), dtype=torch.int32)
    plan = _matching_plan(words, start, full, entries, n, tags, prior, cache)
    return tags, plan


def add_gaps(x, idx, words, start, full, mapping, entries, plan=None, prior=None):
    """Count evidence from pairs of anchors separated by variable-sized gaps."""
    n, k = idx.shape
    assert x.shape == (n, k, 192) and full.shape[1] == SCORE_COLUMNS and full.is_contiguous()
    if plan is None:
        plan = _matching_plan(words, start, full, entries, n, prior=prior)
    if plan is None:
        if L2P20:
            x[:, :, 112:128].zero_()
            x[:, :, 144:160].zero_()
        x[:, :, 160:].zero_()
        return
    buf = x.new_zeros((8 if L2P20 else 4, 8, n, k), dtype=torch.float32)
    cache, queue, count, masks = plan
    valid, base = cache.valid, cache.base
    query = passages = None
    if L2P20:
        query, passages = sketches(words, full, start, n, cache, prior)
    j, blocks = HORIZON, 65536
    _align[(min(n * max(1, len(entries)), blocks),)](
        words,
        full,
        valid,
        base,
        idx,
        mapping,
        entries,
        buf,
        start,
        n,
        len(entries),
        k,
        mapping.size(1),
        full.shape[1],
        REFERENCE_COUNT,
        j,
        12 if L2P20 else RADIUS,
        queue,
        count,
        PACKED=L2P20,
        PRIOR=prior if L2P20 else None,
        QUERY=query,
        PASSAGES=passages,
        MASKS=masks,
        num_warps=1,
    )
    _reduce[(triton.cdiv(n * k, 256),)](x, buf, n * k, 256, num_warps=4)
    if L2P20:
        _reduce_support[(triton.cdiv(n * k, 256),)](x, buf, n * k, 256, num_warps=4)
        finish(x, buf)
