"""Additional votes from the indexed continuations of earlier prefixes.

Index the current input by i. We consider an earlier input at a=i-u and
an indexed passage with the same suffix through a. Let y[0] be the first
token after that suffix in the index. The proposed continuation is y[v].

In every case y[0] must differ from the observed input at a+1. If u=v
this rules out a vote from the occurrence being scored. If v>u, a vote
from that occurrence would put the word at a at y[v-u-1]. If u>v, the
retrieved anchor would have to equal the word at i-v. Reject those two
equalities as well. The one-edit kernel specializes the shifts of one.
Only input positions through i are read. Stop at document boundaries.
"""

import torch
import triton
import triton.language as tl
from track_1_short.l2p50.features import _pack
from track_1_short.config import SCORE_COLUMNS, REFERENCE_COUNT, REFERENCE_HORIZON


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
    h = ref + 892 + tl.arange(0, M)
    v = tl.load(h)
    y0 = v & 65535
    good = (v >= 0) & (y0 < 50256) & (y0 != first)
    if tl.sum(good.to(tl.int32), 0) == 0:
        return
    lev = v >> 26
    size = tl.load(ref + 156 + lev * 52 + 3, good, other=0) & 65535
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
MAX_LAG = 192
MAX_DELTA = 188
MAX_GAP = 5

RADIUS = 4
HASH_SIZE = 4096


@triton.jit
def _encode(WORDS, FULL, VALID, FLAGS, BASE, M: tl.constexpr, J: tl.constexpr, S: tl.constexpr, B: tl.constexpr):
    # Each row here is an earlier anchor, used only for later positions.
    # Bit j records whether some valid reference has token t at y[j].
    # A hash collision only schedules work. _align checks the token ID.
    ix = tl.program_id(0)
    row = BASE + ix
    first = tl.load(WORDS + row + 1)
    col = tl.arange(0, M)
    ref = FULL + row * S + 892 + col
    record = tl.load(ref)
    y0 = record & 65535
    seq = (y0,)
    for j in tl.static_range(J // 2):
        word = tl.load(ref + (1 + j) * M)
        seq += (word & 65535, (word >> 16) & 65535)
    active = (record >= 0) & (y0 != first) & (first < 50256)
    entries = tl.full((M,), 0, tl.int32)
    ptr = FLAGS + ix * (B * 1 + 1)
    for j in tl.static_range(J):
        y = seq[j]
        active = active & (y < 50256)
        bit = tl.full((M,), 1, tl.int32) << (j % 32)
        tl.atomic_or(ptr + (j // 32) * B + (y & (B - 1)), bit, active, sem="relaxed")
        entries += active.to(tl.int32)
    tl.store(ptr + B * 1, tl.max(entries, 0))
    tl.store(VALID + ix * M + col, entries)


@triton.jit
def _filter(WORDS, DOC, FLAGS, BASE, TASKS, LIST, COUNTER, START, NT, B: tl.constexpr, X: tl.constexpr):
    # Emit a dense list of (prediction row, task) pairs. When a task
    # requires no matching suffix, test only its length and boundaries.
    row = tl.program_id(0)
    t = tl.program_id(1) * X + tl.arange(0, X)
    code = tl.load(TASKS + t, t < NT, other=0)
    u = code & 4095
    v = (code >> 12) & 127
    mind = (code >> 22) & 255
    here = START + row
    token = tl.load(WORDS + here)
    anchor = here - u
    doc = tl.load(DOC + anchor, anchor >= 0, other=-1)
    active = (t < NT) & (anchor >= 0) & (doc == tl.load(DOC + here))
    key = tl.where(mind == 0, B * 1, ((v - 1) // 32) * B + (token & (B - 1)))
    value = tl.load(FLAGS + (anchor - BASE) * (B * 1 + 1) + key, active, other=0)
    keep = active & tl.where(mind == 0, value >= v, (value & (1 << ((v - 1) & 31))) != 0)
    m = keep.to(tl.int32)
    size = tl.sum(m, 0)
    if size > 0:
        origin = tl.atomic_add(COUNTER, size, sem="relaxed")
        pos = tl.cumsum(m, 0) - 1
        tl.store(LIST + origin + pos, row * NT + t, keep)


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
):
    # Consume the GPU-generated list without copying its size to the host.
    lo = tl.program_id(0)
    stride = tl.num_programs(0)
    end_list = tl.load(COUNTER)
    for job in tl.range(lo, end_list, stride, num_stages=1):
        task = tl.load(LIST + job)
        row = task // NT
        code = tl.load(TASKS + task % NT)
        u = code & 4095
        v = (code >> 12) & 127
        group = (code >> 19) & 7
        mind = (code >> 22) & 255
        here = START + row
        anchor = here - u
        prev = tl.load(WORDS + anchor)
        current = tl.load(WORDS + here)
        # When u>v the reference would start at a later observed index.
        blocked = (u > v) & (tl.load(WORDS + here - v, u > v, other=-1) == prev)
        ref = DATA + anchor * S
        h = ref + 892 + tl.arange(0, M)
        end = tl.load(VALID + (anchor - BASE) * M + tl.arange(0, M))
        good = (v <= end) & ~blocked
        if v > u:
            # Reject the shifted self-match in the other direction.
            j0 = v - u
            t0 = tl.load(h + (j0 // 2) * M)
            probed = (t0 >> tl.where((j0 > 1) & ((j0 & 1) == 1), 16, 0)) & 65535
            good = good & (probed != prev)
        last = tl.load(h + ((v + 1) // 2) * M)
        target = (last >> tl.where((v & 1) == 0, 16, 0)) & 65535
        tail = tl.load(h + (v // 2) * M)
        prior = (tail >> tl.where((v > 1) & ((v & 1) == 1), 16, 0)) & 65535
        good = good & ((mind == 0) | (prior == current)) & (target <= 50256)
        pos = row * K + tl.load(MAP + row * P + (target & (P - 1))).to(tl.int32)
        possible = good & (tl.load(IDS + pos) == target)
        if tl.sum(possible.to(tl.int32), 0) > 0:
            rec = tl.load(h)
            lev = rec >> 26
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
            requires = tl.where(mind == 255, tl.minimum(u, v), mind)
            good = good & (suffix >= requires)
            valid = possible & (suffix >= requires)
            size = tl.load(ref + 156 + lev * 52 + 3, good, other=0) & 65535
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
    """Pack query lag, reference lag, feature group and required suffix length."""
    assert MAX_LAG < 4096 and HORIZON < 128
    entries = []

    def use(u, v, group, required):
        entries.append(u + (v << 12) + (group << 19) + (required << 22))

    for u in range(1, MAX_LAG + 1):
        for v in range(1, HORIZON + 1):
            delta = abs(v - u)
            if delta <= MAX_DELTA:
                use(u, v, 0, 1)
            if 1 <= delta <= MAX_GAP:
                use(u, v, 1, 0)
            if 2 <= delta <= 6 and min(u, v) <= RADIUS:
                use(u, v, 2, 255)
            if delta == 0 and u >= 6:
                use(u, v, 3, 0)
    return torch.tensor(entries, device=device, dtype=torch.int32)


def add_gaps(x, idx, words, start, full, mapping, entries):
    """Count evidence from pairs of anchors separated by variable-sized gaps."""
    n, k = idx.shape
    assert x.shape == (n, k, 192) and full.shape[1] == SCORE_COLUMNS and full.is_contiguous()
    buf = x.new_zeros((4, 8, n, k), dtype=torch.float32)
    doc = (words == 50256).cumsum(0, dtype=torch.int32)
    base = max(0, start - MAX_LAG)
    batch = start + n - 1 - base
    if batch <= 0:
        x[:, :, 160:].zero_()
        return
    j = HORIZON
    slots = HASH_SIZE
    unit = 512
    blocks = 65536
    flags = idx.new_zeros((batch, slots * 1 + 1), dtype=torch.int32)
    valid = idx.new_empty((batch, REFERENCE_COUNT), dtype=torch.int32)
    _encode[(batch,)](words, full, valid, flags, base, REFERENCE_COUNT, j, full.size(1), slots, num_warps=1)
    count = idx.new_zeros(1, dtype=torch.int32)
    queue = idx.new_empty((n, len(entries)), dtype=torch.int32)
    assert n * len(entries) < 2147483648
    _filter[(n, triton.cdiv(len(entries), unit))](
        words, doc, flags, base, entries, queue, count, start, len(entries), slots, unit, num_warps=4
    )
    _align[(min(n * len(entries), blocks),)](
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
        RADIUS,
        queue,
        count,
        num_warps=1,
    )
    _reduce[(triton.cdiv(n * k, 256),)](x, buf, n * k, 256, num_warps=4)
