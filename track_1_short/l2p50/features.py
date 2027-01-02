"""Prefix features for the Track L2p50 residual scorer.

The normalized scores and statistics are computed over the whole vocabulary.
Only the bucket winners need the comparatively expensive feature vector.
All features are prefix-only. During fitting, a separate sampler keeps
the supervised class in the training subset. It never changes its features.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _join(
    IDS,
    HINTS,
    GROUPS,
    AUX,
    MAP,
    P: tl.constexpr,
    N,
    K: tl.constexpr,
    S: tl.constexpr,
    START: tl.constexpr,
    COUNT: tl.constexpr,
    SOURCE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # A token has just one possible slot. The two GROUPS arrays have one
    # nonnegative entry per distinct ID. The other sources are already unique.
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = j // COUNT
    cell = tl.load(HINTS + row * S + START + j % COUNT, row < N, other=-1)
    token = cell & 65535
    ptr = row * K + tl.load(MAP + row * P + (token & (P - 1)), row < N, other=0).to(tl.int32)
    hit = (cell >= 0) & (tl.load(IDS + ptr, row < N, other=-1) == token)
    if SOURCE == 0:
        g = tl.load(GROUPS + j, row < N, other=-1)
        hit = hit & (g >= 0)
        code = g % 20 + 1
    elif SOURCE == 1:
        g = tl.load(GROUPS + N * 20 + j, row < N, other=-1)
        hit = hit & (g >= 0)
        code = (g // 2) % 4 + 1
    else:
        code = (cell >> 16) + 1
    tl.store(AUX + SOURCE * N * K + ptr, code, hit)


@triton.jit
def _pack(vals, K: tl.constexpr, L: tl.constexpr):
    # Interleave the feature vectors into consecutive MLP input rows.
    if L == 1:
        return vals[0]
    else:
        pairs = ()
        for i in tl.static_range(L // 2):
            pairs += (tl.reshape(tl.join(vals[i], vals[i + L // 2]), (K * 2,)),)
        return _pack(pairs, K * 2, L // 2)


@triton.jit
def _recency(WORDS, START, IDX, COUNT, MAP, P: tl.constexpr, N, K: tl.constexpr, W: tl.constexpr):
    # At row i we have seen token i. Stop at the last document boundary
    # or the start of the packed input, independent of the scoring slab.
    row = tl.program_id(0)
    k = tl.arange(0, W)
    x = tl.load(WORDS + START + row - k, k <= START + row, other=50256).to(tl.int32)
    age = tl.min(tl.where(x == 50256, k, W), axis=0)
    pos = row * K + tl.load(MAP + row * P + (x & (P - 1))).to(tl.int32)
    hit = (tl.load(IDX + pos) == x) & (k < age)
    # W = 1024. The sum of floor(32768 / sqrt(k + 1)) fits in 21 bits.
    # This leaves 11 bits for the number of occurrences.
    value = (1 << 21) + (32768.0 * tl.rsqrt(k.to(tl.float32) + 1.0)).to(tl.int32)
    tl.atomic_add(COUNT + pos, value, hit, sem="relaxed")
    tl.atomic_max(COUNT + N * K + pos, W - k, hit, sem="relaxed")
    tl.store(COUNT + 2 * N * K + row, age)


@triton.jit
def _features(
    PRE,
    Z,
    V,
    IDS,
    LOGP,
    STATS,
    BASE,
    ROW,
    TABLE,
    CELLS,
    HINTS,
    AUX,
    CACHE,
    SUMMARY,
    OUTPUT,
    N,
    K: tl.constexpr,
    S: tl.constexpr,
):
    row = tl.program_id(0)
    pos = row * K + tl.arange(0, K)
    col = tl.load(IDS + pos)
    v = tl.load(LOGP + pos)
    off = row.to(tl.int64) * V + col
    raw = tl.load(PRE + off).to(tl.float32)
    z = tl.load(Z + off).to(tl.float32)
    u = tl.load(BASE + col) + 5.0

    # Reuse the same tables, context offsets and packed 4-bit lifts as eval_ce.
    lifted = ()
    for i in tl.static_range(5):
        ptr = tl.load(ROW[i] + row).to(tl.int64) * V
        val = tl.load(TABLE[i] + ptr + col, ptr >= 0, other=0).to(tl.float32) / 16.0
        lifted += (val,)
    b, d2, d3, d4, t = lifted
    extra = ()
    weights = (0.60, 0.22, 0.185, 0.25, 0.27, 0.16, 0.145, 0.20)
    mix = tl.full((K,), 0.0, tl.float32)
    for i in tl.static_range(8):
        ptr = tl.load(ROW[i + 5] + row).to(tl.int64) * 1024
        word = tl.load(TABLE[i + 5] + ptr + col % 1024, ptr >= 0, other=0x77).to(tl.int32)
        nibble = tl.where((col & 1024) == 0, word & 15, (word >> 4) & 15).to(tl.float32) - 7.0
        w = nibble * tl.abs(nibble) / 16.0
        extra += (w,)
        mix += weights[i] * w

    current = tl.load(ROW[0] + row)
    repeat = (col == current).to(tl.float32)
    c = tl.load(CELLS + row).to(tl.int32)
    g = (c // 25 - 2) * 0.30
    p = (c % 5 - 2) * 0.5
    k = (c // 5 % 5 - 2) * 0.5
    log_z = tl.load(STATS + row * 2)
    entropy = tl.load(STATS + row * 2 + 1)
    peak = tl.max(v, 0) if SUMMARY is None else tl.load(SUMMARY + row * 9)
    h = HINTS + row * S
    info = tl.load(h + 20)
    length = info // 33
    cnt = info % 33
    prim = tl.load(AUX + pos).to(tl.float32)
    local = tl.load(AUX + N * K + pos).to(tl.float32)
    local_len = tl.load(h + 25)
    local_n = tl.load(h + 26)
    age = tl.load(h + 27)

    # Decode the group from Neighbors::write. The vote bins above 16
    # have three subdivisions per doubling, beginning at log2(17).
    code = tl.load(AUX + 2 * N * K + pos).to(tl.int32)
    nb = (code > 0).to(tl.float32)
    m = tl.maximum(0, code - 1)
    bucket = m // 512
    gap = tl.where(bucket >= 24, 0, 1 + bucket % 3)
    order = tl.where(bucket >= 24, bucket - 24, bucket // 3)
    size = m // 64 % 8
    level = m // 2 % 32
    cntlog = tl.where(level < 16, tl.log2(1.0 + level), 4.08746 + (level - 16) / 3.0)
    code = tl.load(AUX + 3 * N * K + pos).to(tl.int32)
    rc = (code > 0).to(tl.float32)
    r = tl.maximum(0, code - 1)

    # Scale the 64 features to roughly unit size before the first layer.
    vals = (
        (
            (raw + 3) * 0.25,
            z * 0.25,
            (z - raw) * 0.2,
            (u - 2) * 0.35,
            b * 0.5,
            t * 0.5,
            d2,
            d3,
            d4,
            mix * 1.5,
            g,
            k,
            p,
            (log_z - 25) * 0.25,
            (entropy - 3) * 0.4,
            peak * 0.5,
            (v + 5) * 0.25,
            tl.exp(v),
        )
        + extra
        + (
            tl.log2(1.0 + length) * 0.5,
            tl.log2(1.0 + cnt) * 0.5,
            (cnt == 32).to(tl.float32),
            (prim > 0.0).to(tl.float32),
            tl.log2(prim + 1.0) * 0.5,
            prim * 0.05,
            nb,
            (order - 3.0 * nb) * 0.4,
            gap * 0.5,
            size * 0.35,
            cntlog * 0.5,
            (level == 0).to(tl.float32) * nb,
            (cntlog - size - 1.0) * nb * 0.5,
            (gap == 0).to(tl.float32) * nb,
            (local > 0).to(tl.float32),
            local * 0.25,
            tl.log2(1.0 + local_len) * 0.5,
            tl.minimum(local_n, 8) * 0.25,
            tl.log2(1.0 + age) * 0.25,
            rc,
            (r % 8) * 0.25,
            (r // 8 % 6) * 0.5,
            (r // 48) * 0.125,
            repeat,
        )
    )

    history = tl.load(CACHE + pos).to(tl.uint32)
    count = (history >> 21).to(tl.float32)
    recent = (history & 2097151).to(tl.float32) / 32768.0
    near = tl.load(CACHE + N * K + pos).to(tl.float32)
    age_doc = tl.load(CACHE + 2 * N * K + row).to(tl.float32)
    if SUMMARY is None:
        prob = tl.exp(v)
        allprim = tl.sum(tl.where(prim > 0.0, prob, 0.0), 0)
        localmass = tl.sum(tl.where(count > 0.0, prob, 0.0), 0)
        mass = tl.sum(prob, 0)
        # How well do the neural scores agree with the retrieved continuations?
        best = tl.max(raw, 0)
        gap0 = tl.max(tl.where(prim > 0.0, raw, -30.0), 0) - best
        key = raw + 0.85 * u + 0.65 * b + 0.42 * t
        plain = tl.max(key, 0)
        gap1 = tl.max(tl.where(prim > 0.0, key, -30.0), 0) - plain
        concentration = tl.sum(prim * prim, 0) * 0.0025
    else:
        meta = SUMMARY + row * 9
        allprim = tl.load(meta + 1)
        localmass = tl.load(meta + 2)
        mass = tl.load(meta + 3)
        best = tl.load(meta + 4)
        gap0 = tl.load(meta + 5)
        plain = tl.load(meta + 6)
        gap1 = tl.load(meta + 7)
        concentration = tl.load(meta + 8)
    hit = tl.load(BASE + current) + 5.0
    vals += (
        (count > 0.0).to(tl.float32),
        tl.log(1.0 + count) * 0.5,
        tl.where(near > 0.0, tl.log(1.0 + 1024.0 / (1025.0 - near)) * 0.25, 0.0),
        tl.log(1.0 + recent),
        tl.log(1.0 + age_doc) * 0.2,
        allprim,
        localmass,
        (1.0 - mass) * 4.0,
        tl.maximum(-12.0, gap1) * 0.25,
        tl.maximum(-12.0, gap0) * 0.25,
        best * 0.25,
        plain * 0.15,
        (hit - 4.0) * 0.4,
        concentration,
    )
    zeros = tl.full((K,), 0.0, tl.float32)
    for group in tl.static_range(4):
        out = ()
        for i in tl.static_range(16):
            out += ((vals[group * 16 + i] + zeros).to(tl.bfloat16),)
        zoff = tl.arange(0, K * 16)
        tl.store(OUTPUT + row * K * 192 + zoff // 16 * 192 + zoff % 16 + group * 16, _pack(out, K, 16))


@triton.jit
def _selection(
    PRE,
    IDS,
    LOGP,
    BASE,
    ROW,
    TABLE,
    AUX,
    CACHE,
    TARGET,
    NOISE,
    META,
    OUT_ID,
    OUT_LP,
    MASS,
    SAUX,
    SCACHE,
    N,
    K: tl.constexpr,
    B: tl.constexpr,
    V: tl.constexpr,
    PEERS,
    W: tl.constexpr,
):
    row = tl.program_id(0)
    pos = row * K + tl.arange(0, K)
    col = tl.load(IDS + pos)
    v = tl.load(LOGP + pos)
    off = row.to(tl.int64) * V + col
    raw = tl.load(PRE + off).to(tl.float32)
    u = tl.load(BASE + col) + 5.0
    r = tl.load(ROW[0] + row).to(tl.int64) * V
    b = tl.load(TABLE[0] + r + col).to(tl.float32) / 16.0
    q = tl.load(ROW[4] + row).to(tl.int64) * V
    t = tl.load(TABLE[4] + q + col, q >= 0, other=0).to(tl.float32) / 16.0
    prim = tl.load(AUX + pos).to(tl.float32)
    seen = tl.load(CACHE + pos).to(tl.uint32) >> 21
    prob = tl.exp(v)
    best = tl.max(raw, 0)
    gap0 = tl.max(tl.where(prim > 0.0, raw, -30.0), 0) - best
    key = raw + 0.85 * u + 0.65 * b + 0.42 * t
    plain = tl.max(key, 0)
    gap1 = tl.max(tl.where(prim > 0.0, key, -30.0), 0) - plain
    stats = (
        tl.max(v, 0),
        tl.sum(tl.where(prim > 0.0, prob, 0.0), 0),
        tl.sum(tl.where(seen > 0, prob, 0.0), 0),
        tl.sum(prob, 0),
        best,
        gap0,
        plain,
        gap1,
        tl.sum(prim * prim, 0) * 0.0025,
    )
    for i in tl.static_range(9):
        tl.store(META + row * 9 + i, stats[i])
    # Each group contributes its entire mass in the conditional
    # likelihood. Draw one representative in proportion to the base
    # probabilities, retaining a training hit with certainty. The
    # omitted classes outside the shortlist keep their original mass.
    y = tl.load(TARGET + row)
    arg = tl.where(col == y, 1.0e6, v - tl.log(tl.load(NOISE + pos)))
    j = tl.argmax(tl.reshape(arg, (K // B, B)), 0) * B + tl.arange(0, B)
    logits = tl.reshape(v, (K // B, B))
    peak = tl.max(logits, 0)
    cond = peak + tl.log(tl.sum(tl.exp(logits - peak[None, :]), 0))
    # Only the sampled words contribute to the objective. Competitors
    # were ranked before sampling. They share the feature computation.
    tl.store(MASS + row * B + tl.arange(0, B), cond)
    for start in tl.static_range(0, W, B):
        if start == 0:
            src = row * K + j
        else:
            peer = row * (W - B) + start - B + tl.arange(0, B)
            src = row * K + tl.load(PEERS + peer).to(tl.int32)
        out = row * W + start + tl.arange(0, B)
        tl.store(OUT_ID + out, tl.load(IDS + src))
        tl.store(OUT_LP + out, tl.load(LOGP + src))
        for i in tl.static_range(4):
            tl.store(SAUX + i * N * W + out, tl.load(AUX + i * N * K + src))
        for i in tl.static_range(2):
            tl.store(SCACHE + i * N * W + out, tl.load(CACHE + i * N * K + src))
    tl.store(SCACHE + 2 * N * W + row, tl.load(CACHE + 2 * N * K + row))


def features(
    pre,
    shifted,
    winners,
    logp,
    stats,
    prior,
    ids,
    cells,
    hints,
    groups,
    words,
    start,
    mapping,
    *,
    target=None,
    sub=None,
    rng=None,
    peers=None,
):
    """Build the [row, bucket, feature] input to the frozen or trainable MLP."""
    n, k = winners.shape
    vocab = shifted.size(1)
    stride = hints.size(1)
    assert stride == 156 and 0 <= start <= len(words) - n
    aux = winners.new_zeros((4, n, k), dtype=torch.int16)
    for source, (offset, count) in enumerate(((0, 20), (21, 4), (28, 96), (124, 32))):
        _join[(triton.cdiv(n * count, 256),)](
            winners, hints, groups, aux, mapping, mapping.size(1), n, k, stride, offset, count, source, 256
        )
    tables = (*prior.pairs.unbind(), prior.triples, *prior.extra.flatten(0, 1).unbind())
    width = k if target is None else sub
    if peers is not None:
        assert target is not None and peers.is_contiguous()
        width += peers.size(1)
        assert width % sub == 0 and triton.next_power_of_2(width) == width
    x = shifted.new_empty((n, width, 192), dtype=torch.bfloat16)
    cache = winners.new_zeros(2 * n * k + n)
    _recency[(n,)](words, start, winners, cache, mapping, mapping.size(1), n, k, 1024, num_warps=4)
    if target is None:
        _features[(n,)](
            pre,
            shifted,
            vocab,
            winners,
            logp,
            stats,
            prior.unigram[0],
            ids,
            tables,
            cells,
            hints,
            aux,
            cache,
            None,
            x,
            n,
            k,
            stride,
            num_warps=min(32, max(4, k // 128)),
        )
        return x, winners, logp
    assert 1 <= sub <= k and k % sub == 0
    random = torch.empty_like(logp).exponential_(generator=rng)
    cut = winners.new_empty((n, width))
    p = logp.new_empty((n, width))
    mass = logp.new_empty((n, sub))
    summary = logp.new_empty((n, 9))
    cache2 = winners.new_empty(2 * n * width + n)
    aux2 = aux.new_empty((4, n, width))
    _selection[(n,)](
        pre,
        winners,
        logp,
        prior.unigram[0],
        ids,
        tables,
        aux,
        cache,
        target,
        random,
        summary,
        cut,
        p,
        mass,
        aux2,
        cache2,
        n,
        k,
        sub,
        vocab,
        peers,
        width,
        num_warps=min(16, max(4, k // 512)),
    )
    _features[(n,)](
        pre,
        shifted,
        vocab,
        cut,
        p,
        stats,
        prior.unigram[0],
        ids,
        tables,
        cells,
        hints,
        aux2,
        cache2,
        summary,
        x,
        n,
        width,
        stride,
        num_warps=1,
    )
    return x, cut, mass


@triton.jit
def _document_words(WORDS, START, OUT, K: tl.constexpr, W: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, W)
    i = START + row
    token = tl.load(WORDS + i - d, d <= i, other=50256).to(tl.int32)
    age = tl.min(tl.where(token == 50256, d, W), 0)
    tl.atomic_or(OUT + row * K + token % K, 1 << (token // K), d < age, sem="relaxed")


def document_words(words, start, rows, buckets):
    """Bit q of bucket r denotes token q*buckets+r in the last 1024 document tokens."""
    assert 0 <= start <= len(words) - rows
    members = words.new_zeros((rows, buckets), dtype=torch.int32)
    _document_words[(rows,)](words, start, members, buckets, 1024, num_warps=4)
    return members
