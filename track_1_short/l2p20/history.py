"""Evidence from the transformer's own earlier predictions in this document."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from track_1_short.l2p50.features import _pack

WINDOW = 1024
BLOCK = 128


def prepare(hidden, words, head):
    """Dot products in blocks of queries. The lookup masks the diagonal and all later keys."""
    n, width = hidden.shape
    assert n % BLOCK == 0
    h = hidden.bfloat16()
    keys = F.pad(h, (0, 0, WINDOW, 0)).unfold(0, WINDOW + BLOCK, BLOCK)
    sim = torch.bmm(h.view(-1, BLOCK, width), keys).view(n, WINDOW + BLOCK)
    sim.mul_(1 / width)
    # Position j predicts words[j+1]. The first usable row for this
    # confidence is j+1, when the word is already part of the prefix.
    observed = F.embedding(words[1:].long(), head.t())
    confidence = (observed.float() * h[:-1].float()).sum(1)
    return (words == 50256).cumsum(0, dtype=torch.int32), sim, confidence


@triton.jit
def _lookup(WORDS, DOC, SIM, VALUE, IDS, MAP, BUF, META, START, N,
            K: tl.constexpr, P: tl.constexpr, W: tl.constexpr, Q: tl.constexpr):
    row = tl.program_id(0)
    i = START + row
    dx = tl.arange(0, W)
    j = i - W + dx
    valid = (j >= 0) & (tl.load(DOC + j, j >= 0, other=-1) == tl.load(DOC + i))
    word = tl.load(WORDS + j + 1, valid, other=0)
    pos = row * K + tl.load(MAP + row * P + (word & (P - 1))).to(tl.int32)
    keep = valid & (tl.load(IDS + pos) == word)
    match = tl.load(WORDS + j, valid, other=-1) == tl.load(WORDS + i)
    recent = tl.rsqrt((W - dx).to(tl.float32))
    # Row i in its block reads exactly the window [i-W, i).
    z = tl.load(SIM + row * (W + Q) + row % Q + dx).to(tl.float32)
    conf = tl.load(VALUE + j, valid, other=0.).to(tl.float32)
    r = tl.where(valid, z, 0.)
    best = tl.max(r, 0)

    # Two temperatures, a recency weighting, and extra weight for earlier
    # words that the model found surprising.
    p = tl.where(valid, tl.exp((z - best) * 10.), 0.)
    p2 = tl.where(valid, tl.exp((z - best) * 24.), 0.)
    p3 = p * recent
    p4 = p * tl.exp(-tl.minimum(8., tl.maximum(-8., conf)) * .32)
    q = p / tl.maximum(1.e-6, tl.sum(p, 0))
    q2 = p2 / tl.maximum(1.e-6, tl.sum(p2, 0))
    q3 = p3 / tl.maximum(1.e-6, tl.sum(p3, 0))
    q4 = p4 / tl.maximum(1.e-6, tl.sum(p4, 0))
    ptr = BUF + pos
    tl.atomic_add(ptr, 1., keep, sem="relaxed")
    tl.atomic_add(ptr + N*K, z, keep, sem="relaxed")
    tl.atomic_max(ptr + 2*N*K, z, keep, sem="relaxed")
    tl.atomic_add(ptr + 3*N*K, q, keep, sem="relaxed")
    tl.atomic_add(ptr + 4*N*K, q2, keep, sem="relaxed")
    tl.atomic_add(ptr + 5*N*K, q3, keep, sem="relaxed")
    tl.atomic_add(ptr + 6*N*K, conf, keep, sem="relaxed")
    tl.atomic_add(ptr + 7*N*K, q4, keep, sem="relaxed")
    tl.atomic_add(ptr + 8*N*K, 1., keep & match, sem="relaxed")
    tl.atomic_max(ptr + 9*N*K, z, keep & match, sem="relaxed")
    tl.atomic_max(ptr + 10*N*K, z, keep & ~match, sem="relaxed")
    tl.atomic_max(ptr + 11*N*K, z * recent, keep, sem="relaxed")
    tl.store(META + row * 4, best)
    tl.store(META + row * 4 + 1, tl.max(q, 0))
    tl.store(META + row * 4 + 2, tl.max(q2, 0))
    tl.store(META + row * 4 + 3, tl.sum(r, 0) / tl.maximum(1, tl.sum(valid.to(tl.int32), 0)))


@triton.jit
def _put(X, BUF, META, N, K: tl.constexpr, B: tl.constexpr):
    tid = tl.program_id(0)
    i = tid * B + tl.arange(0, B)
    a = ()
    for j in tl.static_range(12):
        a += (tl.load(BUF + N * j + i, i < N, other=0.),)
    b = ()
    for j in tl.static_range(4):
        b += (tl.load(META + i // K * 4 + j, i < N, other=0.),)
    den = tl.maximum(1., a[0])
    vals = (
        a[1] / den * 3., a[2] * 2., (a[2] - b[0]) * (a[0] > 0.) * 4.,
        tl.log(1. + 256. * a[3]) * .42, tl.log(1. + 256. * a[4]) * .42,
        tl.log(1. + 256. * a[5]) * .42, a[6] / den * .27,
        tl.log(1. + 256. * a[7]) * .42, tl.log(1. + a[8]),
        a[9] * 2., a[10] * 2., a[11] * 4.,
        b[0] * 2., b[1] * 2., b[2] * 2., b[3] * 4.,
    )
    out = ()
    for k in tl.static_range(16):
        out += (vals[k].to(tl.bfloat16),)
    io = tl.arange(0, B * 16)
    word = tid * B + io // 16
    tl.store(X + word * 192 + 128 + io % 16, _pack(out, B, 16), word < N)


def add_history(x, ids, words, start, mapping, cache):
    n, k = ids.shape
    doc, sim, confidence = cache
    assert start % BLOCK == 0
    buf = x.new_zeros((12, n, k), dtype=torch.float32)
    meta = x.new_empty((n, 4), dtype=torch.float32)
    _lookup[(n,)](
        words, doc, sim[start:], confidence, ids, mapping, buf, meta, start, n,
        k, mapping.size(1), WINDOW, BLOCK, num_warps=4,
    )
    _put[(triton.cdiv(n * k, 256),)](x, buf, meta, n * k, k, 256, num_warps=4)
