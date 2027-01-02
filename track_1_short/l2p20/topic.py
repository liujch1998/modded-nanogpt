"""Relate each proposed continuation to the visible words in its document."""

import torch
import triton
import triton.language as tl

from track_1_short.l2p50.features import _pack

# Use every one of the most recent 32 tokens, then one out of every four.
WORDS = 128


@triton.jit
def _features(OUT, WORDS, DOC, IDS, BASE, PRIOR, START, K: tl.constexpr, V: tl.constexpr,
              W: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    i = START + row
    c = tl.program_id(1) * B + tl.arange(0, B)
    t = tl.arange(0, W)
    d = tl.where(t < 32, t, 32 + (t - 32) * 4)
    j = i - d
    present = (j >= 0) & (tl.load(DOC + j, j >= 0, -1) == tl.load(DOC + i))
    word = tl.load(WORDS + j, present, 0).to(tl.int32)
    present = present & (word < 50256)
    pos = row * K + c
    y = tl.load(IDS + pos, c < K, 0)
    freq = -tl.load(BASE + word) - 5.
    wt = tl.minimum(12., tl.maximum(0., freq - 4.))
    recent = tl.rsqrt(d.to(tl.float32) + 1.)
    total = tl.maximum(tl.sum(present.to(tl.float32), 0), 1.)
    den = tl.maximum(tl.sum(tl.where(present, recent, 0.), 0), 1.)
    ww = tl.maximum(tl.sum(tl.where(present, wt, 0.), 0), 1.)
    mask = word[None, :] != y[:, None]
    offset = word[None, :].to(tl.int64) * V + y[:, None]

    # Aggregate both positive and negative evidence. Include statistics
    # with exact word repeats suppressed and a near / far split.
    v = tl.load(PRIOR + offset, present[None, :], 0).to(tl.float32) / 16.
    a = tl.maximum(v, 0.)
    b = tl.minimum(v, 0.)
    ns = tl.where(mask, v, 0.)
    strong = tl.maximum(0., ns - 1.)
    u = tl.where(d[None, :] < 8, v, 0.)
    far = tl.where(d[None, :] >= 8, ns, 0.)
    vals = (
        tl.max(a, 1) * .4, tl.min(b, 1) * .35, tl.sum(a, 1) / total, tl.sum(b, 1) / total,
        tl.sum(v * recent[None, :], 1) / den, tl.sum(a * wt[None, :], 1) / ww,
        tl.sum(b * wt[None, :], 1) / ww, tl.sum(a * a, 1) / total * .4,
        tl.max(ns, 1) * .4, tl.max(a * recent[None, :], 1) * .4,
        tl.log(1. + tl.sum(strong * recent[None, :], 1)) * .6,
        tl.log(1. + tl.sum(strong, 1)) * .6, tl.max(u, 1) * .4, tl.max(far, 1) * .4,
        tl.sum(u, 1) * .125, tl.sum(far, 1) / total,
    )
    L: tl.constexpr = 16
    out = ()
    for z in tl.static_range(L):
        out += (vals[z].to(tl.bfloat16),)
    io = tl.arange(0, B * L)
    idx = row * K + tl.program_id(1) * B + io // L
    tl.store(OUT + idx * 192 + 96 + io % L, _pack(out, B, L), idx < (row + 1) * K)


def add_topic(x, winners, inputs, start, prior, doc):
    n, k = winners.shape
    block = min(k, 32)
    table = prior.associations
    _features[(n, triton.cdiv(k, block))](
        x, inputs, doc, winners, prior.unigram[0], table,
        start, k, len(table), WORDS, block, num_warps=4,
    )
