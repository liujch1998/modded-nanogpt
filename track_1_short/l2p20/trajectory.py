"""Candidate-wise logits under earlier information sets and moving contexts."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from track_1_short.l2p50.features import _pack


@triton.jit
def _weights(DOC, SIM, OUT, START, N, W: tl.constexpr, Q: tl.constexpr, B: tl.constexpr, T):
    row = tl.program_id(0)
    k = tl.arange(0, B)
    here = row + START
    j = here - here % Q - W + k
    delta = here - j
    valid = (j >= 0) & (k < W + Q) & (delta >= 1) & (delta <= W)
    valid = valid & (tl.load(DOC + j, valid, -1) == tl.load(DOC + here))
    pos = row * (W + Q) + k
    z = tl.load(SIM + START * (W + Q) + pos, valid, -100.0).to(tl.float32)
    top = tl.max(z, axis=0)
    p = tl.where(valid, tl.exp((z - top) * T), 0.0)
    prob = p / tl.maximum(1e-8, tl.sum(p, 0))
    tl.store(OUT + pos, prob, k < W + Q)


@triton.jit
def _fill(X, IDS, RAW, DOC, V, K: tl.constexpr, START, N, EXTRA, B: tl.constexpr):
    pos = tl.program_id(0) * B + tl.arange(0, B)
    row = pos // K
    ok = pos < N * K
    col = tl.load(IDS + pos, ok, 0)
    r = row + START
    c = tl.load(DOC + r, ok, -2)
    raw = tl.load(RAW + (row + EXTRA) * V + col, ok, 0.0).to(tl.float32)
    vals = ()
    for b in tl.static_range(4):
        delay = 1 << b
        valid = ok & (r >= delay) & (tl.load(DOC + r - delay, ok & (r >= delay), other=-1) == c)
        if b >= 2:
            index = EXTRA + (b - 1) * N + row
            valid = ok & (r >= 1) & (tl.load(DOC + r - 1, ok & (r >= 1), other=-1) == c)
        else:
            index = row + EXTRA - delay
        y = tl.load(RAW + index * V + col, valid, 0.0).to(tl.float32)
        vals += (tl.where(valid, y, raw),)
    a, b0, d, e = vals
    am = tl.maximum(a, b0)
    dn = d - e
    data = (
        (a + 3.0) * 0.25,
        (b0 + 3.0) * 0.25,
        (d + 3.0) * 0.25,
        (e + 3.0) * 0.25,
        (raw - a) * 0.4,
        (raw - b0) * 0.4,
        (raw - d) * 0.4,
        (raw - e) * 0.4,
        (a - b0) * 0.4,
        (a - d) * 0.4,
        (a - e) * 0.4,
        dn * 0.5,
        tl.abs(a - b0) * 0.5,
        tl.abs(raw - e) * 0.5,
        tl.abs(raw - a) * 0.5,
        tl.abs(dn) * 0.5,
    )
    pack = ()
    for i in tl.static_range(16):
        pack += (data[i].to(tl.bfloat16),)
    out = tl.program_id(0) * B * 16 + tl.arange(0, B * 16)
    tl.store(X + (out // 16) * 256 + 192 + out % 16, _pack(pack, B, 16), out < N * K * 16)


def predictions(hidden, weight, cache, start, n):
    """Project the current state and two mixtures of earlier states together."""
    from track_1_short.l2p20.history import BLOCK, WINDOW

    doc, sim, _ = cache
    w, q = WINDOW, BLOCK
    assert start % q == 0 and n % q == 0
    older = min(2, start)
    x = hidden[start - older : start + n].bfloat16()
    content = F.pad(hidden[max(0, start - w) : start + n].bfloat16(), (0, 0, max(w - start, 0), 0))
    values = content.unfold(0, w + q, q).transpose(1, 2)
    assert values.size(0) == n // q and values.size(1) == w + q

    def pool(temperature):
        weights = hidden.new_empty((n, w + q), dtype=torch.bfloat16)
        _weights[(n,)](doc, sim, weights, start, n, w, q, triton.next_power_of_2(w + q), temperature, num_warps=4)
        return torch.bmm(weights.view(-1, q, w + q), values).view(n, -1)

    combined = torch.cat([x, pool(22.0), pool(9.0)], 0)
    logits = combined @ weight.bfloat16()
    return logits[older : older + n], (logits, older)


def add(out, idx, raw, doc, start):
    """Expose the changes from the preceding two predictions and the two mixtures."""
    z, extra = raw
    n, k = idx.shape
    assert out.shape == (n, k, 256) and out.is_contiguous()
    # During fitting the sampled IDs are a slice of the competitors'
    # table. The packed kernel expects consecutive rows of length k.
    _fill[(triton.cdiv(n * k, 128),)](
        out, idx.contiguous(), z, doc, z.size(1), k, start, n, extra, 128, num_warps=4
    )
