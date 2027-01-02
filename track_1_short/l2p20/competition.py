"""Features relative to the strongest alternative continuations.

Use the same competitors at fit and score time. In particular, injecting
the target into the fitting sample must never decide which words the
model sees as competition.
"""

import torch
import triton
import triton.language as tl


# The 16 channels cover topic, alignment, neural history and word overlap.
CHANNELS = (96, 101, 105, 112, 115, 116, 117, 120, 122, 128, 132, 144, 148, 152, 160, 167)
COUNT = 48


def competitors(ids, logp):
    """Select by uncorrected probability before drawing the training sample."""
    scores, index = torch.topk(logp, COUNT, dim=1)
    return ids.gather(1, index), scores, index


def positions(ids, peers, buckets):
    """Point each sampled word and competitor at its shared retrieval result."""
    n, width = ids.shape
    peer, scores, _ = peers
    k = width - COUNT
    # Within either set every word has its own bucket. Write competitors
    # first so an overlap always resolves to the word in the training sample.
    keys = ids.long() & (buckets - 1)
    mapping = ids.new_zeros((n, buckets), dtype=torch.int16)
    slot = torch.arange(width, dtype=torch.int16, device=ids.device)[None, :].expand(n, -1)
    mapping.scatter_(1, keys[:, k:], slot[:, k:])
    mapping.scatter_(1, keys[:, :k], slot[:, :k])
    index = mapping.gather(1, keys[:, k:]).long()
    return mapping, (peer, scores, index)


@triton.jit
def _summarize(X, INDEX, LOGP, OUT, K: tl.constexpr, L: tl.constexpr, T: tl.constexpr,
               FIELDS: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, T)
    pos = row * L + j
    key = tl.load(INDEX + pos, j < L, 0).to(tl.int32)
    logp = tl.load(LOGP + pos, j < L, -100.).to(tl.float32)
    weight = tl.where(j < L, tl.exp(.7 * tl.maximum(-35., logp)), 0.)
    prob = weight / tl.maximum(tl.sum(weight, 0), 1.e-12)
    base = X + (row * K + key) * 192
    for z in tl.static_range(16):
        data = tl.load(base + FIELDS[z]).to(tl.float32)
        best = tl.max(tl.where(j < L, data, -1.e5), 0)
        tl.store(OUT + row * 32 + z, best)
        tl.store(OUT + row * 32 + 16 + z, tl.sum(prob * data, 0))


def summarize(x, peers):
    """Return one maximum and one probability-weighted mean per channel."""
    _, score, index = peers
    n, k, _ = x.shape
    assert index.is_contiguous() and score.is_contiguous() and x.is_contiguous()
    out = x.new_empty((n, 32))
    _summarize[(n,)](x, index, score, out, k, COUNT, triton.next_power_of_2(COUNT), CHANNELS,
                     num_warps=1)
    return out
