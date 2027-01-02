"""Directional word associations at longer distances in the reversed index."""

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from track_1_short.perf.kernels.infgram_prior import _chunks

# The first four distances already have their own bigram tables.
LAGS = (5, 7, 9, 12, 16, 21, 27, 34, 42, 52, 66, 85, 110, 144, 191)


@triton.jit
def _counts(TOK, DOC, COUNT, N, WIDTH: tl.constexpr, D: tl.constexpr, STEPS: tl.constexpr, B: tl.constexpr):
    # Original text runs from right to left in this array. Include an
    # overlap of D words at each chunk boundary to count every anchor once.
    idx = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(TOK + idx + D, idx < N, 65535).to(tl.int32)
    doc = tl.load(DOC + idx + D, idx < N, -1)
    for k in tl.static_range(len(STEPS)):
        j = idx + D - STEPS[k]
        y = tl.load(TOK + j, idx < N, 65535).to(tl.int32)
        other = tl.load(DOC + j, idx < N, 0)
        valid = (other == doc) & (y < 50256) & (x < 50256) & (x != y)
        tl.atomic_add(COUNT + x.to(tl.int64) * WIDTH + y, 1, valid, sem="relaxed")


def count_pairs(tokens, rank, size, vocab, device, *, chunk=32 << 20, lags=LAGS):
    counts = torch.zeros(vocab, vocab, device=device, dtype=torch.int32)
    d = max(lags)
    for tok in _chunks(tokens, rank, size, d, chunk, device):
        n = len(tok) - d
        # The index stores the document separator as 0xffff.
        doc = (tok.view(torch.int16) == -1).cumsum(0, dtype=torch.int32)
        _counts[(triton.cdiv(n, 1024),)](tok, doc, counts, n, vocab, d, lags, 1024)
    if size > 1:
        dist.all_reduce(counts)
    # The 100B table fits in int32, but the row and column sums need int64.
    if counts.min().item() < 0:
        raise OverflowError("Long-distance word counts overflowed int32")
    return counts


@torch.no_grad()
def build_associations(tokens, result, rank, size):
    """Fill a static int8 table of smoothed log-ratios before training."""
    vocab = len(result)
    assert result.shape == (vocab, vocab) and result.dtype == torch.int8
    assert vocab % size == 0
    counts = count_pairs(tokens, rank, size, vocab, result.device)
    freq = counts.sum(0, dtype=torch.int64)
    totals = counts.sum(1, dtype=torch.int64)
    freq = freq.float() / totals.sum().clamp_min(1)
    block = vocab // size
    first = rank * block
    local = torch.empty_like(result[:block])
    for i in range(0, block, 512):
        sl = slice(first + i, first + min(i + 512, block))
        expected = totals[sl, None].float() * freq
        # Discount one observation. Smooth the ratio towards independence,
        # particularly for word pairs with few occurrences.
        adjust = (counts[sl].float() - 1).clamp_min_(0) + 2. + .17 * expected
        scores = (adjust / (1.17 * expected + 2.)).log_().mul_(16).round_().clamp_(-127, 127)
        scores.diagonal(sl.start).zero_()
        local[i:i + len(scores)].copy_(scores)
    if size > 1:
        dist.all_gather_into_tensor(result, local)
    else:
        result.copy_(local)
