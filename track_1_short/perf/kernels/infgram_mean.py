"""Mean the 20 retrieved token embeddings without building a [tokens, 20, 768] tensor.

The backward transposes the sparse token-to-continuation map. Each query contributes
one gradient per distinct continuation, weighted by its multiplicity. Splitting long
lists into groups bounds work even for the most common tokens. Only rows that span
groups require fp32 atomics. All scratch sizes are static for CUDA graph capture.
"""
import torch
import triton
import triton.language as tl

SUPPORT = 20
GROUP = 16
CHANNELS = 128


@triton.jit
def _forward(W, IDS, OUT, STRIDE: tl.constexpr, D: tl.constexpr, K: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0)
    d = tl.program_id(1) * C + tl.arange(0, C)
    k = tl.arange(0, 32)
    tok = tl.load(IDS + row * STRIDE + k, k < K, other=0)
    values = tl.load(W + tok[:, None] * D + d[None, :], k[:, None] < K, other=0.)
    tl.store(OUT + row * D + d, tl.sum(values.to(tl.float32), 0) / K)


@triton.jit
def _count(IDS, COUNTS, SLOTS, N, STRIDE: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, 32)
    valid = (row[:, None] < N) & (k[None, :] < K)
    tok = tl.load(IDS + row[:, None] * STRIDE + k[None, :], valid, other=-1)
    same = tok[:, :, None] == tok[:, None, :]
    multiplicity = tl.sum(same.to(tl.int32), 2)
    first = tl.min(tl.where(same, k[None, None, :], 32), 2)
    keep = valid & (k[None, :] == first)
    # Each token owns a list. Reserve one slot on the first occurrence within this query.
    slot = tl.atomic_add(COUNTS + tok, 1, mask=keep, sem="relaxed")
    packed = tl.where(keep, (slot << 6) | multiplicity, 0)
    tl.store(SLOTS + row[:, None] * K + k[None, :], packed, valid)


@triton.jit
def _invert(IDS, SLOTS, ENDS, TOKENS, ROWS, TOTAL, STRIDE: tl.constexpr, K: tl.constexpr,
            G: tl.constexpr, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    item = tl.load(SLOTS + off, off < TOTAL, other=0)
    keep = item != 0
    row = off // K
    tok = tl.load(IDS + row * STRIDE + off % K, keep, other=0)
    start = tl.load(ENDS + tok - 1, keep & (tok > 0), other=0)
    slot = item >> 6
    index = start * G + slot
    tl.store(TOKENS + index // G, tok, keep & (slot % G == 0))
    tl.store(ROWS + index, (row << 6) | (item & 63), keep)


@triton.jit
def _reduce(DY, TOKENS, ROWS, COUNTS, ENDS, DW, V: tl.constexpr, D: tl.constexpr,
            K: tl.constexpr, G: tl.constexpr, C: tl.constexpr):
    group = tl.program_id(0)
    if group >= tl.load(ENDS + V - 1):
        return
    tok = tl.load(TOKENS + group)
    start = tl.load(ENDS + tok - 1, tok > 0, other=0)
    count = tl.load(COUNTS + tok)
    k = tl.arange(0, G)
    d = tl.program_id(1) * C + tl.arange(0, C)
    active = (group - start) * G + k < count
    item = tl.load(ROWS + group * G + k, active, other=0)
    dy = tl.load(DY + (item >> 6)[:, None] * D + d[None, :], active[:, None], other=0.)
    # Match mean's backward rounding before adding the repeated rows in fp32.
    grad = (dy.to(tl.float32) / K).to(dy.dtype).to(tl.float32)
    value = tl.sum(grad * (item & 63)[:, None].to(tl.float32), 0)
    if count <= G:
        tl.store(DW + tok * D + d, value)
    else:
        tl.atomic_add(DW + tok * D + d, value, sem="relaxed")


@torch.library.custom_op("nanogpt::infgram_mean", mutates_args=())
def _mean(weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    n, stride = ids.shape
    d = weight.size(1)
    assert weight.is_contiguous() and ids.is_contiguous() and ids.dtype == torch.int32
    assert d % CHANNELS == 0 and stride >= SUPPORT and 0 < n < 2**25
    out = weight.new_empty((n, d))
    _forward[(n, d // CHANNELS)](weight, ids, out, stride, d, SUPPORT, CHANNELS, num_warps=1)
    return out


@_mean.register_fake
def _(weight, ids):
    return weight.new_empty((ids.size(0), weight.size(1)))


@torch.library.custom_op("nanogpt::infgram_mean_backward", mutates_args=())
def _backward(dy: torch.Tensor, ids: torch.Tensor, vocab: int) -> torch.Tensor:
    n, stride = ids.shape
    d = dy.size(1)
    total = n * SUPPORT
    slots = ids.new_empty(total)
    counts = ids.new_zeros(vocab)
    _count[(triton.cdiv(n, 4),)](ids, counts, slots, n, stride, SUPPORT, 4, num_warps=4)

    # Round each list up to a whole group. At most one partial group per token.
    ends = ((counts + GROUP - 1) // GROUP).cumsum(0, dtype=torch.int32)
    capacity = vocab + triton.cdiv(total, GROUP)
    tokens = ids.new_empty(capacity)
    rows = ids.new_empty(capacity * GROUP)
    _invert[(triton.cdiv(total, 512),)](ids, slots, ends, tokens, rows, total, stride, SUPPORT,
                                       GROUP, 512, num_warps=4)
    dw = dy.new_zeros((vocab, d), dtype=torch.float32)
    _reduce[(capacity, d // CHANNELS)](dy.contiguous(), tokens, rows, counts, ends, dw, vocab, d,
                                      SUPPORT, GROUP, CHANNELS, num_warps=1)
    return dw.to(dy.dtype)


@_backward.register_fake
def _(dy, ids, vocab):
    return dy.new_empty((vocab, dy.size(1)))


class InfgramMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, ids):
        ctx.save_for_backward(ids)
        ctx.vocab = weight.size(0)
        return _mean(weight, ids)

    @staticmethod
    def backward(ctx, dy):
        ids, = ctx.saved_tensors
        return _backward(dy, ids, ctx.vocab), None
