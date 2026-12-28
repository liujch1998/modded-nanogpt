"""Learn an additive logit shift for each *distinct* retrieved continuation.

Each source combines a confidence adjustment with a token-specific term.
The recent vocabulary also uses the score before its adjustment. Apply each
source once per token before the softcap, even for repeated votes. During
sampled training, candidates outside the current softmax are ignored. The CE
kernel already computes the gradient of each raw logit, which is also the
gradient of its additive shift.
"""
import torch
import triton
import triton.language as tl

from track_1_short.perf.kernels.infgram_bins import NUM_CLASSES

BIAS_ROWS = NUM_CLASSES * 20
LOCAL_BASE = 21
LOCAL = BIAS_ROWS + 50304
LOCAL_TOK = LOCAL + 128 * 4 * 2
NEIGHBOR_BASE = 28
NEIGHBORS = 128
# These votes include weaker, shorter matches. Reduce their step size
# by scaling both the additive correction and its derivative.
NEIGHBOR_SCALE = 0.5
GRAD_SHARDS = 16
NEIGHBOR = LOCAL_TOK + 50304
NEIGHBOR_TOK = NEIGHBOR + 8 * 4 * 8 * 32 * 2
RECENT_BASE = NEIGHBOR_BASE + NEIGHBORS
RECENT_SIZE = 64
RECENT = NEIGHBOR_TOK + 50304
# The CPU packs frequency, repetition and age into a single feature.
# Condition that feature on the match length and on the raw logit.
RECENT_SCORE = RECENT + 16 * 6 * 8 * 8
RECENT_TOK = RECENT_SCORE + 16 * 6 * 8 * 12
BIAS_SIZE = RECENT_TOK + 50304


@triton.jit
def _shift(X, IDS, CELL, BIAS, POS, GROUP, N, V: tl.constexpr, S: tl.constexpr, ROWS: tl.constexpr,
           OFFSET: tl.constexpr, SAMPLED: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, 32)
    valid = (row[:, None] < N) & (k[None, :] < 20)
    ids = tl.load(IDS + row[:, None] * S + k[None, :], valid, other=-1)
    same = ids[:, :, None] == ids[:, None, :]
    votes = tl.sum(same.to(tl.int32), axis=2)
    first = tl.min(tl.where(same, k[None, None, :], 32), axis=2)
    keep = valid & (first == k[None, :])
    if SAMPLED:
        column = tl.load(POS + ids, keep, other=-1)
        keep = keep & (column >= 0) & (column < V)
    else:
        column = ids
    cell = tl.load(CELL + row, row < N, other=0).to(tl.int32)
    group = cell[:, None] * 20 + votes - 1
    shared = tl.load(BIAS + group, keep, other=0.)
    token = tl.load(BIAS + OFFSET + ids, keep, other=0.)
    addr = X + row[:, None].to(tl.int64) * V + column
    raw = tl.load(addr, keep, other=0.).to(tl.float32)
    tl.store(addr, raw + (shared + token), keep)
    # A negative entry marks either a duplicate or a token absent from the sampled vocabulary.
    tl.store(GROUP + row[:, None] * 20 + k[None, :], tl.where(keep, group, -1), valid)


@torch.library.custom_op("nanogpt::hint_shift", mutates_args={"logits"})
def shift_logits(logits: torch.Tensor, ids: torch.Tensor, cells: torch.Tensor, bias: torch.Tensor,
                 pos: torch.Tensor | None) -> torch.Tensor:
    n, v = logits.shape
    assert logits.is_contiguous() and cells.is_contiguous() and ids.is_contiguous()
    assert ids.size(0) == cells.size(0) == n
    assert ids.size(1) == RECENT_BASE + RECENT_SIZE
    groups = ids.new_empty((n, 24 + RECENT_SIZE))
    _shift[(triton.cdiv(n, 4),)](logits, ids, cells, bias, pos, groups, n, v, ids.size(1), 4,
                                 BIAS_ROWS, pos is not None, num_warps=4)
    # Keep the updates ordered. They can touch the same logit.
    _local_shift[(triton.cdiv(n, 16),)](logits, ids, bias, pos, groups, n, v, ids.size(1), 16,
                                         LOCAL_BASE, LOCAL, LOCAL_TOK, pos is not None, num_warps=4)
    _neighbors[(triton.cdiv(n * NEIGHBORS, 256),)](
        logits, ids, pos, bias, NEIGHBOR_SCALE, n, v, ids.size(1), NEIGHBOR_BASE, NEIGHBORS,
        NEIGHBOR, NEIGHBOR_TOK, pos is not None, False, 1, 256)
    _recent[(triton.cdiv(n * RECENT_SIZE, 256),)](
        logits, ids, cells, bias, pos, groups, n, v, ids.size(1), RECENT_BASE, RECENT_SIZE,
        RECENT, RECENT_SCORE, RECENT_TOK, pos is not None, 256)
    return groups


@shift_logits.register_fake
def _(logits, ids, cells, bias, pos):
    return ids.new_empty((ids.size(0), 24 + RECENT_SIZE))


@triton.jit
def _shift_grad(DY, IDS, GROUP, POS, DB, SCALE, N, V: tl.constexpr, S: tl.constexpr,
                OFFSET: tl.constexpr, SAMPLED: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // 20
    group = tl.load(GROUP + i, i < N, other=-1)
    keep = group >= 0
    ids = tl.load(IDS + row * S + i % 20, keep, other=0)
    if SAMPLED:
        column = tl.load(POS + ids, keep, other=0)
    else:
        column = ids
    g = tl.load(DY + row.to(tl.int64) * V + column, keep, other=0.).to(tl.float32) * SCALE
    tl.atomic_add(DB + group, g, keep, sem="relaxed")
    tl.atomic_add(DB + OFFSET + ids, g, keep, sem="relaxed")


@torch.library.custom_op("nanogpt::hint_shift_grad", mutates_args=())
def shift_grad(dy: torch.Tensor, ids: torch.Tensor, groups: torch.Tensor, pos: torch.Tensor | None,
               scale: float, size: int) -> torch.Tensor:
    db = dy.new_zeros(size, dtype=torch.float32)
    n = ids.size(0)
    _local_grad[(triton.cdiv(n * 4, 256),)](dy, ids, groups, pos, db, scale, n, dy.size(1), ids.size(1),
                                            LOCAL_BASE, LOCAL, LOCAL_TOK, pos is not None, 256)
    _shift_grad[(triton.cdiv(n * 20, 256),)](dy, ids, groups, pos, db, scale, n * 20,
                                             dy.size(1), ids.size(1), BIAS_ROWS, pos is not None, 256)
    # Common candidates and confidence classes attract many concurrent
    # atomics. Accumulate into 16 independent shards, then sum each row.
    count = RECENT - NEIGHBOR
    partial = db.new_zeros((count, GRAD_SHARDS))
    _neighbors[(triton.cdiv(n * NEIGHBORS, 256),)](
        dy, ids, pos, partial, scale * NEIGHBOR_SCALE, n, dy.size(1), ids.size(1), NEIGHBOR_BASE, NEIGHBORS,
        0, NEIGHBOR_TOK - NEIGHBOR, pos is not None, True, GRAD_SHARDS, 256)
    _combine[(triton.cdiv(count, 128),)](partial, db, NEIGHBOR, count, GRAD_SHARDS, 128)
    _recent_grad[(triton.cdiv(n * RECENT_SIZE, 256),)](
        dy, ids, groups, pos, db, scale, n, dy.size(1), ids.size(1), RECENT_BASE, RECENT_SIZE,
        RECENT, RECENT_SCORE, RECENT_TOK, pos is not None, 256)
    return db


@shift_grad.register_fake
def _(dy, ids, groups, pos, scale, size):
    return dy.new_empty(size, dtype=torch.float32)


@triton.jit
def _local_shift(X, IDS, BIAS, POS, GROUP, N, V: tl.constexpr, S: tl.constexpr, ROWS: tl.constexpr,
                 BASE: tl.constexpr, OFFSET: tl.constexpr, TOK: tl.constexpr, SAMPLED: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, 4)
    j = tl.arange(0, 32)
    length = tl.load(IDS + row * S + BASE + 4, row < N, other=0)
    n = tl.load(IDS + row * S + BASE + 5, row < N, other=0)
    dist = tl.load(IDS + row * S + BASE + 6, row < N, other=0)
    age = (dist > 4).to(tl.int32) + (dist > 16).to(tl.int32) + (dist > 128).to(tl.int32)
    bucket = (tl.minimum(length, 7) * 4 + tl.minimum(3, n - 1)) * 4 + age
    ids = tl.load(IDS + row[:, None] * S + BASE + k[None, :], k[None, :] < n[:, None], other=-1)
    same = ids[:, :, None] == ids[:, None, :]
    keep = (ids >= 0) & (tl.min(tl.where(same, k[None, None, :], 4), 2) == k[None, :])
    votes = tl.sum(same.to(tl.int32), axis=2)
    primary = tl.load(IDS + row[:, None] * S + j[None, :], (row[:, None] < N) & (j[None, :] < 20), other=-2)
    hits = tl.sum((ids[:, :, None] == primary[:, None, :]).to(tl.int32), axis=2)
    group = (bucket[:, None] * 4 + votes - 1) * 2 + (hits > 0).to(tl.int32)
    if SAMPLED:
        column = tl.load(POS + ids, keep, other=-1)
        keep = keep & (column >= 0) & (column < V)
    else:
        column = ids
    shift = tl.load(BIAS + OFFSET + group, keep, other=0.) + tl.load(BIAS + TOK + ids, keep, other=0.)
    addr = X + row[:, None].to(tl.int64) * V + column
    raw = tl.load(addr, keep, other=0.).to(tl.float32)
    tl.store(addr, raw + shift, keep)
    tl.store(GROUP + 20 * N + row[:, None] * 4 + k[None, :], tl.where(keep, group, -1), row[:, None] < N)


@triton.jit
def _local_grad(DY, IDS, GROUP, POS, DB, SCALE, N, V: tl.constexpr, S: tl.constexpr, BASE: tl.constexpr,
                OFFSET: tl.constexpr, TOK: tl.constexpr, SAMPLED: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // 4
    group = tl.load(GROUP + N * 20 + i, i < N * 4, other=-1)
    keep = group >= 0
    ids = tl.load(IDS + row * S + i % 4 + BASE, keep, other=0)
    if SAMPLED:
        column = tl.load(POS + ids, keep, other=0)
    else:
        column = ids
    grad = tl.load(DY + row.to(tl.int64) * V + column, keep, other=0.).to(tl.float32) * SCALE
    tl.atomic_add(DB + OFFSET + group, grad, keep, sem="relaxed")
    tl.atomic_add(DB + TOK + ids, grad, keep, sem="relaxed")


@triton.jit
def _neighbors(X, IDS, POS, BIAS, SCALE, N, V: tl.constexpr, S: tl.constexpr,
               START: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr, TOKEN: tl.constexpr,
               SAMPLED: tl.constexpr, BACKWARD: tl.constexpr, SHARDS: tl.constexpr, BLOCK: tl.constexpr):
    # The CPU guarantees at most one entry per token for a given row.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // K
    pair = tl.load(IDS + row * S + START + i % K, i < N * K, other=-1)
    keep = pair >= 0
    token = pair & 65535
    if SAMPLED:
        column = tl.load(POS + token, keep, other=-1)
        keep = keep & (column >= 0) & (column < V)
    else:
        column = token
    ptr = X + row.to(tl.int64) * V + column
    value = tl.load(ptr, keep, other=0.).to(tl.float32)
    group = GROUP + (pair >> 16)
    word = TOKEN + token
    if BACKWARD:
        shard = (i ^ row) % SHARDS
        g = value * SCALE
        tl.atomic_add(BIAS + group * SHARDS + shard, g, keep, sem="relaxed")
        tl.atomic_add(BIAS + word * SHARDS + shard, g, keep, sem="relaxed")
    else:
        b = tl.load(BIAS + group, keep, other=0.) + tl.load(BIAS + word, keep, other=0.)
        tl.store(ptr, value + b * SCALE, keep)


@triton.jit
def _combine(PARTIAL, DB, OFFSET: tl.constexpr, N: tl.constexpr, SHARDS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    shard = tl.arange(0, SHARDS)
    values = tl.load(PARTIAL + row[:, None] * SHARDS + shard[None, :], row[:, None] < N, other=0.)
    tl.store(DB + OFFSET + row, tl.sum(values, 1), row < N)


@triton.jit
def _recent(LOGITS, IDS, CELLS, BIAS, POS, GROUPS, N, V: tl.constexpr, S: tl.constexpr,
            START: tl.constexpr, K: tl.constexpr, KEY: tl.constexpr, LEVEL: tl.constexpr, TOKEN: tl.constexpr,
            SAMPLED: tl.constexpr, BLOCK: tl.constexpr):
    # Once per unique token. This runs after the three other shifts so the
    # score bin can account for how strongly they already favor that token.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // K
    pair = tl.load(IDS + row * S + START + i % K, i < N * K, other=-1)
    token, meta = pair & 65535, pair >> 16
    valid = pair >= 0
    if SAMPLED:
        col = tl.load(POS + token, valid, other=-1)
        valid = valid & (col >= 0) & (col < V)
    else:
        col = token
    addr = LOGITS + row.to(tl.int64) * V + col
    raw = tl.load(addr, valid, other=0.).to(tl.float32)
    score = tl.maximum(0., tl.minimum(11., (raw + 12.) / 2.5)).to(tl.int32)
    length = tl.load(CELLS + row, row < N, other=0).to(tl.int32) // 25
    a = meta * 8 + length
    b = meta * 12 + score
    shift = tl.load(BIAS + KEY + a, valid, other=0.) + tl.load(BIAS + LEVEL + b, valid, other=0.)
    shift += tl.load(BIAS + TOKEN + token, valid, other=0.)
    tl.store(addr, raw + shift, valid)
    # Keep the feature indices from the forward pass. The discretized raw
    # logit contributes no derivative through the bin selection.
    tl.store(GROUPS + 24 * N + i, tl.where(valid, a + 8192 * b, -1), i < N * K)


@triton.jit
def _recent_grad(DY, IDS, GROUPS, POS, DB, SCALE, N, V: tl.constexpr, S: tl.constexpr,
                 START: tl.constexpr, K: tl.constexpr, KEY: tl.constexpr, LEVEL: tl.constexpr, TOKEN: tl.constexpr,
                 SAMPLED: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // K
    group = tl.load(GROUPS + N * 24 + i, i < N * K, other=-1)
    valid = group >= 0
    token = tl.load(IDS + row * S + START + i % K, valid, other=0) & 65535
    if SAMPLED:
        col = tl.load(POS + token, valid, other=0)
    else:
        col = token
    grad = tl.load(DY + row.to(tl.int64) * V + col, valid, other=0.).to(tl.float32) * SCALE
    tl.atomic_add(DB + KEY + group % 8192, grad, valid, sem="relaxed")
    tl.atomic_add(DB + LEVEL + group // 8192, grad, valid, sem="relaxed")
    tl.atomic_add(DB + TOKEN + token, grad, valid, sem="relaxed")
