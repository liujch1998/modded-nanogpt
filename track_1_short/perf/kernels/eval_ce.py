"""Full-vocabulary Track 2 validation, with the bit-packed canonical mask."""
import torch
import triton
import triton.language as tl


@triton.jit
def _score(raw, base, mask, col, valid, tables, offsets, g, extra):
    z = tl.load(raw + col, valid, other=0.).to(tl.float32)
    u = tl.load(base + col, valid, other=0.).to(tl.float32) + 5.
    lifted = ()
    for k in tl.static_range(5):
        p = offsets[k]
        lift = tl.load(tables[k] + p + col, valid & (p >= 0), other=0)
        lifted += (lift.to(tl.float32) / 16.,)
    pair, d2, d3, d4, triple = lifted
    # Short-context adjustments share evidence with the neural score
    # and each other. Calibrate these interactions before the softcap.
    skip = (d2 + d3 + d4) / 3.
    score = 4.59 + z * (.73 + .135 * g + .008 * z) + u * (.84 + .02 * g + .013 * u)
    score += pair * (.71 - .10 * g - .021 * z + .017 * u)
    score += triple * (.62 - .01 * g - .015 * z + .03 * u + .006 * triple)
    score += d2 * (.165 - .125 * g) + d3 * (.205 - .08 * g) + d4 * (.28 - .145 * g)
    score -= skip * (.025 * z + .11 * u + .10 * skip)
    score += extra * (.90 - .155 * g - .025 * z + .07 * u + .025 * triple + .16 * skip - .004 * extra)
    bits = tl.load(mask + (col // 8), valid, other=0).to(tl.int32)
    drop = (bits >> (col % 8)) & 1
    return tl.where(drop != 0, -60., 36. * tl.sigmoid(score / 9.))


@triton.jit
def _eval_ce(LOGITS, TARGETS, MASK, BASE, IDS, TABLES, CELLS, OUT, V: tl.constexpr, W: tl.constexpr,
             BLOCK: tl.constexpr):
    row = tl.program_id(0)
    y = tl.load(TARGETS + row).to(tl.int32)
    raw = LOGITS + row.to(tl.int64) * V
    x = tl.load(IDS[0] + row).to(tl.int64)
    mask = MASK + x * (V // 8)
    # The confidence class groups each match length into 25 cells.
    # Trust the shifted logits more for longer matches and downweight
    # the shorter-context priors. All features use the input prefix.
    g = 0.
    if CELLS is not None:
        g = (tl.load(CELLS + row).to(tl.int32) // 25 - 2) * 0.30
    # 64-bit arithmetic for tables above 2^31 entries. Missing rows stay negative.
    offsets = (x * V,)
    for k in tl.static_range(1, 5):
        offsets += (tl.load(IDS[k] + row).to(tl.int64) * V,)
    # Accumulate all short rows just once. The nibbles adjust the two
    # halves of each 2048-token block. The weights follow the two input
    # spacings, with one coefficient per prediction horizon.
    weights = (.60, .22, .185, .25, .27, .16, .145, .20)
    j = tl.arange(0, BLOCK) % (W // 2)
    lo = tl.full((BLOCK,), 0., tl.float32)
    hi = tl.full((BLOCK,), 0., tl.float32)
    for k in tl.static_range(8):
        p = tl.load(IDS[k + 5] + row).to(tl.int64) * (W // 2)
        word = tl.load(TABLES[k + 5] + p + j, p >= 0, other=0x77).to(tl.int32)
        a = ((word & 15) - 7).to(tl.float32)
        b = ((word >> 4) - 7).to(tl.float32)
        lo += a * tl.abs(a) * (weights[k] / 16.)
        hi += b * tl.abs(b) * (weights[k] / 16.)
    extra = (lo, hi)

    # The softcap bounds each logit by 36. Direct fp32 exponentiation
    # avoids a max reduction and a second read.
    acc = tl.full((BLOCK,), 0., tl.float32)
    picked = tl.full((BLOCK,), 0., tl.float32)
    for group in range(0, tl.cdiv(V, 2 * BLOCK)):
        for tile in tl.static_range(2):
            col = (group * 2 + tile) * BLOCK + tl.arange(0, BLOCK)
            score = _score(raw, BASE, mask, col, col < V, TABLES, offsets, g, extra[tile])
            acc += tl.where(col < V, tl.exp(score), 0.)
            picked = tl.where(col == y, score, picked)
    target = tl.sum(picked, axis=0)
    tl.store(OUT + row, tl.log(tl.sum(acc, axis=0)) - target)


def eval_ce(logits, targets, mask, prior, ids, cells=None):
    """Add the static priors, softcap, mask and normalize over all classes in one read."""
    n, vocab = logits.shape
    width = 2 * prior.extra.size(-1)
    assert width == 2048
    assert vocab % 8 == 0 and mask.shape == (vocab, vocab // 8)
    tables = (*prior.pairs.unbind(), prior.triples, *prior.extra.flatten(0, 1).unbind())
    assert len(ids) == len(tables) == 13 and all(t.shape == (n,) for t in ids)
    assert targets.shape == (n,) and all(t.size(1) == vocab for t in tables[:5])
    assert cells is None or (cells.shape == (n,) and cells.is_contiguous())
    assert all(t.is_contiguous() for t in (logits, targets, mask, prior.unigram, *ids, *tables))
    out = logits.new_empty(n, dtype=torch.float32)
    _eval_ce[(n,)](logits, targets, mask, prior.unigram[0], ids, tables, cells, out, vocab,
                   width, 1024, num_warps=4)
    return out
