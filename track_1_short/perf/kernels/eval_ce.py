"""Full-vocabulary Track 2 validation, with the bit-packed canonical mask."""
import torch
import triton
import triton.language as tl


@triton.jit
def _score(raw, base, mask, col, valid, tables, offsets, g, extra, ADJUST, PRE):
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
    capped = 36. * tl.sigmoid(score / 9.)
    if ADJUST is not None:
        # Keep the order and units of l2p20.calibration.predictors.
        plain = tl.load(PRE + col, valid, 0.).to(tl.float32)
        signals = (
            z, u, pair, triple, d2, d3, d4, extra, capped - 20., plain,
            z*g, u*g, skip*g, extra*g, z*z, u*u, pair*u, skip*u, triple*u, extra*u,
            pair*z, skip*z, extra*z, triple*z, skip*skip, extra*extra, plain*g,
        )
        delta = 0.
        for i in tl.static_range(len(signals)):
            delta += signals[i] * tl.load(ADJUST + i)
        capped = tl.minimum(42., capped + tl.minimum(12., tl.maximum(-12., delta)))
    return tl.where(drop != 0, -60., capped)


@triton.jit
def _eval_ce(LOGITS, ADJUST, UNSHIFTED, TARGETS, MASK, BASE, IDS, TABLES, CELLS, OUT, LOGP, IDS_OUT, MEMBERS, WEIGHT, BOOST, PROPOSALS, VOTE,
             K: tl.constexpr, V: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    y = tl.load(TARGETS + row).to(tl.int32)
    raw = LOGITS + row.to(tl.int64) * V
    plain = UNSHIFTED + row.to(tl.int64) * V if ADJUST is not None else None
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
    if K:
        # Keep a winner per residue while normalizing over the whole
        # vocabulary. Each CUDA block handles one stripe of 2048 IDs.
        stripe = tl.program_id(1)
        extra = tl.where((tl.arange(0, BLOCK) & 1024) == 0, lo, hi)
        acc = tl.full((BLOCK,), 0., tl.float32)
        picked = tl.full((BLOCK,), 0., tl.float32)
        winning = tl.full((BLOCK,), -100., tl.float32)
        best = tl.full((BLOCK,), 0, tl.int32)
        weighted = tl.full((BLOCK,), 0., tl.float32)
        pos = row*K + stripe*BLOCK + tl.arange(0, BLOCK)
        # Promote recent words and eligible retrieval proposals only
        # during selection. Keep the original scores for normalization.
        if MEMBERS is not None:
            members = tl.load(MEMBERS + pos)
            if PROPOSALS is not None:
                proposals = tl.load(PROPOSALS + pos)
            recent = tl.full((BLOCK,), 0., tl.float32)
        priority = winning
        for group in range(0, tl.cdiv(V, K)):
            col = group * K + stripe * BLOCK + tl.arange(0, BLOCK)
            score = _score(raw, BASE, mask, col, col < V, TABLES, offsets, g, extra, ADJUST, plain)
            prob = tl.where(col < V, tl.exp(score), 0.)
            acc += prob
            weighted += prob * score
            key = score
            if MEMBERS is not None:
                seen = ((members >> group) & 1).to(tl.float32)
                if PROPOSALS is not None:
                    proposed = ((proposals >> group) & 1).to(tl.float32)
                    seen = seen + VOTE * proposed
                key = score + BOOST * seen
            update = (col < V) & (key > priority)
            priority = tl.where(update, key, priority)
            if MEMBERS is not None:
                recent = tl.where(update, seen, recent)
            winning = tl.where(update, score, winning)
            best = tl.where(update, col, best)
            picked = tl.where(col == y, score, picked)
        slot = (row * (K // BLOCK) + stripe) * 3
        tl.store(OUT + slot, tl.sum(picked, 0))
        tl.store(OUT + slot + 1, tl.sum(acc, 0))
        tl.store(OUT + slot + 2, tl.sum(weighted, 0))
        if MEMBERS is not None:
            tl.store(WEIGHT + pos, recent)
        tl.store(LOGP + pos, winning)
        tl.store(IDS_OUT + pos, best)
        return
    extra = (lo, hi)

    # Scores are bounded by 42. Direct fp32 exponentiation
    # avoids a max reduction and a second read.
    acc = tl.full((BLOCK,), 0., tl.float32)
    picked = tl.full((BLOCK,), 0., tl.float32)
    for group in range(0, tl.cdiv(V, 2 * BLOCK)):
        for tile in tl.static_range(2):
            col = (group * 2 + tile) * BLOCK + tl.arange(0, BLOCK)
            score = _score(raw, BASE, mask, col, col < V, TABLES, offsets, g, extra[tile], ADJUST, plain)
            acc += tl.where(col < V, tl.exp(score), 0.)
            picked = tl.where(col == y, score, picked)
    target = tl.sum(picked, axis=0)
    tl.store(OUT + row, tl.log(tl.sum(acc, axis=0)) - target)


def eval_ce(logits, targets, mask, prior, ids, cells=None, *, buckets=0, members=None, boost=0., proposals=None, vote=0.,
            adjustment=None, unshifted=None):
    """Add the static priors, softcap, mask and normalize over all classes in one read."""
    n, vocab = logits.shape
    if adjustment is not None:
        assert adjustment.shape == (27,) and adjustment.is_contiguous()
        assert unshifted.shape == logits.shape and unshifted.is_contiguous()
    width = 2 * prior.extra.size(-1)
    assert width == 2048
    assert vocab % 8 == 0 and mask.shape == (vocab, vocab // 8)
    tables = (*prior.pairs.unbind(), prior.triples, *prior.extra.flatten(0, 1).unbind())
    assert len(ids) == len(tables) == 13 and all(t.shape == (n,) for t in ids)
    assert targets.shape == (n,) and all(t.size(1) == vocab for t in tables[:5])
    assert cells is None or (cells.shape == (n,) and cells.is_contiguous())
    assert all(t.is_contiguous() for t in (logits, targets, mask, prior.unigram, *ids, *tables))
    if buckets:
        # A padded power of two gives every token a distinct slot.
        # Unused slots keep score -100, below even a masked token (-60).
        # Each shortlist group contains at least eight real token IDs.
        assert 2048 <= buckets and buckets % 2048 == 0
        assert buckets <= vocab or (buckets == 65536 and vocab == 50304)
        partial = logits.new_empty((n, buckets // 2048, 3), dtype=torch.float32)
        logp = partial.new_empty((n, buckets))
        winners = partial.new_empty((n, buckets), dtype=torch.int32)
        if members is not None:
            assert members.shape == (n, buckets) and vocab <= buckets * 32
        if proposals is not None:
            assert members is not None and proposals.shape == members.shape
        weight = torch.empty_like(logp) if members is not None else None
        _eval_ce[(n, buckets // 2048)](logits, adjustment, unshifted, targets, mask, prior.unigram[0], ids, tables, cells,
                                       partial, logp, winners, members, weight, boost, proposals, vote, buckets, vocab, width, 2048, num_warps=8)
        target, total, weighted = partial.sum(1).unbind(1)
        log_z = total.log()
        stats = torch.stack([log_z, log_z - weighted / total], dim=1)
        result = log_z - target, stats, logp.sub_(log_z[:, None]), winners
        return (*result, weight) if members is not None else result
    out = logits.new_empty(n, dtype=torch.float32)
    _eval_ce[(n,)](logits, adjustment, unshifted, targets, mask, prior.unigram[0], ids, tables, cells, out, None, None, None, None, 0., None, 0., 0, vocab,
                   width, 1024, num_warps=4)
    return out
