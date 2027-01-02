"""Learn a correction to the dense base logits on training examples.

The first rows of the existing calibration set supply all observations.
This fit, feature extraction for the MLP, and MLP training all run on the
training timer. The resulting coefficients are frozen for validation.
"""
import numpy as np
import torch
import torch.distributed as dist

# The score kernel uses these same 27 terms for every class in the
# vocabulary. No dense per-position feature tensor is needed there.
NUM_TERMS = 27
ROWS = 8192
RIDGE = 0.006
SCALE = 0.82
ITERATIONS = 5


def predictors(feats):
    """Undo the normalization of the first columns in l2p50.features."""
    raw, z, _, u, pair, triple, d2, d3, d4, extra, g, _, _, norm, _, _, lp = feats[..., :17].float().unbind(-1)
    raw = raw * 4. - 3.
    z = z * 4.
    u = u / .35 + 2.
    pair = pair * 2.
    triple = triple * 2.
    skip = (d2 + d3 + d4) / 3.
    extra = extra / 1.5
    # The normalizer and log probability together give the score
    # after the softcap, centered at 20.
    original = (norm + lp) * 4.
    return torch.stack((
        z, u, pair, triple, d2, d3, d4, extra, original, raw,
        z*g, u*g, skip*g, extra*g, z*z, u*u, pair*u, skip*u, triple*u, extra*u,
        pair*z, skip*z, extra*z, triple*z, skip*skip, extra*extra, raw*g,
    ), dim=-1)


def solve(x, mass, hit):
    """Damped Newton steps on the conditional likelihood of sampled groups.

    The base probability of each group is the sum over its members.
    Condition on a shortlist hit here. The subsequent MLP fit includes
    rows without hits and the mass outside the shortlist.
    """
    x = x - x.mean(1, keepdim=True)
    n, _, k = x.shape
    assert k == NUM_TERMS
    xt = x.reshape(-1, k).T.contiguous()
    w = x.new_zeros(k)
    present = hit.amax(1, keepdim=True).float()
    for _ in range(ITERATIONS):
        prob = (mass + x @ w).softmax(1) * present
        weighted = prob[..., None] * x
        mean = weighted.sum(1)
        grad = xt @ (prob - hit.float()).flatten()
        hessian = xt @ weighted.reshape(-1, k) - mean.T @ mean
        system = torch.cat([hessian, grad[:, None]], 1)
        if dist.is_initialized():
            dist.all_reduce(system, op=dist.ReduceOp.AVG)

        # Only a 27 by 28 system moves to the CPU. Solve in float64
        # because terms from neighboring suffixes can be correlated.
        a = system.cpu().numpy().astype(np.float64) / n
        prev = w.cpu().numpy()
        dw = np.linalg.solve(a[:, :k] + np.eye(k) * RIDGE, a[:, k] + RIDGE * prev)
        rate = min(1., .24 / max(1.e-6, np.abs(dw).max()))
        w.copy_(torch.from_numpy(prev - dw * rate))
    return w * SCALE


@torch.no_grad()
def fit(model, x, rows, inputs, targets, hints, cells, bias):
    from track_1_short.l2p50.scorer import BUCKETS, PRIORITY, SAMPLES, TRAIN_CANDIDATES, positions, shortlist
    from track_1_short.l2p50.features import document_words, features
    from track_1_short.perf.kernels.eval_ce import eval_ce
    from track_1_short.perf.kernels.infgram_bias import shift_logits

    rng = torch.Generator(device=x.device).manual_seed(torch.initial_seed() + 37)
    prior = model.prior
    samples, masses, hits = [], [], []
    block = 512
    assert len(x) >= ROWS and ROWS % block == 0
    for lo in range(0, ROWS, block):
        s = slice(lo, lo + block)
        ids = tuple(t[s] for t in rows)
        raw = x[s].bfloat16() @ model.lm_head.weight.bfloat16()
        shifted = raw.clone()
        groups = shift_logits(shifted, hints[s], cells[s], bias, None, prior.unigram[0])
        members = document_words(inputs, lo, len(raw), BUCKETS)
        _, stats, logp, winners, recent = eval_ce(
            shifted, targets[s], model.canon_mask, prior, ids, cells[s],
            buckets=BUCKETS, members=members, boost=PRIORITY,
        )
        logp, winners = shortlist(logp, winners, TRAIN_CANDIDATES, recent)
        mapping = positions(winners, BUCKETS)
        feats, winners, mass = features(
            raw, shifted, winners, logp, stats, prior, ids, cells[s], hints[s],
            groups, inputs, lo, mapping, target=targets[s], sub=SAMPLES, rng=rng,
        )
        samples.append(predictors(feats))
        masses.append(mass)
        hits.append(winners == targets[s, None])
        del raw, shifted, members
    return solve(torch.cat(samples), torch.cat(masses), torch.cat(hits))
