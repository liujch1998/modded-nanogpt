"""Fit a small shared logit correction on fresh FineWeb training examples.

The large model stays fixed after its tail averages ship. Fit the correction
before stopping the training clock. At validation the network is read-only.
"""

from functools import partial

import torch
import torch.distributed as dist
from torch import nn

from track_1_short.data import distributed_data_generator
from track_1_short.l2p50.features import document_words, features
from track_1_short.l2p50.context import add_context
from track_1_short.l2p50.alignment import add_edits, add_gaps, matching_tasks
from track_1_short.l2p50.fit import FlatOptimizer
from track_1_short.config import HINT_COLUMNS, SCORE_COLUMNS
from track_1_short.perf.kernels.eval_ce import eval_ce
from track_1_short.perf.kernels.infgram_bias import shift_logits

# One disjoint slice per rank from the beginning of each training shard.
SHARDS = (20, 22, 24, 26)
ROWS = 32768
BUCKETS = 4096
TRAIN_CANDIDATES = 2048
SAMPLES = 16
PRIORITY = 3.0
WIDTH = 128
EVAL_CANDIDATES = 1024
BATCH = 8192
EPOCHS = 10
LR = 0.007


def training_examples(pattern, world_size, infgram, *, staging, pool):
    """Use evaluation-mode lookup on the same prefix at fit and prediction time."""
    for shard in SHARDS:
        filename = pattern.replace("*", f"{shard:06d}")
        batches = distributed_data_generator(
            filename,
            ROWS * world_size,
            -1,
            staging,
            align_to_bos=False,
            infgram=infgram,
            training=False,
            infgram_pool=pool,
        )
        yield next(batches)


def prefetch(pattern, world_size, infgram, transfers):
    loader = partial(training_examples, pattern, world_size, infgram)
    if transfers is None:
        return None
    return transfers.prefetch_validation(loader, len(SHARDS))


def correction(delta, logp, hit):
    """Exact change in full-vocabulary cross entropy, including unmodified classes.

    Each corrected class contributes p * (exp(delta) - 1) to the change
    in normalized mass. All other classes keep their original logits.
    The target only selects the term to subtract in the loss.
    """
    mass = (logp.exp() * torch.expm1(delta)).sum(dim=1)
    return torch.log1p(mass) - (delta * hit).sum(dim=1)


def predict(net, inputs):
    return net(inputs).squeeze(-1).float().clamp(-5.0, 10.0)


def mlp(device):
    return nn.Sequential(
        nn.Linear(192, WIDTH, device=device),
        nn.SiLU(),
        nn.Linear(WIDTH, WIDTH, device=device),
        nn.SiLU(),
        nn.Linear(WIDTH, 1, device=device),
    )


def shortlist(logp, winners, count, recent):
    """Retain eight strong candidates per group of residue classes.

    Each candidate is still unique modulo the original bucket count.
    Keep an inverse map for joining the sparse prefix evidence.
    """
    n, buckets = logp.shape
    groups = count // 8
    rank = logp + recent * PRIORITY
    offsets = torch.topk(rank.view(n, -1, groups), 8, dim=1, sorted=False).indices
    values = logp.view(n, -1, groups).gather(1, offsets)
    ids = winners.view(n, -1, groups).gather(1, offsets).reshape(n, count)
    return values.reshape(n, count), ids


def positions(ids, buckets):
    n, count = ids.shape
    slots = torch.arange(count, device=ids.device, dtype=torch.int16)
    inverse = ids.new_zeros((n, buckets), dtype=torch.int16)
    inverse.scatter_(1, ids.long() & (buckets - 1), slots.expand(n, -1))
    return inverse


class Calibrator:
    """One CUDA graph for a synchronized AdamW minibatch, captured on zeros."""

    def __init__(self, device):
        self.device = device
        self.n = n = ROWS * len(SHARDS)
        self.batch = BATCH // dist.get_world_size()
        assert self.batch * dist.get_world_size() == BATCH and n % self.batch == 0
        self.index = torch.arange(self.batch, device=device)
        self.inputs = torch.zeros((n, SAMPLES, 192), device=device, dtype=torch.bfloat16)
        self.logp = torch.full((n, SAMPLES), -10.0, device=device)
        self.hit = torch.zeros_like(self.logp, dtype=torch.bool)
        self.lr = torch.tensor(LR, device=device)
        self.net = mlp(device)
        self.opt = FlatOptimizer(self.net, self.lr)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step()
            torch.cuda.synchronize()
            self.graph.capture_begin()
            self._step()
            self.graph.capture_end()
        torch.cuda.current_stream().wait_stream(stream)

    def _step(self):
        self.opt.step(self.inputs, self.logp, self.hit, self.index)

    @torch.no_grad()
    def reset(self, seed):
        # Restore every state tensor in place. The graph only captures
        # addresses, so each trial can use a new seed without recapture.
        if seed is not None:
            torch.manual_seed(seed + 8191)
        self.net.load_state_dict(mlp(self.device).state_dict())
        for param in self.net.parameters():
            dist.broadcast(param, 0)
        self.opt.reset()
        self.lr.fill_(LR)
        self.offset = 0
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed((torch.initial_seed() if seed is None else seed + 8191) + dist.get_rank())

    @torch.no_grad()
    def append(self, x, logp, hit):
        end = self.offset + len(x)
        assert end <= self.n
        self.inputs[self.offset : end].copy_(x)
        self.logp[self.offset : end].copy_(logp)
        self.hit[self.offset : end].copy_(hit)
        self.offset = end

    def fit(self):
        assert self.offset == self.n
        for epoch in range(EPOCHS):
            if epoch == EPOCHS - 1:
                self.lr.fill_(LR * 0.16)
            perm = torch.randperm(self.n, device=self.device, generator=self.rng)
            for rows in perm.split(self.batch):
                self.index.copy_(rows)
                self.graph.replay()
        self.opt.ship()
        frozen = mlp(self.device)
        frozen.load_state_dict(self.net.state_dict())
        return frozen.eval().requires_grad_(False).bfloat16()


class Scorer:
    """Collect training features, or score with an already fitted MLP."""

    def __init__(self, *, collector=None, frozen=None):
        assert (collector is None) != (frozen is None)
        self.collector = collector
        self.frozen = frozen
        self.tasks = None

    def __call__(self, model, hidden, inputs, targets, hints, cells):
        assert not model.training and not torch.is_grad_enabled()
        training = self.collector is not None
        k = TRAIN_CANDIDATES if training else EVAL_CANDIDATES
        slab = min(8192, (1 << 22) // k) if not training else 8192
        if self.tasks is None:
            self.tasks = matching_tasks(inputs.device)
        prior = model.prior
        rows = (inputs, *prior.context(inputs))
        bias = model.hints.eval_bias()
        x = hidden.view(len(inputs), -1)
        full = hints
        hints = hints[:, :HINT_COLUMNS].contiguous()
        losses = []
        for lo in range(0, len(x), slab):
            s = slice(lo, lo + slab)
            ids = tuple(t[s] for t in rows)
            pre = x[s].bfloat16() @ model.lm_head.weight.bfloat16()
            shifted = pre.clone()
            groups = shift_logits(shifted, hints[s], cells[s], bias, None, prior.unigram[0])
            members = document_words(inputs, lo, len(pre), BUCKETS)
            loss, stats, logp, winners, recent = eval_ce(
                shifted,
                targets[s],
                model.canon_mask,
                prior,
                ids,
                cells[s],
                buckets=BUCKETS,
                members=members,
                boost=PRIORITY,
            )
            logp, winners = shortlist(logp, winners, k, recent)
            mapping = positions(winners, BUCKETS)
            # During fitting, draw only SAMPLES candidates after computing
            # aggregate statistics. At inference score the full shortlist.
            options = dict(target=targets[s], sub=SAMPLES, rng=self.collector.rng) if training else {}
            feats, winners, logp = features(
                pre,
                shifted,
                winners,
                logp,
                stats,
                prior,
                ids,
                cells[s],
                hints[s],
                groups,
                inputs,
                lo,
                mapping,
                **options,
            )
            del pre, shifted
            if training:
                mapping = positions(winners, BUCKETS)
            add_context(feats, winners, full[s], mapping)
            add_edits(feats, winners, inputs, lo, full, mapping)
            add_gaps(feats, winners, inputs, lo, full, mapping, self.tasks)
            hit = winners == targets[s, None]
            if training:
                self.collector.append(feats, logp, hit)
            else:
                loss = loss + correction(predict(self.frozen, feats), logp, hit)
            losses.append(loss)
            del feats
        return torch.cat(losses)


def fit_scorer(calibrator, model, cfg, pattern, world_size, infgram, staging, future):
    if future is None:
        batches = training_examples(pattern, world_size, infgram, staging=staging, pool=None)
    else:
        batches = (b.stage(staging).resolve_infgram() for b in future.result())
    cfg.scorer = Scorer(collector=calibrator)
    with torch.no_grad():
        for b in batches:
            model(b.inputs, b.targets, b.cum_seqlens, b.ngram_ids, cfg, infgram_ids=b.infgram_ids)
    cfg.scorer = Scorer(frozen=calibrator.fit())


def placeholders(ids):
    return torch.nn.functional.pad(ids, (0, SCORE_COLUMNS - HINT_COLUMNS), value=-1)


@torch.no_grad()
def warmup(model, cfg, batch):
    """Compile the training-bucket kernels on placeholder hints. Discard all outputs."""

    class Discard:
        rng = torch.Generator(device=batch.inputs.device).manual_seed(0)

        def append(self, x, logp, hit):
            pass

    cfg.scorer = Scorer(collector=Discard())
    model(
        batch.inputs,
        batch.targets,
        batch.cum_seqlens,
        batch.ngram_ids,
        cfg,
        infgram_ids=placeholders(batch.infgram_ids),
    )
