"""Fit a small shared logit correction on fresh FineWeb training examples.

The large model stays fixed after its tail averages ship. Fit the correction
before stopping the training clock. At validation the network is read-only.
"""

from dataclasses import replace
from functools import partial

import torch
import torch.distributed as dist
from torch import nn

from track_1_short.data import distributed_data_generator
from track_1_short.l2p50.features import document_words, features
from track_1_short.l2p50.context import add_context
from track_1_short.l2p50.alignment import MAX_LAG, PassageCache, add_edits, add_gaps, matching_tasks, propose
from track_1_short.l2p50.fit import FlatOptimizer
from track_1_short.config import CALIBRATION_SHARDS, HINT_COLUMNS, L2P20, SCORE_COLUMNS
from track_1_short.perf.kernels.eval_ce import eval_ce
from track_1_short.perf.kernels.infgram_bias import shift_logits

if L2P20:
    from track_1_short.config import LOOKUP_COLUMNS, REFERENCE_BASE, REFERENCE_COUNT, REFERENCE_HORIZON
    from track_1_short.l2p20 import calibration, competition, history, prefix, topic, trajectory
    from track_1_short.l2p20 import pooling, residuals
    from track_1_short.l2p20.shortlist import select_eight

# One disjoint slice per rank from the beginning of each training shard.
SHARDS = CALIBRATION_SHARDS
ROWS = 32768
BUCKETS = 65536 if L2P20 else 4096
TRAIN_CANDIDATES = 2048
SAMPLES = 16
PRIORITY = 2 if L2P20 else 3.0
PROPOSAL_BONUS = 3.3 if L2P20 else 0.0
WIDTH = 192 if L2P20 else 128
FEATURES = 256 if L2P20 else 192
EVAL_CANDIDATES = 8192 if L2P20 else 1024
BATCH = 4096 if L2P20 else 8192
EPOCHS = 11 if L2P20 else 10
LR = 0.0038 if L2P20 else 0.007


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


def predict(net, inputs, peers=None):
    raw = net(inputs) if peers is None else net(inputs, peers)
    value = raw.squeeze(-1).float()
    return value.clamp(-7.0, 14.0) if L2P20 else value.clamp(-5.0, 10.0)


def mlp(device):
    return nn.Sequential(
        nn.Linear(FEATURES, WIDTH, device=device),
        nn.SiLU(),
        nn.Linear(WIDTH, WIDTH, device=device),
        nn.SiLU(),
        nn.Linear(WIDTH, 1, device=device),
    )


def correction_model(device):
    main = mlp(device)
    return pooling.Correction(main, device) if L2P20 else main


def shortlist(logp, winners, count, recent):
    """Retain eight strong candidates per group of residue classes.

    Each candidate is still unique modulo the original bucket count.
    Keep an inverse map for joining the sparse prefix evidence.
    """
    n, buckets = logp.shape
    groups = count // 8
    if L2P20 and buckets == 65536:
        assert count <= 50304
        return select_eight(logp, winners, count, recent, PRIORITY)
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
        self.inputs = torch.zeros((n, SAMPLES, FEATURES), device=device, dtype=torch.bfloat16)
        self.logp = torch.full((n, SAMPLES), -10.0, device=device)
        self.hit = torch.zeros_like(self.logp, dtype=torch.bool)
        self.lr = torch.tensor(LR, device=device)
        self.net = correction_model(device)
        if L2P20:
            self.peers = self.inputs.new_zeros((n, pooling.COUNT, pooling.CHANNELS))
            self.opt = pooling.Optimizer(self.net, self.lr)
        else:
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
        if L2P20:
            self.opt.step(self.inputs, self.logp, self.hit, self.index, self.peers)
        else:
            self.opt.step(self.inputs, self.logp, self.hit, self.index)

    @torch.no_grad()
    def reset(self, seed):
        # Restore every state tensor in place. The graph only captures
        # addresses, so each trial can use a new seed without recapture.
        if seed is not None:
            torch.manual_seed(seed + 8191)
        self.net.load_state_dict(correction_model(self.device).state_dict())
        for param in self.net.parameters():
            dist.broadcast(param, 0)
        self.opt.reset()
        self.lr.fill_(LR)
        self.offset = 0
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed((torch.initial_seed() if seed is None else seed + 8191) + dist.get_rank())

    @torch.no_grad()
    def append(self, x, logp, hit, peers=None):
        end = self.offset + len(x)
        assert end <= self.n
        self.inputs[self.offset : end].copy_(x)
        self.logp[self.offset : end].copy_(logp)
        self.hit[self.offset : end].copy_(hit)
        if L2P20:
            self.peers[self.offset : end].copy_(peers)
        self.offset = end

    def fit(self):
        assert self.offset == self.n
        average = None
        snapshots = 0
        for epoch in range(EPOCHS):
            if epoch == EPOCHS - 1:
                self.lr.fill_(LR * 0.16)
            perm = torch.randperm(self.n, device=self.device, generator=self.rng)
            for step, rows in enumerate(perm.split(self.batch), start=1):
                self.index.copy_(rows)
                self.graph.replay()
                if L2P20 and epoch >= EPOCHS - 6 and step % 64 == 0:
                    # Average the FP32 weights across the last 6 epochs.
                    # All ranks have just applied the same reduced gradient.
                    snapshots += 1
                    state = self.opt.param.detach()
                    if average is None:
                        average = state.clone()
                    else:
                        average.lerp_(state, 1 / snapshots)
        if average is not None:
            self.opt.param.detach().copy_(average)
        if not L2P20:
            self.opt.ship()
        frozen = correction_model(self.device)
        frozen.load_state_dict(self.net.state_dict())
        return frozen.eval().requires_grad_(False).bfloat16()


class Scorer:
    """Collect training features, or score with an already fitted MLP."""

    def __init__(self, *, collector=None, frozen=None, adjustment=None):
        assert (collector is None) != (frozen is None)
        self.collector = collector
        self.frozen = frozen
        self.adjustment = adjustment
        self.tasks = None

    def __call__(self, model, hidden, inputs, targets, hints, cells):
        assert not model.training and not torch.is_grad_enabled()
        training = self.collector is not None
        k = TRAIN_CANDIDATES if training else EVAL_CANDIDATES
        slab = min(8192, (1 << 22) // k) if not training else 8192
        if L2P20:
            # Bound the workspace for the larger bucket set and the list
            # of potential matches between anchors.
            slab = min(256, (1 << 21) // k)
        if self.tasks is None:
            self.tasks = matching_tasks(inputs.device)
        prior = model.prior
        rows = (inputs, *prior.context(inputs))
        bias = model.hints.eval_bias()
        x = hidden.view(len(inputs), -1)
        # Limit the expanded corpus workspace. Keep enough earlier rows
        # in each block for anchors at the largest allowed distance.
        compact = L2P20 and hints.size(1) == LOOKUP_COLUMNS
        base = 0
        stop = 0 if compact else len(inputs)
        stored = full = hints
        passages = PassageCache() if L2P20 else None
        if L2P20:
            cache = history.prepare(x, inputs, model.lm_head.weight)
            residual = residuals.Cache(model.lm_head.weight.t(), inputs, cache)
        hints = hints[:, :HINT_COLUMNS].contiguous()
        if L2P20 and training and self.adjustment is None:
            self.adjustment = calibration.fit(model, x, rows, inputs, targets, hints, cells, bias)
        losses = []
        for lo in range(0, len(x), slab):
            s = slice(lo, lo + slab)
            ids = tuple(t[s] for t in rows)
            if L2P20:
                pre, past = trajectory.predictions(x, model.lm_head.weight, cache, lo, len(x[s]))
            else:
                pre = x[s].bfloat16() @ model.lm_head.weight.bfloat16()
            shifted = pre.clone()
            groups = shift_logits(shifted, hints[s], cells[s], bias, None, prior.unigram[0])
            members = document_words(inputs, lo, len(pre), BUCKETS)
            tags = plan = None
            if L2P20:
                if lo + len(pre) > stop:
                    # Release the previous expanded block before allocating its successor.
                    passages = PassageCache()
                    del full
                    base = max(lo - MAX_LAG, 0)
                    stop = min(lo + 8192, len(inputs))
                    full = prior.corpus.expand(
                        stored[base:stop], REFERENCE_COUNT, REFERENCE_HORIZON, REFERENCE_BASE,
                    )
                offset = lo - base
                tags, plan = propose(
                    inputs[base:stop], offset, full, self.tasks, len(pre), BUCKETS, prior.unigram[0], passages,
                )
                prefix.promote(tags, full[offset : offset + len(pre)])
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
                proposals=tags,
                vote=PROPOSAL_BONUS / PRIORITY,
                adjustment=self.adjustment,
                unshifted=pre if self.adjustment is not None else None,
            )
            logp, winners = shortlist(logp, winners, k, recent)
            if L2P20:
                residual.update(lo, winners, logp)
                peers = competition.competitors(winners, logp)
            mapping = positions(winners, BUCKETS)
            # During fitting, draw only SAMPLES candidates after computing
            # aggregate statistics. At inference score the full shortlist.
            options = dict(target=targets[s], sub=SAMPLES, rng=self.collector.rng) if training else {}
            if L2P20 and training:
                options["peers"] = peers[2]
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
            if training and L2P20:
                mapping, peers = competition.positions(winners, peers, BUCKETS)
            elif training:
                mapping = positions(winners, BUCKETS)
            if not L2P20:
                add_context(feats, winners, full[s], mapping)
                add_edits(feats, winners, inputs, lo, full, mapping)
            add_gaps(
                feats, winners, inputs[base:stop], lo - base, full, mapping, self.tasks, plan, prior.unigram[0],
            )
            del plan, tags
            if L2P20:
                prefix.add_prefix(feats, winners, mapping, full[offset : offset + len(feats)])
                history.add_history(feats, winners, inputs, lo, mapping, cache)
                topic.add_topic(feats, winners, inputs, lo, prior, cache[0])
                summary = competition.summarize(feats, peers)
                extended = feats.new_empty((*feats.shape[:2], FEATURES))
                extended[:, :, :192].copy_(feats)
                trajectory.add(extended, winners, past, cache[0], lo)
                del past
                extended[:, :, 208:224].copy_(residual.score(lo, winners))
                extended[:, :, 224:].copy_(summary[:, None])
                context = pooling.extract(extended, peers)
                if training:
                    winners = winners[:, :SAMPLES]
                    extended = extended[:, :SAMPLES]
                feats = extended
                del extended
            hit = winners == targets[s, None]
            if training:
                self.collector.append(feats, logp, hit, context if L2P20 else None)
            else:
                loss = loss + correction(predict(self.frozen, feats, context if L2P20 else None), logp, hit)
            losses.append(loss)
            del feats
        return torch.cat(losses)


def _last_hidden(model, hidden, inputs, targets, hints, cells):
    return hidden, cells


def score_batch(model, batch, slots, cfg):
    """Release transformer temporaries before the large vocabulary and retrieval kernels."""
    hidden, cells = model(
        batch.inputs, batch.targets, batch.cum_seqlens, slots,
        replace(cfg, scorer=_last_hidden), infgram_ids=batch.infgram_ids,
    )
    return cfg.scorer(model, hidden, batch.inputs, batch.targets, batch.infgram_ids, cells)


def fit_scorer(calibrator, model, cfg, pattern, world_size, infgram, staging, future):
    if future is None:
        batches = training_examples(pattern, world_size, infgram, staging=staging, pool=None)
    else:
        batches = (b.stage(staging).resolve_infgram() for b in future.result())
    cfg.scorer = Scorer(collector=calibrator)
    with torch.no_grad():
        for b in batches:
            model(b.inputs, b.targets, b.cum_seqlens, b.ngram_ids, cfg, infgram_ids=b.infgram_ids)
    cfg.scorer = Scorer(frozen=calibrator.fit(), adjustment=cfg.scorer.adjustment)


def placeholders(ids):
    return torch.nn.functional.pad(ids, (0, SCORE_COLUMNS - HINT_COLUMNS), value=-1)


@torch.no_grad()
def warmup(model, cfg, batch):
    """Compile the training-bucket kernels on placeholder hints. Discard all outputs."""

    class Discard:
        rng = torch.Generator(device=batch.inputs.device).manual_seed(0)

        def append(self, x, logp, hit, peers=None):
            pass

    # Compile on dummy coefficients. No calibration fit runs in warmup.
    adjustment = torch.zeros(calibration.NUM_TERMS, device=batch.inputs.device) if L2P20 else None
    cfg.scorer = Scorer(collector=Discard(), adjustment=adjustment)
    model(
        batch.inputs,
        batch.targets,
        batch.cum_seqlens,
        batch.ngram_ids,
        cfg,
        infgram_ids=placeholders(batch.infgram_ids),
    )
