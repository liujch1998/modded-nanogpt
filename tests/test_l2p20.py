"""Track L2p20. Select INFGRAM_RECIPE=l2p20 to exercise the index and GPU paths."""
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from track_1_short import config


class RecipeTests(unittest.TestCase):
    def test_sharded_evaluation_restores_graph_addresses(self):
        from track_1_short.l2p20.priors import PriorShards

        prior = torch.nn.Module()
        prior.extra_keys = torch.nn.Buffer(torch.arange(18).reshape(2, 9), persistent=False)
        prior.extra = torch.nn.Buffer(torch.zeros(2, 4, 9, 3, dtype=torch.uint8), persistent=False)
        shards = PriorShards(prior, 5, 8, chunk=2)

        def census():
            return {k: (v.data_ptr(), v.shape) for k, v in prior.named_buffers()}

        start = census()
        for count in (8, 3, 5):
            shards.reserve(prior, count)
            self.assertEqual(prior.extra.shape, (2, 4, count, 3))
            self.assertEqual(prior.extra_keys.shape, (2, count))
            self.assertNotEqual(census(), start)
            shards.release(prior)
            self.assertEqual(census(), start)
            self.assertEqual(len(prior.state_dict()), 0)

    def test_packed_rows_are_opt_in(self):
        for name in ("track2", "l2p50", "l2p20"):
            with patch.dict(os.environ, {"INFGRAM_RECIPE": name}, clear=True):
                preset = runpy.run_path(config.__file__)
            self.assertEqual(preset["L2P20"], name == "l2p20")
            self.assertEqual(preset["Hyperparameters"]().val_tokens, 10 * 1024**2)
            self.assertEqual(preset["HINT_COLUMNS"], 156)
            if name == "l2p20":
                self.assertEqual(preset["SCORE_COLUMNS"], preset["PREFIX_BASE"] + 64 * 9)
            else:
                self.assertEqual(preset["SCORE_COLUMNS"], 2044 if name == "l2p50" else 156)


@unittest.skipUnless(config.L2P20, "requires INFGRAM_RECIPE=l2p20")
class PrefixTests(unittest.TestCase):
    def test_distinct_suffixes_and_occurrence_exclusion(self):
        from track_1_short.infgram import Infgram, NativePool

        # The query itself is the only source of 8. Two other documents
        # predict 9, with additional matches after dropping 2 and 3.
        docs = [
            [1, 2, 3, 4, 5, 8],
            [6, 2, 3, 4, 5, 9],
            [7, 2, 3, 4, 5, 9],
            [18, 4, 3, 4, 5, 10],
            [13, 4, 5, 11],
            [12, 5, 15],
        ]
        data = np.array([w for doc in docs for w in [65535, *doc[::-1]]], dtype="<u2").tobytes()
        ranks = sorted(range(0, len(data), 2), key=lambda i: data[i:])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "tokenized").write_bytes(data)
            (path / "table").write_bytes(b"".join(i.to_bytes(5, "little") for i in ranks))
            index = Infgram(path, threads=2, match_info=True)
            words = [1, 2, 3, 4, 5, 8, 92, 56, 32]
            bounds = [0, len(words)]
            ref = index(words, bounds, training=False)
            with NativePool(index) as pool:
                got = index.submit(pool, words, bounds, training=False).result()
            torch.testing.assert_close(got, ref)
            changed = index(words[:5] + [17] * 4, bounds, training=False)
            torch.testing.assert_close(changed[:5], ref[:5])

        self.assertEqual(ref.shape[1], config.LOOKUP_COLUMNS)
        lengths = ref[4, config.HINT_COLUMNS : config.REFERENCE_BASE]
        self.assertEqual(lengths.tolist(), [4, 3, 2, 1])
        refs = ref[4, config.REFERENCE_BASE : config.STORED_PREFIX_BASE].view(-1, config.REFERENCE_COUNT)
        self.assertEqual(sorted((refs[0, :4] & 65535).tolist()), [9, 9, 10, 11])
        self.assertTrue((refs[:, 4:] == -1).all())
        self.assertTrue((((refs[0, :4] >> 28) & 1) == 1).all())
        # Reconstruct the 64-bit positions in the reversed token array.
        pos = (refs[1, :4].long() & 0xFFFFFFFF) | (refs[2, :4].long() << 32)
        corpus = np.frombuffer(data, dtype="<u2")
        self.assertEqual(corpus[pos.numpy() - 1].tolist(), (refs[0, :4] & 65535).tolist())
        ids = ref[4, config.STORED_PREFIX_BASE : config.STORED_PREFIX_BASE + config.PREFIX_WORDS]
        actual = ref[4, config.STORED_PREFIX_BASE + config.PREFIX_WORDS :].view(torch.uint8).view(-1, 32)
        self.assertEqual(sorted(ids[ids >= 0].tolist()), [9, 10, 11])
        # log(1 + count) in tenths. A hit from a longer suffix cannot
        # vote twice here. Its word before the shorter match agrees.
        for word, counts in [(9, [2, 0, 0, 0]), (10, [0, 1, 0, 0]), (11, [0, 0, 1, 0])]:
            [row] = torch.where(ids == word)
            values = actual[row.item(), :16:4].tolist()
            self.assertEqual(values, np.rint(10 * np.log1p(counts)).tolist())


@unittest.skipUnless(config.L2P20 and torch.cuda.is_available(), "requires L2p20 and CUDA")
class ScoringTests(unittest.TestCase):
    def test_expanded_passages_cross_stripe_boundaries(self):
        from track_1_short.l2p20.corpus import SharedCorpus

        # A local buffer substitutes for each peer's storage. Include
        # offsets whose low word is negative or zero as a signed int32.
        db = SharedCorpus.__new__(SharedCorpus)
        db.stripe = 1 << 31
        db.pad = config.REFERENCE_HORIZON + 2
        db.count = 3 * db.stripe + 23
        buffers = [torch.arange(db.pad + 64, dtype=torch.int16, device="cuda") + i * 2048 for i in range(4)]
        db.ptr = torch.tensor([part.data_ptr() for part in buffers], device="cuda")
        h, m, base = config.REFERENCE_HORIZON, config.REFERENCE_COUNT, config.REFERENCE_BASE
        raw = torch.full((8, config.LOOKUP_COLUMNS), -1, device="cuda", dtype=torch.int32)
        row = torch.arange(len(raw), device="cuda")
        delta = row + 1
        owner = row % 4
        offset = (owner * db.stripe + delta).long()
        raw[:, base] = 9
        raw[:, base + m] = offset.int()
        raw[:, base + 2 * m] = (offset >> 32).int()
        raw[:, -1] = 35
        dense = db.expand(raw, m, h, base)
        self.assertEqual(dense.shape, (8, config.SCORE_COLUMNS))
        torch.testing.assert_close(dense[:, : base + m], raw[:, : base + m])
        torch.testing.assert_close(dense[:, config.PREFIX_BASE :], raw[:, config.STORED_PREFIX_BASE :])
        packed = dense[:, base + m : config.PREFIX_BASE].view(len(raw), -1, m)
        start = db.pad + delta - 2
        low = owner[:, None] * 2048 + start[:, None] - 2 * torch.arange(h // 2, device="cuda")
        torch.testing.assert_close(packed[:, :, 0], (low | ((low - 1) << 16)).int())
        self.assertTrue((packed[:, :, 1:] == -1).all())

    def test_join_uses_exact_ids_and_packed_byte_order(self):
        from track_1_short.l2p20.prefix import add_prefix, promote
        from track_1_short.l2p50.scorer import positions

        n, k, buckets = 2, 16, 8192
        words = torch.arange(k, dtype=torch.int32, device="cuda").repeat(n, 1)
        full = torch.full((n, config.SCORE_COLUMNS), -1, dtype=torch.int32, device="cuda")
        full[:, config.PREFIX_BASE] = torch.tensor([3, buckets + 3], device="cuda")
        payload = torch.arange(32, dtype=torch.uint8, device="cuda") * 7
        payload[16] = 0
        start = config.PREFIX_BASE + config.PREFIX_WORDS
        full[:, start : start + 8] = payload.view(torch.int32)
        tags = torch.zeros(n, buckets, dtype=torch.int32, device="cuda")
        promote(tags, full)
        self.assertEqual(tags[:, 3].tolist(), [1, 2])
        self.assertEqual(tags.count_nonzero().item(), 2)
        out = torch.zeros(n, k, 192, device="cuda", dtype=torch.bfloat16)
        add_prefix(out, words, positions(words, buckets), full)
        expected = torch.zeros_like(out)
        expected[0, 3, 64:96] = .025 * payload.float()
        torch.testing.assert_close(out, expected)

    def test_long_reference_proposals_obey_prefix_and_document_bounds(self):
        from track_1_short.l2p50.alignment import MAX_LAG, matching_tasks, propose

        # Use the final bit of the last word of the filter. Initially
        # only the anchor itself differs from a shifted self-match.
        h = config.REFERENCE_HORIZON
        position = min(h - 3, MAX_LAG)
        shift = h - position - 1
        words = torch.arange(position + 13, device="cuda", dtype=torch.int32) + 100
        full = torch.full((len(words), config.SCORE_COLUMNS), -1, device="cuda", dtype=torch.int32)
        refs = full[:, config.REFERENCE_BASE : config.PREFIX_BASE].view(len(words), -1, config.REFERENCE_COUNT)
        seq = torch.arange(h + 1, device="cuda", dtype=torch.int32) + (100 - shift)
        seq[:shift] = 45
        seq[-1] = 11
        refs[0, 0, 0] = seq[0]
        refs[0, 1:, 0] = seq[1::2] | (seq[2::2] << 16)
        entries = matching_tasks("cuda")

        def proposed():
            tags, _ = propose(words, position, full, entries, 1, 8192)
            return tags[0, 11].item()

        self.assertEqual(proposed(), 0)
        words[0] = 97
        self.assertEqual(proposed(), 1)
        words[position + 1:] = 11
        self.assertEqual(proposed(), 1)
        words[0] = 100
        self.assertEqual(proposed(), 0)
        words[1] = 46
        self.assertEqual(proposed(), 1)
        words[7] = 50256
        self.assertEqual(proposed(), 0)

    def test_reused_passage_state_matches_independent_slabs(self):
        from track_1_short.l2p50 import alignment, scorer

        rng = torch.Generator(device="cuda").manual_seed(593)
        n, slab = 160, 32
        words = torch.randint(0, 64, (n,), device="cuda", dtype=torch.int32, generator=rng)
        words[94] = 50256
        data = torch.full((n, config.SCORE_COLUMNS), -1, device="cuda", dtype=torch.int32)
        data[:, config.HINT_COLUMNS : config.REFERENCE_BASE] = 4
        refs = data[:, config.REFERENCE_BASE : config.PREFIX_BASE].view(n, -1, config.REFERENCE_COUNT)
        refs[:, 0] = torch.randint(0, 64, refs[:, 0].shape, device="cuda", generator=rng)
        parts = (2, n, 8, config.REFERENCE_COUNT)
        low, high = torch.randint(0, 64, parts, device="cuda", dtype=torch.int32, generator=rng)
        refs[:, 1:9] = low | (high << 16)
        tasks = alignment.matching_tasks("cuda")
        prior = torch.linspace(-8., 1., 50304, device="cuda")
        ids = torch.arange(64, device="cuda", dtype=torch.int32).repeat(slab, 1)
        mapping = scorer.positions(ids, 2048)
        cache = alignment.PassageCache()
        for start in range(0, n, slab):
            tags, plan = alignment.propose(words, start, data, tasks, slab, 2048, prior, cache)
            fresh, _ = alignment.propose(words, start, data, tasks, slab, 2048, prior)
            torch.testing.assert_close(tags, fresh)
            scored = torch.zeros(slab, 64, 192, device="cuda", dtype=torch.bfloat16)
            other = torch.zeros_like(scored)
            alignment.add_gaps(scored, ids, words, start, data, mapping, tasks, plan, prior)
            # Without a proposal plan, recompute eligibility directly in the scoring pass.
            alignment.add_gaps(other, ids, words, start, data, mapping, tasks, prior=prior)
            self.assertGreater(torch.count_nonzero(scored).item(), 0)
            torch.testing.assert_close(scored, other, rtol=.015, atol=.008)

    def test_continuations_must_disagree_before_the_proposal(self):
        from track_1_short.l2p50 import alignment

        words = torch.arange(40, 100, device="cuda", dtype=torch.int32)
        full = torch.full((len(words), config.SCORE_COLUMNS), -1, device="cuda", dtype=torch.int32)
        full[:, config.HINT_COLUMNS : config.REFERENCE_BASE] = 1
        refs = full[:, config.REFERENCE_BASE : config.PREFIX_BASE].view(len(words), -1, config.REFERENCE_COUNT)
        tasks = alignment.matching_tasks("cuda")

        def offered(row):
            tags, _ = alignment.propose(words, 0, full, tasks, len(words), 8192)
            return bool(tags[row, 111])

        refs[4, 0, 0] = 45
        refs[4, 1, 0] = 46 | (47 << 16)
        refs[4, 2, 0] = 48 | (111 << 16)
        self.assertFalse(offered(8))
        refs[4, 1, 0] = 46 | (98 << 16)
        self.assertTrue(offered(8))
        for shift in range(-4, 5):
            # Make the indexed words agree with the entire visible
            # prefix at the offset that would predict this target.
            with self.subTest(shift=shift):
                origin = 4 - shift
                words.copy_(torch.arange(40, 100, device="cuda", dtype=torch.int32))
                words[origin] = 44
                seq = words[origin + 1 : 14].tolist() + [111]
                if len(seq) % 2 == 0:
                    seq.append(0)
                refs.fill_(-1)
                refs[4, 0, 0] = seq[0]
                for i in range(1, len(seq), 2):
                    refs[4, (i + 1) // 2, 0] = seq[i] | (seq[i + 1] << 16)
                self.assertFalse(offered(13))
                words[14:] = 61
                self.assertFalse(offered(13))

    def test_distinct_anchor_and_shifted_self_exclusion(self):
        from track_1_short.l2p50 import alignment

        words = torch.arange(40, 100, device="cuda", dtype=torch.int32)
        raw = torch.full((len(words), config.SCORE_COLUMNS), -1, device="cuda", dtype=torch.int32)
        raw[:, config.HINT_COLUMNS : config.REFERENCE_BASE] = 1
        refs = raw[:, config.REFERENCE_BASE : config.PREFIX_BASE].view(len(words), -1, config.REFERENCE_COUNT)
        tasks = alignment.matching_tasks("cuda")

        def offered(row):
            tags, _ = alignment.propose(words, 0, raw, tasks, len(words), 8192)
            return int(tags[row, 111])

        # All observed words agree. A differing word before the matched
        # suffix makes the proposal valid at the same offset.
        refs[4, 0, 0] = 45 | (1 << 26)
        refs[4, 1, 0] = 46 | (111 << 16)
        self.assertEqual(offered(6), 0)
        refs[4, 0, 0] |= 1 << 28
        self.assertEqual(offered(6), 1)
        # With one inserted word the indexed anchor could be earlier.
        # With one deleted word it could be later. Check both cases.
        refs[4, 0, 0] = 44 | (1 << 28)
        refs[4, 1, 0] = 45 | (111 << 16)
        self.assertEqual(offered(5), 0)
        refs[4, 0, 0] = 47 | (1 << 28)
        self.assertEqual(offered(5), 1)
        refs[4, 0, 0] = 45 | (1 << 28)
        refs[4, 1, 0] = 111 | (48 << 16)
        words[6] = 45
        words[5] = 44
        self.assertEqual(offered(6), 0)
        words[5] = 43
        self.assertEqual(offered(6), 1)
        words[5] = 50256
        self.assertEqual(offered(6), 0)

    def test_first_mismatch_is_earlier_than_both_ends(self):
        from track_1_short.l2p50 import alignment

        limit = alignment.LEAD.value
        lag = limit + 5
        self.assertLess(lag, min(config.REFERENCE_HORIZON, alignment.MAX_LAG))
        candidate = 7011
        words = torch.arange(20, 20 + lag + 4, device="cuda", dtype=torch.int32)
        raw = torch.full((len(words), config.SCORE_COLUMNS), -1, device="cuda", dtype=torch.int32)
        raw[:, config.HINT_COLUMNS : config.REFERENCE_BASE] = 1
        ref = raw[0, config.REFERENCE_BASE : config.PREFIX_BASE : config.REFERENCE_COUNT]
        ref[0] = words[1]
        indexed = words[2 : lag + 3].clone()
        indexed[lag - 1] = candidate
        ref[1 : 1 + len(indexed) // 2] = indexed[0::2] | (indexed[1::2] << 16)
        tasks = alignment.matching_tasks("cuda")

        def offered():
            tags, _ = alignment.propose(words, 0, raw, tasks, len(words), 8192)
            return int(tags[lag, candidate])

        # Seeing only agreement inside the scanned region does not certify
        # a match. The unknown next word cannot supply the discrepancy.
        self.assertEqual(offered(), 0)
        words[lag + 1] = candidate
        self.assertEqual(offered(), 0)
        words[limit] += 500
        self.assertEqual(offered(), 1)

    def test_association_chunks_cover_only_in_document_pairs(self):
        from track_1_short.l2p20.associations import count_pairs

        # The anchors at the edge of a chunk still see earlier indices.
        arr = np.array([65535, 2, 1, 4, 2, 3, 65535, 1, 1, 1, 5, 6, 65535, 2, 4], np.uint16)
        lags = (1, 2, 4)
        counts = count_pairs(arr, 0, 1, 8, "cuda", chunk=3, lags=lags)
        ref = torch.zeros(8, 8, dtype=torch.int32)
        for j, src in enumerate(arr):
            for d in lags:
                if j >= d and 65535 not in arr[j - d : j + 1] and src != arr[j - d]:
                    ref[int(src), int(arr[j - d])] += 1
        torch.testing.assert_close(counts.cpu(), ref)

    def test_local_scores_are_causal(self):
        from types import SimpleNamespace
        from track_1_short.l2p20 import history, topic
        from track_1_short.l2p50.scorer import positions

        n, k, d = 512, 16, 64
        torch.manual_seed(7)
        with torch.device("cuda"):
            prior = SimpleNamespace(
                associations=torch.randint(-90, 90, (k, k), dtype=torch.int8),
                pairs=torch.randint(-90, 90, (1, k, k), dtype=torch.int8),
                unigram=torch.full((1, 50304), -12.),
            )
            head = .02 * torch.randn(d, 50304)
            hidden = torch.randn(n, d)
            words = torch.randint(0, k, (n,), dtype=torch.int32)
            candidates = torch.arange(k, dtype=torch.int32).repeat(n, 1)
            words[128] = 50256

        def features():
            result = torch.zeros(n, k, 192, device="cuda", dtype=torch.bfloat16)
            cache = history.prepare(hidden, words, head)
            for i in range(0, n, 128):
                sl = slice(i, i + 128)
                winners = candidates[sl]
                history.add_history(result[sl], winners, words, i, positions(winners, 128), cache)
                topic.add_topic(result[sl], winners, words, i, prior, cache[0])
            return result[..., 96:144]

        y = features()
        self.assertTrue(y.isfinite().all())
        self.assertGreater(y[160, :, :16].abs().sum(), 0.)
        self.assertEqual(y[128].count_nonzero().item(), 0)
        words[277:] = (words[277:] + 3) % k
        hidden[277:] *= -.7
        altered = features()
        torch.testing.assert_close(y[:277], altered[:277], atol=.02, rtol=.01)
        self.assertGreater((y[277:] - altered[277:]).abs().max(), 1.)
        words[:128] = 5
        hidden[:128] *= -1
        torch.testing.assert_close(altered[128:], features()[128:], atol=.02, rtol=.01)

    def test_dense_score_fit(self):
        from track_1_short.l2p20.calibration import NUM_TERMS, solve

        torch.manual_seed(117)
        n, k = 8192, 8
        data = torch.randn(n, k, NUM_TERMS, device="cuda")
        mass = torch.randn(n, k, device="cuda").log_softmax(1)
        desired = (mass + .4 * data[..., 2] - .35 * data[..., 9]).softmax(1)
        selected = torch.multinomial(desired, 1)
        hit = torch.zeros_like(mass, dtype=torch.bool).scatter_(1, selected, True)
        split = n // 2
        hit[:128] = False  # The target can lie outside the shortlist.
        w = solve(data[:split], mass[:split], hit[:split])
        self.assertTrue(w.isfinite().all())
        self.assertGreater(w[2], .1)
        self.assertLess(w[9], -.1)
        baseline = mass[split:]
        fitted = (baseline + data[split:] @ w).log_softmax(1)
        self.assertGreater((fitted - baseline)[hit[split:]].mean(), .025)

    def test_zero_adjustment_matches_full_vocabulary_loss(self):
        from track_1_short.l2p20.calibration import NUM_TERMS
        from track_1_short.perf.kernels.eval_ce import eval_ce
        from track_1_short.perf.kernels.infgram_prior import IndexPrior

        torch.manual_seed(31)
        n, v = 24, 8192
        with torch.device("cuda"):
            prior = IndexPrior(v, device="cuda", contexts=8, extra_rows=8)
            prior.pairs.random_(-32, 32)
            prior.unigram.normal_(-5, 1.3)
            words = torch.randint(0, v, (n,), dtype=torch.int32)
            labels = torch.randint(0, v, (n,), dtype=torch.int32)
            raw = torch.randn(n, v).bfloat16()
            mask = torch.zeros((v, v // 8), dtype=torch.uint8)
            cells = torch.randint(0, 125, (n,), dtype=torch.int32)
            coeff = torch.randn(NUM_TERMS) * .003
        args = (3.2 * raw, labels, mask, prior, (words, *prior.context(words)), cells)
        base = eval_ce(*args)
        zero = eval_ce(*args, adjustment=torch.zeros_like(coeff), unshifted=raw)
        torch.testing.assert_close(base, zero)
        learned = eval_ce(*args, adjustment=coeff, unshifted=raw)
        grouped, *_ = eval_ce(*args, buckets=4096, adjustment=coeff, unshifted=raw)
        self.assertTrue(learned.isfinite().all())
        self.assertGreater((base - learned).abs().max(), .01)
        torch.testing.assert_close(grouped, learned, rtol=1.e-5, atol=1.e-5)

    def test_padded_vocabulary_preserves_every_token(self):
        from types import SimpleNamespace
        from track_1_short.l2p50.scorer import shortlist
        from track_1_short.perf.kernels.eval_ce import eval_ce

        n, v, p = 8, 50304, 65536
        with torch.device("cuda"):
            # Only row zero is needed for the eight synthetic queries.
            prior = SimpleNamespace(
                unigram=torch.zeros((1, v)),
                pairs=torch.zeros((4, 1, v), dtype=torch.int8),
                triples=torch.zeros((1, v), dtype=torch.int8),
                extra=torch.full((2, 4, 1, 1024), 0x77, dtype=torch.uint8),
            )
            target = torch.arange(v - n, v, dtype=torch.int32)
            x = torch.randn(n, v).bfloat16()
            rows = (torch.zeros(n, dtype=torch.int32),) * 13
            mask = torch.zeros((1, v // 8), dtype=torch.uint8).expand(v, -1)
            mask = mask.contiguous()
            members = torch.zeros((n, p), dtype=torch.int32)
            expected = eval_ce(x, target, mask, prior, rows)
            loss, _, lp, ids, boost = eval_ce(x, target, mask, prior, rows, buckets=p, members=members)
            torch.testing.assert_close(loss, expected, rtol=1.e-5, atol=1.e-5)
            torch.testing.assert_close(ids[:, :v], torch.arange(v, dtype=torch.int32).expand(n, -1))
            for k in (2048, 8192):
                kept, chosen = shortlist(lp, ids, k, boost)
                torch.testing.assert_close(kept, lp.gather(1, chosen.long()))
                self.assertTrue((chosen.sort().values.diff() > 0).all())

    def test_shortlist_rank(self):
        from track_1_short.l2p20.shortlist import select_eight
        from track_1_short.l2p50 import scorer

        torch.manual_seed(229)
        n, buckets = 5, scorer.BUCKETS
        ids = torch.arange(buckets, device="cuda", dtype=torch.int32).repeat(n, 1)
        logp = torch.randn(n, buckets, device="cuda") - 4.
        recent = torch.rand(n, buckets, device="cuda") < .12
        logp[0] = -1.
        for count in (scorer.TRAIN_CANDIDATES, scorer.EVAL_CANDIDATES):
            groups = count // 8
            boost = scorer.PRIORITY
            values, picked = select_eight(logp, ids, count, recent, boost)
            index = picked.long()
            torch.testing.assert_close(values, logp.gather(1, index), atol=0, rtol=0)
            self.assertTrue((index.view(n, 8, groups) % groups == ids[:, None, :groups]).all())
            self.assertTrue((index.sort(1).values.diff(dim=1) > 0).all())
            ranks = logp + boost * recent
            best = torch.topk(ranks.view(n, -1, groups), 8, dim=1).values
            actual = ranks.gather(1, index).view(n, 8, groups).sort(1, descending=True).values
            torch.testing.assert_close(actual, best, atol=0, rtol=0)

    def test_wide_residuals(self):
        from track_1_short.perf.kernels.residual_blend import blend

        width = config.MODEL_DIM
        opts = dict(device="cuda", dtype=torch.bfloat16)
        x, y = torch.randn(2, 1, 21, width, **opts).unbind()
        w = torch.randn(1, 21, 1, **opts)
        delta = torch.randn(1, 21, 1, width // 64, **opts)
        got = blend((x, None), (y, w), delta=delta)
        ref = x + ((w + delta[..., 0, :]).unsqueeze(-1) * y.unflatten(-1, (-1, 64))).flatten(-2)
        torch.testing.assert_close(got, ref, rtol=0., atol=0.)

    @torch.no_grad()
    def test_history_views_are_causal_across_slabs_and_documents(self):
        from track_1_short.l2p20 import history, residuals, trajectory

        n, width, vocab = 768, 64, 50257
        cut, boundary = 349, 433
        with torch.device("cuda"):
            hidden = torch.randn(n, width)
            head = (torch.randn(width, vocab) * .04).bfloat16()
            words = torch.randint(0, 512, (n,), dtype=torch.int32)
            words[boundary] = 50256
            ids = torch.arange(64, dtype=torch.int32).repeat(n, 1)
            scores = torch.randn(n, 64).log_softmax(dim=1)

        def run(slab):
            cache = history.prepare(hidden, words, head)
            memory = residuals.Cache(head.t(), words, cache)
            out = hidden.new_zeros((n, 64, 256), dtype=torch.bfloat16)
            for lo in range(0, n, slab):
                rows = slice(lo, lo + slab)
                memory.update(lo, ids[rows], scores[rows])
                logits, past = trajectory.predictions(hidden, head, cache, lo, slab)
                self.assertEqual(logits.shape, (slab, vocab))
                trajectory.add(out[rows], ids[rows], past, cache[0], lo)
                out[rows, :, 208:224] = memory.score(lo, ids[rows])
            return out[:, :, 192:224]

        base = run(256)
        self.assertTrue(base.isfinite().all())
        torch.testing.assert_close(base, run(128), rtol=.01, atol=.02)
        # Fitting passes columns from the front of a wider table.
        # Leave unrelated IDs between successive logical rows.
        table = torch.cat((ids, ids + 128), dim=1)
        ids = table[:, :64]
        self.assertFalse(ids.is_contiguous())
        torch.testing.assert_close(base, run(256), rtol=.01, atol=.02)
        for data in (hidden, words, scores):
            data[cut:boundary] = data[cut:boundary].flip(0)
        changed = run(256)
        self.assertGreater((changed[cut:boundary] - base[cut:boundary]).abs().max(), .25)
        torch.testing.assert_close(base[:cut], changed[:cut], rtol=.01, atol=.02)
        torch.testing.assert_close(base[boundary:], changed[boundary:], rtol=.01, atol=.02)

    def test_competitors_ignore_which_training_words_were_sampled(self):
        from track_1_short.l2p20 import competition

        n, k = 6, 128
        ids = torch.arange(k, device="cuda", dtype=torch.int32)[None].repeat(n, 1)
        logp = torch.randn(n, k, device="cuda").log_softmax(1)
        features = torch.randn(n, k, 192, dtype=torch.bfloat16, device="cuda")
        peers = competition.competitors(ids, logp)
        ranked, scores, _ = peers
        expected = competition.summarize(features, peers)
        row = torch.arange(n, device="cuda")[:, None]
        selected = features[row, ranked.long()][:, :, competition.CHANNELS].float()
        best = selected.amax(1)
        mean = (selected * (scores * .7).softmax(1)[:, :, None]).sum(1)
        torch.testing.assert_close(expected, torch.cat([best, mean], 1).bfloat16(), atol=.008, rtol=.01)

        for sample in (ranked[:, :16], ids[:, :16], (-logp).topk(16).indices.int()):
            words = torch.cat((sample, ranked), 1)
            index, corrected = competition.positions(words, peers, 256)
            x = features.new_zeros((n, words.size(1), features.size(2)))
            slot = index[row, words.long()].long()
            x[row, slot, 64:] = features[row, words.long(), 64:]
            torch.testing.assert_close(competition.summarize(x, corrected), expected)
            torch.testing.assert_close(words.gather(1, corrected[2]), ranked)

    def test_frozen_correction_matches_training_forward(self):
        from track_1_short.l2p20 import pooling
        from track_1_short.l2p50 import scorer

        net = scorer.correction_model("cuda").eval().bfloat16()
        x = torch.randn((32, 256, scorer.FEATURES), device="cuda", dtype=torch.bfloat16)
        peers = torch.randn((32, pooling.COUNT, pooling.CHANNELS), device="cuda", dtype=torch.bfloat16)
        expected = net(x, peers)
        expected.float().sum().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
        with torch.no_grad():
            torch.testing.assert_close(net(x, peers), expected, atol=0, rtol=0)

    @torch.no_grad()
    def test_scoring_inputs_do_not_depend_on_the_target(self):
        from types import SimpleNamespace
        from track_1_short.l2p50 import scorer
        from track_1_short.perf.kernels.infgram_bias import BIAS_SIZE
        from track_1_short.perf.kernels.infgram_prior import IndexPrior

        # Exercise the entire scoring path on a small vocabulary. Capture
        # both candidate selection and the frozen MLP's inputs. The target
        # may change the loss, never the distribution used to compute it.
        torch.manual_seed(19)
        n, v, d, k = 128, 4096, 64, 256
        with torch.device("cuda"):
            prior = IndexPrior(v, device="cuda", contexts=8, extra_rows=8)
            prior.pairs.random_(-32, 32)
            prior.unigram.normal_(-5, .5)
            prior.associations.random_(-80, 80)
            bias = torch.randn(BIAS_SIZE) * .1
            model = SimpleNamespace(
                prior=prior, training=False,
                canon_mask=torch.zeros((v, v // 8), dtype=torch.uint8),
                hints=SimpleNamespace(eval_bias=lambda: bias),
                lm_head=SimpleNamespace(weight=torch.randn(d, v) * .08),
            )
            hidden = torch.randn(n, d)
            words = torch.randint(0, v, (n,), dtype=torch.int32)
            targets = torch.randint(0, v, (n,), dtype=torch.int32)
            cells = torch.randint(0, 100, (n,), dtype=torch.int32)
            hints = torch.full((n, config.SCORE_COLUMNS), -1, dtype=torch.int32)
            hints[:, :20] = torch.randint(0, v, (n, 20), dtype=torch.int32)
            hints[:, 20] = 66
            hints[:, 25:28] = 0
            hints[:, config.REFERENCE_BASE] = 4
            hints[:, config.REFERENCE_BASE + config.REFERENCE_COUNT] = 7 | (18 << 16)
            hints[:, config.PREFIX_BASE] = 11
            start = config.PREFIX_BASE + config.PREFIX_WORDS
            hints[:, start : start + 8] = 0x07070707

        vectors, choices, context = [], [], []
        select = scorer.shortlist
        net = scorer.correction_model("cuda").eval().bfloat16()
        score = scorer.Scorer(frozen=net, adjustment=torch.randn(27, device="cuda") * .005)

        def record(*args):
            logp, ids = select(*args)
            choices.append((ids, logp))
            return logp, ids

        def observe(module, args):
            vectors.append(args[0].clone())
            context.append(args[1].clone())

        with patch.multiple(scorer, EVAL_CANDIDATES=k, BUCKETS=2048, shortlist=record):
            with net.register_forward_pre_hook(observe):
                a = score(model, hidden, words, targets, hints, cells)
                b = score(model, hidden, words, (targets + 17) % v, hints, cells)
                # Give the sampler two different guaranteed hits. Only
                # the sampled group representatives should depend on them.
                with patch.object(scorer, "TRAIN_CANDIDATES", k):
                    observations = []

                    def collect(x, logp, hit, rivals):
                        self.assertEqual(x.size(1), scorer.SAMPLES)
                        self.assertEqual(logp.shape, hit.shape)
                        self.assertTrue(hit.any(1).all())
                        observations.append((x, rivals))

                    sink = SimpleNamespace(append=collect, rng=torch.Generator(device="cuda").manual_seed(7))
                    fitting = scorer.Scorer(collector=sink, adjustment=score.adjustment)
                    for column in (0, 1):
                        y = choices[0][0][:, column].contiguous()
                        fitting(model, hidden, words, y, hints, cells)
                        torch.testing.assert_close(observations[-1][1], context[0], rtol=.01, atol=.02)
                    self.assertFalse(torch.equal(observations[0][0], observations[1][0]))
                    del choices[2:]
                words[77:] = (words[77:] + 1) % v
                hidden[77:].neg_()
                hints[77:, :20] = 17
                c = score(model, hidden, words, targets, hints, cells)

        self.assertGreater((a - b).abs().max(), .1)
        self.assertEqual(len(vectors), 3)
        self.assertTrue(vectors[0].isfinite().all())
        for j, end in [(1, n), (2, 77)]:
            for x, y in zip(choices[0], choices[j]):
                torch.testing.assert_close(x[:end], y[:end])
            torch.testing.assert_close(vectors[0][:end], vectors[j][:end], rtol=.01, atol=.02)
            torch.testing.assert_close(context[0][:end], context[j][:end], rtol=.01, atol=.02)
        torch.testing.assert_close(a[:77], c[:77], rtol=.001, atol=.001)
