"""Track L2p50 tests. Set INFGRAM_RECIPE=l2p50 for the native and CUDA paths."""

import os
import runpy
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from track_1_short import config


class RecipeTests(unittest.TestCase):
    def test_isolated_preset(self):
        for recipe, width, scheduled in [
            ("mean", 768, 1122),
            ("hints", 512, 580),
            ("hints100b", 256, 46),
            ("track2", 256, 52),
            ("l2p50", 512, None),
        ]:
            with patch.dict(os.environ, {"INFGRAM_RECIPE": recipe}, clear=True):
                preset = runpy.run_path(config.__file__)
            self.assertEqual(preset["L2P50"], recipe == "l2p50")
            self.assertEqual(preset["MODEL_DIM"], width)
            args = preset["Hyperparameters"]()
            self.assertEqual(args.val_tokens, 10485760)
            if scheduled is not None:
                self.assertEqual(args.num_scheduled_iterations, scheduled)

    def test_segment_targets(self):
        from track_1_short.sampled_softmax import CandidateBuilder

        builder = CandidateBuilder(100, 24, 21)
        targets = np.array([4, 8, 7, 8, 2, 2, 19, 3, 3, 18, 77, 5, 8, 1, 4, 94, 5, 16, 30, 4, 0], dtype=np.int64)
        ids, positions, prefix = builder.segmented(24, targets, 3)
        self.assertIsNone(prefix)
        self.assertEqual(len(ids), 24)
        for group, y, selected in zip(ids.reshape(3, -1), targets.reshape(3, -1), positions.reshape(3, -1)):
            self.assertTrue(np.all(np.diff(group) > 0))
            np.testing.assert_array_equal(group[selected], y)

    def test_full_normalizer_and_gradients(self):
        from track_1_short.l2p50.scorer import correction

        # The target can be either inside or outside the revised logits.
        torch.manual_seed(34)
        base = torch.randn(4, 17, dtype=torch.float64)
        ids = torch.tensor([[2, 4, 5], [1, 3, 5], [2, 7, 9], [0, 4, 16]])
        y = torch.tensor([2, 5, 3, 8])
        delta = torch.randn(4, 3, requires_grad=True, dtype=base.dtype)
        logp = base.log_softmax(1).gather(1, ids)
        revised = base.scatter_add(1, ids, delta)
        expected = F.cross_entropy(revised, y, reduction="none")
        actual = F.cross_entropy(base, y, reduction="none") + correction(delta, logp, ids == y[:, None])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), delta)[0], torch.autograd.grad(expected.sum(), delta)[0]
        )


@unittest.skipUnless(config.INFGRAM_RECIPE == "l2p50", "requires INFGRAM_RECIPE=l2p50")
class LookupTests(unittest.TestCase):
    def test_each_order_skips_the_unique_longer_match(self):
        from track_1_short.infgram import Infgram, NativePool

        # Only the query [1,2,3,4,5] continues with 8. The longest repeated
        # suffix [2,3,4,5] has two other continuations, both 9.
        docs = [
            [1, 2, 3, 4, 5, 8],
            [6, 2, 3, 4, 5, 9],
            [7, 2, 3, 4, 5, 9],
            [18, 4, 3, 4, 5, 10],
            [13, 4, 5, 11],
            [12, 5, 15],
        ]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        data = np.array([w for doc in docs for w in [65535, *doc[::-1]]], dtype="<u2").tobytes()
        ranks = sorted(range(0, len(data), 2), key=lambda i: data[i:])
        (path / "tokenized").write_bytes(data)
        (path / "table").write_bytes(b"".join(i.to_bytes(5, "little") for i in ranks))
        index = Infgram(path, threads=3, match_info=True)
        words = [1, 2, 3, 4, 5, 13, 4, 5, 4, 5, 2, 3, 4, 5, 333, 0]
        bounds = [0, 5, 8, 8, 13, len(words)]
        ref = index(words, bounds, training=False)
        tr = index(words, bounds, training=True)
        self.assertEqual(tr.shape, (len(words), config.HINT_COLUMNS))
        self.assertTrue((ref[4, :20] == 9).all())
        self.assertEqual(ref.shape, (len(words), config.SCORE_COLUMNS))
        scores = ref[4, 156:364].view(4, 52).numpy()
        ctx = np.split(ref[4, 364 : config.REFERENCE_BASE].view(-1, 2).numpy(), [128, 216])
        self.assertEqual(scores[:, 0].tolist(), [2, 3, 4, 5])
        for i in range(4):
            expected = [9, 9, 10, 11, 15][: 2 + i]
            hist = {k & 65535: k >> 16 for k in scores[i, 4:] if k >= 0}
            self.assertEqual(hist, {k: expected.count(k) for k in expected})
            if i < 3:
                self.assertEqual(sorted((ctx[i][: i + 2, 0] & 65535).tolist()), expected)
        # Each of the two remaining contexts has one preceding token.
        # Neither token (6 or 7) occurs in the query history [1].
        self.assertTrue(np.all((ctx[0][:2, 0] >> 16) == 1))
        self.assertTrue(np.all(ctx[0][:2, 1] == 0))
        self.assertTrue(np.all(ctx[0][2:] == -1))
        refs = ref[4, config.REFERENCE_BASE :].view(-1, config.REFERENCE_COUNT)
        self.assertEqual(sorted((refs[0, :9] & 65535).tolist()), [9, 9, 9, 9, 9, 9, 10, 10, 11])
        self.assertTrue((refs[:, 9:] == -1).all())
        self.assertTrue(((refs[1, :9] & 65535) == 65535).all())
        # Perturb every later input in the same segment.
        later = index(words[:5] + [501] * 11, [0, len(words)], training=False)
        torch.testing.assert_close(later[:5], ref[:5])
        links = np.empty(3 * index.tokens.size, dtype=np.uint8)
        index.build_links(links, 0, index.tokens.size)
        index.use_links(links)
        with ThreadPoolExecutor(2) as threads, NativePool(index) as native:
            for train, out in [(True, tr), (False, ref)]:
                torch.testing.assert_close(index(words, bounds, training=train), out)
                for pool in (threads, native):
                    result = index.submit(pool, words, bounds, training=train).result()
                    torch.testing.assert_close(result, out)

    def test_histograms_and_overlap_against_scalar_reference(self):
        # Exercise the SIMD path, short final chunks, document boundaries,
        # saturated buckets and orders with more matches than vote slots.
        from collections import Counter
        from math import log
        from track_1_short.infgram import Infgram

        rng = np.random.default_rng(12849)
        alphabet = [2, 9, 20, 32, 257, 1440, 3600, 50255]
        docs = []
        for i in range(275):
            prefix = rng.choice(alphabet, size=int(rng.integers(1, 120))).tolist()
            suffix = [501, 502, 503, 504][-min(4, i // 15 + 1) :]
            docs.append(prefix + suffix + [800 + i % 27])
        queries = [docs[i][:-1] for i in [0, 1, 16, 29, 34, 50, 67, 87, 136, 215]]
        queries += [[999, 999, 257, 503, 504], [2, 9, 50256, 32, 9, 502, 503, 504], [501, 502, 503, 504], [999]]
        corpus = [w for doc in docs for w in [65535, *doc[::-1]]]
        raw = np.array(corpus, dtype="<u2").tobytes()
        ranks = sorted(range(len(corpus)), key=lambda i: raw[2 * i :])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        (path / "tokenized").write_bytes(raw)
        (path / "table").write_bytes(b"".join((2 * i).to_bytes(5, "little") for i in ranks))
        index = Infgram(path, match_info=True, threads=2)
        samples = Counter(corpus[i] for i in ranks[511::512])

        def rarity(word):
            p = max(1e-9, samples[word] * 512 / len(corpus))
            return min(21, max(1, int((0.65 * max(0.1, -log(p) - 3.9)) ** 1.75 + 0.5)))

        def prefix(words):
            part = words[:64]
            return part[: next((j for j, w in enumerate(part) if w >= 50256), len(part))]

        def packed(history, reference, candidate):
            matches = rare = recent = phrase = prev = 0
            for j, word in enumerate(reference):
                age = history.index(word) + 1 if word in history else 0
                if age:
                    r = rarity(word)
                    matches += 1
                    rare += r
                    distance = max(j, age - 1)
                    recent += r * (1 + (distance < 16) + (distance < 48))
                    if prev and age == prev + 1:
                        phrase += r
                prev = age
            return [
                candidate | (len(reference) << 16) | (min(255, phrase) << 23),
                matches | (rare << 7) | (recent << 18),
            ]

        def continuation(i):
            return 50256 if not i or corpus[i - 1] == 65535 else corpus[i - 1]

        bounds = np.cumsum([0, *map(len, queries)])
        result = index(sum(queries, []), bounds, training=False)
        for end, words in zip(bounds[1:], queries):
            row = result[end - 1, config.HINT_COLUMNS :].numpy()
            hist = row[:208].reshape(4, 52)
            context = np.split(row[208:736].reshape(-1, 2), [128, 216])
            query = words[::-1]
            found = []
            skip = set()
            for length in range(len(query), 0, -1):
                found = [i for i in ranks if corpus[i : i + length] == query[:length]]
                if len(found) >= 2:
                    break
                skip.update(found)
            else:
                self.assertTrue((row == -1).all())
                continue
            # Independent reference, checking every successively shorter
            # suffix until its set of matches changes.
            size = length
            for level in range(4):
                if level:
                    while size:
                        size -= 1
                        new = [i for i in ranks if corpus[i : i + size] == query[:size]]
                        if new != found:
                            found = new
                            break
                if size <= 0:
                    self.assertTrue((hist[level] == -1).all())
                    if level < 3:
                        self.assertTrue((context[level] == -1).all())
                    continue
                ids = [i for i in ranks if corpus[i : i + size] == query[:size] and i not in skip]
                n = len(ids)
                take = min(n, 96 if not level else 48)

                def point(j):
                    return j if take == n else n * (j - j % 8 + 4) // take + j % 8 - 4

                counts = Counter(continuation(ids[point(j)]) for j in range(take))
                singles = sum(count == 1 for count in counts.values())
                self.assertEqual(
                    hist[level, :3].tolist(),
                    [n, len(counts) * 65536 + take, singles * 65536 + max(counts.values())],
                )
                left = max(0, 48 - (len(counts) - singles))
                singletons = [w for w in counts if counts[w] == 1][:left]
                entries = [(cnt << 16) | w for w, cnt in counts.items() if cnt > 1 or w in singletons][:48]
                self.assertEqual(hist[level, 4:].tolist(), entries + [-1] * (48 - len(entries)))
                if level == 3:
                    continue
                history = prefix(query[size:])
                self.assertEqual(int(hist[level, 3]), size | len(history) << 20)
                expected = []
                samples_here = min(n, 5 if n > 704 else [128, 56, 32][level])
                for j in range(samples_here):
                    i = ids[(n * j + n // 2) // samples_here]
                    ref = prefix(corpus[i + size : i + size + 64])
                    expected.append(packed(history, ref, continuation(i)))
                self.assertEqual(context[level][:samples_here].tolist(), expected)
                self.assertTrue((context[level][samples_here:] == -1).all())


@unittest.skipUnless(config.L2P50 and torch.cuda.is_available(), "requires L2p50 and CUDA")
class ScoringTests(unittest.TestCase):
    def test_scatter_adds_segment_gradients(self):
        from track_1_short.l2p50.segmented import segmented_densify

        d, v, p = 65, 463, 256
        positions = torch.full((3, v), -1, device="cuda", dtype=torch.int32)
        values = torch.randn(3, d, p, device="cuda").bfloat16()
        expected = torch.zeros(d, v, device="cuda")
        for i in range(3):
            ids = torch.randperm(v, device="cuda")[:p].sort().values
            positions[i, ids] = torch.arange(p, device="cuda", dtype=torch.int32)
            expected[:, ids] += values[i].float()
        result = torch.empty_like(expected, dtype=torch.bfloat16)
        segmented_densify(values, positions, result)
        torch.testing.assert_close(result, expected.bfloat16())

    def test_training_subset_preserves_features_and_mass(self):
        from track_1_short.l2p50.features import features
        from track_1_short.l2p50.scorer import positions, shortlist
        from track_1_short.perf.kernels.infgram_prior import IndexPrior

        torch.manual_seed(17)
        n, v, k, sub = 129, 4096, 128, 16
        prior = IndexPrior(v, device="cuda", contexts=8, extra_rows=8)
        prior.unigram.normal_(-5, 0.5)
        prior.pairs.random_(-32, 32)
        raw = torch.randn(n, v, device="cuda").bfloat16()
        full = raw.float().log_softmax(1)
        logp, winners = shortlist(
            full, torch.arange(v, device="cuda", dtype=torch.int32).expand(n, -1), k, torch.zeros_like(full)
        )
        inverse = positions(winners, v)
        words = winners[:, 0].contiguous()
        target = winners[:, 3].contiguous()
        ids = (words, *prior.context(words))
        cells = torch.randint(0, 125, (n,), device="cuda")
        hints = torch.full((n, 156), -1, dtype=torch.int32, device="cuda")
        hints[:, :20] = winners[:, :20]
        hints[:, 20] = 66
        hints[:, 25:28] = 0
        groups = torch.zeros(n * 24, dtype=torch.int32, device="cuda")
        stats = full.new_zeros(n, 2)
        args = (raw, raw, winners, logp, stats, prior, ids, cells, hints, groups, words, 0, inverse)
        dense, _, _ = features(*args)
        sparse, subset, mass = features(
            *args, target=target, sub=sub, rng=torch.Generator(device="cuda").manual_seed(7)
        )
        self.assertTrue((subset[:, 3] == target).all())
        slots = inverse.gather(1, subset.long()).long()
        self.assertTrue((slots % sub == torch.arange(sub, device="cuda")).all())
        source = dense[:, :, :64].gather(1, slots[:, :, None].expand(n, sub, 64))
        torch.testing.assert_close(sparse[:, :, :64], source, rtol=0.01, atol=0.001)
        torch.testing.assert_close(mass, logp.view(n, -1, sub).logsumexp(1))

    def test_shifted_references_cannot_vote_for_the_same_occurrence(self):
        from track_1_short.l2p50.alignment import add_gaps
        from track_1_short.l2p50.scorer import positions

        # The input ends at 13. Equal words at positions 0, 2 and 4
        # can make three different offsets point to the same next token.
        words = [7, 41, 7, 9, 7, 11, 13]
        ids = torch.arange(128, device="cuda", dtype=torch.int32)[None, :]
        inverse = positions(ids, 512)

        def run(v, seq, observed):
            h = torch.full((7, config.SCORE_COLUMNS), -1, dtype=torch.int32)
            h[2, config.HINT_COLUMNS + (0 if config.L2P20 else 3)] = 1
            h[2, config.REFERENCE_BASE] = seq[0]
            for j in range(1, len(seq), 2):
                h[2, config.REFERENCE_BASE + config.REFERENCE_COUNT * ((j + 1) // 2)] = seq[j] | (
                    (seq[j + 1] if j + 1 < len(seq) else 0) << 16
                )
            out = torch.zeros(1, 128, 192, device="cuda", dtype=torch.bfloat16)
            if config.L2P20:
                # The L2p20 pair filter finds all matching lags directly.
                # Explicit tasks are only needed for nonmatching final tokens.
                task = torch.empty(0, device="cuda", dtype=torch.int32)
                prior = torch.full((50304,), -8.0, device="cuda")
            else:
                task = torch.tensor([4 + (v << 12) + (1 << 22)], device="cuda", dtype=torch.int32)
                prior = None
            add_gaps(
                out, ids, torch.tensor(observed, device="cuda", dtype=torch.int32), 6, h.cuda(), inverse, task,
                prior=prior,
            )
            return out[0, 17, 160].item()

        for v in (2, 4, 6):
            query = words.copy()
            seq = words[-v:] + [17]
            self.assertEqual(run(v, seq, query), 0.0)
            if v < 4:
                query[6 - v] += 1
            elif v > 4:
                seq[v - 5] += 1
            else:
                seq[0] += 1
            self.assertGreater(run(v, seq, query), 0.0)
            query[-2] = 50256
            self.assertEqual(run(v, seq, query), 0.0)

    def test_correction_gradient_against_autograd(self):
        from track_1_short.l2p50.fit import grad_into
        from track_1_short.l2p50.scorer import correction, mlp, predict

        torch.manual_seed(8)
        net = mlp("cuda").bfloat16()
        weights = tuple(net.parameters())
        shapes = [p.numel() for p in weights]
        buf = torch.empty(sum(shapes), device="cuda")
        x = torch.randn(80, 16, weights[0].size(1), device="cuda").bfloat16()
        logp = torch.randn(80, 17, device="cuda").log_softmax(1)[:, :16].contiguous()
        y = torch.randint(0, 17, (80,), device="cuda")
        hit = torch.arange(16, device="cuda") == y[:, None]
        rows = torch.randperm(80, device="cuda")[:64]
        with torch.no_grad():
            grad_into(x, logp, hit, rows, weights, buf, shapes, grain=2)
        ref = correction(predict(net, x[rows]), logp[rows], hit[rows]).mean()
        expected = torch.cat([q.flatten().float() for q in torch.autograd.grad(ref, weights)])
        self.assertLess(float((buf - expected).norm() / expected.norm()), 0.015)

    def test_unconditional_candidates_and_full_vocabulary_loss(self):
        from track_1_short.perf.kernels.eval_ce import eval_ce
        from track_1_short.perf.kernels.infgram_prior import IndexPrior

        torch.manual_seed(7)
        n, v = 13, 2336  # includes a partial tile
        x = torch.linspace(-5.0, 5.0, v, device="cuda").bfloat16().expand(n, -1).contiguous()
        mask = torch.zeros((v, v // 8), device="cuda", dtype=torch.uint8)
        prior = IndexPrior(v, device="cuda", contexts=8, extra_rows=8)
        prior.unigram.fill_(-5.0)
        inputs = torch.arange(n, device="cuda", dtype=torch.int32)
        ids = (inputs, *prior.context(inputs))
        scores = 36 * torch.sigmoid((4.59 + x.float() * (0.73 + 0.008 * x.float())) / 9.0)
        logp = scores.log_softmax(1)
        y = torch.randint(0, v, (n,), device="cuda")
        expected = F.cross_entropy(scores, y, reduction="none")
        for k in (2048,):
            loss, stats, values, winners = eval_ce(x, y, mask, prior, ids, buckets=k)
            torch.testing.assert_close(loss, expected, atol=1e-5, rtol=1e-6)
            torch.testing.assert_close(stats[:, 0], scores.logsumexp(1))
            torch.testing.assert_close(stats[:, 1], -(logp.exp() * logp).sum(1), atol=1e-5, rtol=1e-5)
            self.assertTrue((winners % k == torch.arange(k, device="cuda")).all())
            torch.testing.assert_close(values, logp.gather(1, winners.long()), atol=1e-5, rtol=1e-6)
            shifted = eval_ce(x, (y + 1) % v, mask, prior, ids, buckets=k)
            for original, alternate in zip((stats, values, winners), shifted[1:]):
                torch.testing.assert_close(original, alternate)


if __name__ == "__main__":
    unittest.main()
