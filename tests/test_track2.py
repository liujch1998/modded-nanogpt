"""Checks for the 100B Track 2 prior, lookup path and full-vocabulary validation."""
import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.nn.functional as F

from track_1_short import config
from track_1_short.infgram import Infgram
from track_1_short.infgram_links import LinkBuilder, _cache_file
from track_1_short.perf.kernels.eval_ce import eval_ce
from track_1_short.perf.kernels.infgram_prior import IndexPrior, build_priors, unigram_shifts


class Track2Tests(unittest.TestCase):
    def test_training_seeds(self):
        for track2 in (False, True):
            self.assertEqual(config.training_seeds(None, track2), (None,))
            self.assertEqual(config.training_seeds("0", track2), (0,))
        self.assertEqual(config.training_seeds("5, 0,-42,5", True), (5, 0, -42, 5))
        with self.assertRaises(ValueError):
            config.training_seeds("1,2", False)
        for invalid in ("", "1,", "1,,2", "1,nan"):
            with self.assertRaises(ValueError):
                config.training_seeds(invalid, True)

    def test_seed_list_initialization(self):
        env = {"INFGRAM_RECIPE": "track2", "TRAIN_SEED": "42,43,44"}
        with patch.dict(os.environ, env, clear=True):
            preset = runpy.run_path(config.__file__)
        self.assertEqual(preset["TRAINING_SEEDS"], (42, 43, 44))
        self.assertEqual(preset["Hyperparameters"]().train_seed, 42)

    def test_schedule(self):
        with patch.dict(os.environ, {"INFGRAM_RECIPE": "track2"}, clear=True):
            preset = runpy.run_path(config.__file__)
        args = preset["Hyperparameters"]()
        self.assertTrue(preset["TRACK2"] and preset["HINTS_100B"] and preset["USE_HINTS"])
        self.assertEqual(args.num_scheduled_iterations + args.num_extension_iterations, 56)
        self.assertEqual(args.val_tokens, 10485760)
        self.assertEqual(preset["TRAINING_STAGES"][0].mtp_weights_start, [1., 0.35, 0.175])

    def test_value_only_prefetch(self):
        from concurrent.futures import ThreadPoolExecutor
        from track_1_short.perf.row_prefetch import RowPrefetch

        ids = torch.empty(0, dtype=torch.int32)
        batches = SimpleNamespace(peek=lambda i: SimpleNamespace(
            inputs_cpu=np.array([i, 1], dtype=np.int32), ngram_ids_cpu=ids.numpy()))
        value = Mock(live=None, grads_in_flight=None, landing=None)
        value.want_rows.side_effect = lambda arrays: np.unique(np.concatenate(arrays))
        with ThreadPoolExecutor(1) as pool:
            staging = SimpleNamespace(prep=pool, value_embed_ring=SimpleNamespace(upload=torch.from_numpy))
            prefetch = RowPrefetch(None, value, batches, range(5), lambda step: step % 2 == 1, staging)
            for step in range(5):
                self.assertIs(prefetch.forward_slots(step, ids), ids)
                prefetch.after_forward(step)
                prefetch.post_prep(step)
                event = prefetch.optimizer_event(step, .1, 0., 1e-8)
                if event is not None:
                    event.launch()
                    event.update()
                    event.finish()
            prefetch.close()
        np.testing.assert_array_equal(value.fill.call_args.args[0], [0, 1])
        self.assertEqual(value.request.call_count, 2)
        for call, rows in zip(value.request.call_args_list, ([1, 2, 3], [1, 4])):
            self.assertEqual(call.args[0].tolist(), rows)
            np.testing.assert_array_equal(call.args[1], rows)
        for method in (value.exchange_ids, value.start_land, value.send_grads, value.adam_update):
            self.assertEqual(method.call_count, 2)

    def test_dense_value_update(self):
        from track_1_short.perf.row_prefetch import DensePrefetch
        from track_1_short.perf.value_embed_pull import DenseValueEmbeds

        p = torch.nn.Parameter(torch.zeros(16, 4))
        optimizer = Mock()
        value = DenseValueEmbeds(p, 8, optimizer, rank=1, world_size=2, device=torch.device("cpu"))
        value.grad_accum.fill_(2.)
        batches = Mock()
        prefetch = DensePrefetch(None, value, batches, range(6), lambda step: step % 4 == 3, None)
        prefetch.post_prep(2)
        batches.peek.assert_called_once_with(5)
        ids = torch.empty(0, dtype=torch.int32)
        self.assertIs(prefetch.forward_slots(1, ids), ids)
        self.assertIsNone(prefetch.optimizer_event(2, 1., 0., 0.))
        event = prefetch.optimizer_event(3, 1., 0., 0.)

        def reduce(out, buf, *, async_op):
            self.assertTrue(async_op)
            return Mock(wait=lambda: out.copy_(buf[8:] + 4.))

        def update(param, grad):
            self.assertIs(p, param)
            torch.testing.assert_close(grad, torch.full_like(grad, 3.))
            p[8:].copy_(grad)

        def gather(out, part, *, async_op):
            self.assertTrue(async_op)
            torch.testing.assert_close(part, torch.full_like(part, 3.))
            return Mock(wait=lambda: out[:8].fill_(4.))

        optimizer.adam_update_shard.side_effect = update
        with patch("torch.distributed.reduce_scatter_tensor", reduce), patch(
                "torch.distributed.all_gather_into_tensor", gather):
            event.launch()
            self.assertTrue(torch.all(value.grad_accum == 2))
            event.update()
            self.assertFalse(value.grad_accum.any())
            event.finish()
            self.assertIsNotNone(value.landing)
            value.complete_land()
            prefetch.close()
        self.assertTrue(torch.all(p[:8] == 4))
        self.assertTrue(torch.all(p[8:] == 3))

    def test_frequency_correction(self):
        frequencies = np.zeros(50304)
        frequencies[:3] = [1e-2, 1e-4, 1e-6]
        base, small, large = unigram_shifts(frequencies, 16384, (10240, 24576))
        self.assertTrue(np.all(np.isfinite(small)))
        self.assertTrue(np.all(small >= large))
        self.assertTrue(np.all(large >= base))
        self.assertGreater(small[2] - base[2], small[1] - base[1])
        self.assertAlmostEqual(small[0], base[0])

    def test_shared_directory_without_links(self):
        ids = np.array([65535, 3, 257, 1, 2, 1, 1, 50256, 1] * 130 + [5, 1], dtype="<u2")
        raw = ids.tobytes()
        ranks = sorted(range(0, len(raw), 2), key=lambda i: raw[i:])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "tokenized").write_bytes(raw)
            (folder / "table").write_bytes(b"".join(i.to_bytes(5, "little") for i in ranks))
            e = Infgram(folder, threads=2, match_info=True)
            self.assertNotEqual(_cache_file(e, folder), _cache_file(e, folder, track2=True))
            before = e([1, 3, 2, 1], [0, 4], training=False)
            job = LinkBuilder(e, 0, 1, track2=True, direct=True, preload=True)
            self.addCleanup(job.close)
            seen = []
            job.publish(load_priors=lambda *args: seen.append(args))
            self.assertEqual(len(seen), 1)
            self.assertIs(seen[0][0], e.tokens)
            self.assertEqual(seen[0][1:], (0, 1, None, False))
            self.assertIsNone(e.links_ptr)
            self.assertFalse(e._directory.flags.writeable)
            self.assertTrue(torch.equal(before, e([1, 3, 2, 1], [0, 4], training=False)))

    def test_packed_cache_publication(self):
        self.check_publication(sharded=False)

    def test_sharded_cache_publication(self):
        with patch("track_1_short.infgram_links.SHARD_THRESHOLD", 1):
            self.check_publication(sharded=True)

    def test_overlap_cache_publication(self):
        # Only stub the GPU writer. The tiny CPU fixture produces the same
        # packed tables. Use the actual background work and publication.
        with patch("track_1_short.infgram_links.SHARD_THRESHOLD", 1):
            self.check_publication(sharded=True, overlap=True)

    def check_publication(self, *, sharded, overlap=False):
        # A tiny stand-in for the prior region also exercises unaligned
        # boundaries between the directory, priors and 24-bit inverse.
        ids = np.array([65535] + [3, 257, 1, 2, 1, 1, 50256, 1] * 135, dtype="<u2")
        raw = ids.tobytes()
        ranks = sorted(range(0, len(raw), 2), key=lambda i: raw[i:])
        payload = np.arange(37, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp, patch(
                "track_1_short.perf.kernels.infgram_prior.PRIOR_BYTES", len(payload)):
            folder = Path(tmp)
            (folder / "tokenized").write_bytes(raw)
            (folder / "table").write_bytes(b"".join(i.to_bytes(5, "little") for i in ranks))

            def prepare(tokens, rank, size, region, reused):
                self.assertEqual((rank, size), (0, 1))
                self.assertEqual(len(region), len(payload))
                self.assertEqual(region.flags.writeable, not reused)
                if reused:
                    np.testing.assert_array_equal(region, payload)
                else:
                    region[:] = payload

            for reuse in (False, True):
                engine = Infgram(folder, threads=2, match_info=True)
                seq = ids[1:98].astype(np.int32)
                direct = engine(seq, [0, len(seq)], training=False)
                builder = LinkBuilder(engine, 0, 1, track2=True, cache_dir=folder, preload=True)
                try:
                    self.assertEqual(builder.reused, reuse)
                    self.assertEqual(builder.cache.exists(), reuse)
                    if overlap and not reuse:
                        builder.future.result()
                        builder.gpu_links = True
                        with patch("track_1_short.perf.kernels.infgram_links.build_links"):
                            builder.prepare_gpu_links(None)
                        self.assertFalse(builder.cache.exists())
                    builder.publish(load_priors=prepare)
                    if overlap and not reuse:
                        self.assertTrue(builder.host_pages.done())
                    self.assertTrue(builder.cache.exists())
                    self.assertEqual(builder.cache.is_dir(), sharded)
                    self.assertEqual(engine.inverse_width, 3)
                    for view in (engine._inverse, engine._links, engine._directory):
                        self.assertFalse(view.flags.writeable)
                    got = engine(seq, [0, len(seq)], training=False)
                    self.assertTrue(torch.equal(got, direct))
                finally:
                    builder.close()
                # Parallel teardown must leave the shared cache and raw index intact.
                self.assertTrue(torch.equal(engine(seq, [0, len(seq)], training=False), direct))
                np.testing.assert_array_equal(engine.tokens, ids)

            if sharded:
                # Reject a truncated part before creating views or reading
                # any of its pages. The fixture owns the temporary cache.
                part = next(builder.cache.iterdir())
                with part.open("r+b") as f:
                    f.truncate(part.stat().st_size - 1)
                reader = LinkBuilder(Infgram(folder), 0, 1, track2=True, cache_dir=folder)
                try:
                    with self.assertRaisesRegex(ValueError, "cache part size"):
                        reader.publish(load_priors=prepare)
                finally:
                    reader.close()


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class Track2KernelTests(unittest.TestCase):
    @unittest.skipUnless(config.TRACK2, "needs the Track 2 native vote layout")
    def test_vote_counter(self):
        from track_1_short.infgram_pool import NativePool
        from track_1_short.perf.kernels.infgram_votes import VoteCounter

        # The first context has 160 different continuations with tied scores.
        # The second has repeated votes across the same range of suffixes.
        corpus = [65535]
        for j in range(160):
            corpus.extend([1000 + j, 123, 321, 7, 1 + j % 3, 234, 123, 8])
        raw = np.asarray(corpus, dtype="<u2").tobytes()
        ranks = sorted(range(0, len(raw), 2), key=lambda i: raw[i:])
        # Reconstruct the primary and secondary order from the byte-sorted
        # suffixes, independently of the lookup engine and vote counter.
        prefix = np.asarray([123, 321, 7], dtype="<u2").tobytes()
        continuations = [corpus[i // 2 - 1] for i in ranks if raw.startswith(prefix, i)]
        self.assertEqual(len(continuations), 160)
        counter = VoteCounter()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "tokenized").write_bytes(raw)
            (folder / "table").write_bytes(b"".join(i.to_bytes(5, "little") for i in ranks))
            engine = Infgram(folder, threads=2, match_info=True)
            inputs = np.array([7, 321, 123, 8, 123, 234, 9999], dtype=np.int32)
            bounds = [0, 3, 6, 7]
            if config.L2P50:
                # The wider context data uses a different validation layout.
                with self.assertRaisesRegex(ValueError, "Raw votes"):
                    NativePool(engine, raw_votes=True)
                return
            with NativePool(engine, raw_votes=True) as pool:
                self.assertEqual(pool.columns, 220)
                engine.reserve_validation(1, len(inputs), columns=pool.columns)
                for train in (False, True):
                    votes = engine.submit(pool, inputs, bounds, training=train).result()
                    self.assertEqual(votes[2, :20].tolist(), continuations[4::8])
                    count = 128 if train else 160
                    self.assertEqual((votes[2, 28:188] != -1).sum().item(), count)
                    groups = count // 8
                    centers = [(2 * j + 1) * 160 // (2 * groups) for j in range(groups)]
                    order = [token for c in centers for token in continuations[c - 4:c + 4]]
                    self.assertEqual((votes[2, 28:28 + count] & 65535).tolist(), order)
                    expected = engine(inputs, bounds, training=train)
                    self.assertTrue(torch.equal(counter(votes.cuda()).cpu(), expected))

    def test_gpu_links(self):
        import torch.distributed as dist
        from track_1_short.perf.kernels.infgram_links import build_links

        if torch.cuda.get_device_capability() != (9, 0) or dist.is_initialized():
            self.skipTest("Hopper test with a private NCCL process group")
        device = torch.device("cuda", torch.cuda.current_device())
        ids = np.array([65535] + [4, 257, 1, 2, 1, 1, 50256, 1] * 135, dtype="<u2")
        raw = ids.tobytes()
        ranks = sorted(range(0, len(raw), 2), key=lambda i: raw[i:])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "tokenized").write_bytes(raw)
            (folder / "table").write_bytes(b"".join(i.to_bytes(5, "little") for i in ranks))
            index = Infgram(folder, threads=2)
            ref = np.empty((2, 3 * len(ids)), dtype=np.uint8)
            index.build_links(ref[1], 0, len(ids), ref[0])
            result = np.empty_like(ref)
            dist.init_process_group("nccl", init_method=(folder / "group").as_uri(),
                                    rank=0, world_size=1, device_id=device)
            try:
                # Odd block size exercises the overlap at the boundary, a
                # partial final block, and repeated use of each staging slot.
                build_links(ids, index.table, 0, 1, device, lambda: result, step=73)
                np.testing.assert_array_equal(result, ref)
                bad = index.table.copy()
                bad[-5] |= 1
                with self.assertRaisesRegex(ValueError, "suffix offset"):
                    build_links(ids, bad, 0, 1, device, lambda: result, step=73)
            finally:
                dist.destroy_process_group()

    def test_reversed_counts_and_discount(self):
        # The first chunk and the rank boundary need preceding continuations.
        # Test all cells, including rare tokens and both EOS representations.
        v, eos = 384, 368
        ids = np.array([65535, 3, 257, 1, 2, 1, 1, eos, 1] * 130 + [5, 1], dtype="<u2")
        ids[9::39] = 9
        ids[95::101] = 8
        k, width = 17, 10
        prior = IndexPrior(v, device="cuda", contexts=11, extra_rows=k, extra_width=width)
        build_priors(ids, prior.pairs, prior.keys, prior.triples, extra=(prior.extra_keys, prior.extra),
                     chunk=127, eos=eos)
        # On GPUs without space for the shard, each distance streams
        # through a separate set of blocks with a shorter overlap.
        streamed = IndexPrior(v, device="cuda", contexts=11, extra_rows=k, extra_width=width, defer_extra=True)
        with patch("torch.cuda.mem_get_info", return_value=(0, 0)):
            build_priors(ids, streamed.pairs, streamed.keys, streamed.triples,
                         extra=(streamed.extra_keys, streamed.extra), chunk=113, eos=eos)
        self.assertTrue(torch.equal(prior.extra, streamed.extra))
        ids[ids == 65535] = eos
        freq = np.bincount(ids, minlength=v)
        prob = np.maximum(1, freq) / len(ids)

        def discounted(counts, base):
            totals = counts.sum(axis=1, keepdims=True)
            backoff = np.count_nonzero(counts, axis=1, keepdims=True) + 25
            ratio = (backoff + np.maximum(counts - 1, 0) / base) / (totals + 25)
            return np.round(16 * np.log(ratio)).clip(-127, 127).astype(np.int8)

        bases, contexts = [], []
        for d in range(1, 5):
            counts = np.zeros((v, v), dtype=np.int64)
            following = np.pad(ids[:-d], (d, 0), constant_values=eos)
            np.add.at(counts, (ids, following), 1)
            expected = discounted(counts, prob)
            np.testing.assert_array_equal(prior.pairs[d - 1].cpu().numpy(), expected)
            if d == 1:
                bigram = expected
                pairs = ids.astype(np.int64) * v + following
                top = np.sort(np.argsort(-counts.ravel(), kind="stable")[:11])
                np.testing.assert_array_equal(prior.keys.cpu().numpy(), top)
            if d == 2:
                triples = np.array([np.bincount(following[pairs == key], minlength=v) for key in top])
                base = np.exp(bigram[top % v] / 16) * prob
                np.testing.assert_array_equal(prior.triples.cpu().numpy(), discounted(triples, base))

            bases.append(np.exp(expected / 16) * prob)
            if d <= 2:
                keys = np.sort(np.argsort(-counts.ravel(), kind="stable")[:k])
                np.testing.assert_array_equal(prior.extra_keys[d - 1].cpu().numpy(), keys)
                contexts.append((keys, ids.astype(np.int64) * v + following))

        for gap, (keys, ctx) in enumerate(contexts, start=1):
            for lead, probs in enumerate(bases, start=1):
                d = gap + lead
                y = np.pad(ids[:-d], (d, 0), constant_values=eos) % width
                hits = np.array([np.bincount(y[ctx == key], minlength=width) for key in keys])
                base = np.pad(probs[keys % v], ((0, 0), (0, -v % width))).reshape(k, -1, width).sum(1)
                backoff = np.count_nonzero(hits, axis=1, keepdims=True) + 25
                num = np.maximum(0, hits - 1) + backoff * base + .5
                den = (hits.sum(axis=1, keepdims=True) + 25) * base + .5
                units = np.rint(16 * np.log(num / den))
                code = np.rint(np.sign(units) * np.sqrt(abs(units))).clip(-7, 8).astype(int) + 7
                lo, hi = np.split(code, 2, axis=1)
                packed = prior.extra[gap - 1, lead - 1].cpu().numpy()
                np.testing.assert_array_equal(packed, lo | (hi << 4))

        ids[42] = eos + 1
        with self.assertRaises(ValueError):
            build_priors(ids, prior.pairs, prior.keys, prior.triples, eos=eos)

    def test_causal_context(self):
        v, eos = 48, 47
        prior = IndexPrior(v, device="cuda", contexts=3, extra_rows=2, extra_width=16)
        prior.keys.copy_(torch.tensor([2 * v + 3, 3 * v + eos, eos * v + 2]))
        prior.extra_keys.copy_(torch.tensor([[2 * v + 3, 5 * v + 6], [2 * v + 4, 3 * v + 2]]))
        x = torch.tensor([2, 3, eos, 2, 3, 4, 5, 6], dtype=torch.int32, device="cuda")
        expected = [[-1, 2, -1, eos, 2, 3, 4, 5], [-1, -1, -1, -1, eos, 2, 3, 4],
                    [-1, -1, -1, -1, -1, eos, 2, 3], [-1, 0, -1, 2, 0, -1, -1, -1],
                    # Dense rows suppress the adjacent compressed lift only at the first horizon.
                    [-1, -1, -1, -1, -1, -1, -1, 1], [-1, -1, -1, -1, -1, 0, -1, -1],
                    [-1, -1, -1, -1, -1, -1, 0, -1], [-1, -1, -1, -1, -1, -1, -1, 0],
                    [-1, -1, -1, -1, -1, 0, -1, -1], [-1, -1, -1, -1, -1, -1, 0, -1],
                    [-1, -1, -1, -1, -1, -1, -1, 0], [-1, -1, -1, -1, -1, -1, -1, -1]]
        actual = prior.context(x, eos)
        self.assertEqual(torch.stack(actual).tolist(), expected)
        for end in range(1, len(x)):
            before = prior.context(x[:end], eos)
            for ref, test in zip(actual, before):
                self.assertTrue(torch.equal(ref[:end], test))

    def test_cache_round_trip(self):
        # Exercise the byte layout, including an unaligned key array.
        v = 50304
        prior = IndexPrior(32, device="cuda", contexts=13, extra_rows=9, extra_width=8)
        prior.pairs.random_(-125, 125)
        prior.triples.random_(-125, 125)
        prior.keys.random_(0, v * v)
        prior.extra_keys.random_(0, v * v)
        prior.extra.random_(0, 256)
        arrays = (prior.pairs, prior.keys, prior.triples, prior.extra_keys, prior.extra)
        buf = np.empty(sum(t.nbytes for t in arrays) + 1, dtype=np.uint8)[1:]
        with patch("track_1_short.perf.kernels.infgram_prior.build_priors"):
            for rank in range(3):
                prior.load_priors(None, rank, 3, buf, False)
        buf.flags.writeable = False
        copy = IndexPrior(32, device="cuda", contexts=13, extra_rows=9, extra_width=8, defer_extra=True)
        copy.load_priors(None, 0, 3, buf, True)
        for a, b in zip(arrays, (copy.pairs, copy.keys, copy.triples, copy.extra_keys, copy.extra)):
            self.assertTrue(torch.equal(a, b))

    def test_calibrated_shift(self):
        from track_1_short.perf.kernels.infgram_bias import (
            BIAS_ROWS, BIAS_SIZE, LOCAL_TOK, NEIGHBOR_TOK, RECENT_BASE, RECENT_SIZE, RECENT_TOK, shift_logits,
        )
        # All four sources suggest the same token. Repeated primary
        # and local votes must each add only one correction.
        ids = torch.full((1, RECENT_BASE + RECENT_SIZE), -1, device="cuda", dtype=torch.int32)
        ids[0, :20] = 3
        ids[0, 21:25] = 3
        ids[0, 25:28] = torch.tensor([2, 4, 8], device="cuda")
        ids[0, 28] = ids[0, RECENT_BASE] = 3
        cells = torch.zeros(1, device="cuda", dtype=torch.long)
        base = torch.zeros(64, device="cuda")
        base[3] = -3.
        bias = torch.zeros(BIAS_SIZE, device="cuda")
        for start, amount in zip((BIAS_ROWS, LOCAL_TOK, NEIGHBOR_TOK, RECENT_TOK), (3., 1., 4., 1.5)):
            bias[start + 3] = amount
        logits = torch.zeros((1, 64), device="cuda")
        logits[0, 3] = -1.
        # Training and the existing presets have no calibration table.
        additive = logits.clone()
        shift_logits(additive, ids, cells, bias, None)
        self.assertAlmostEqual(additive[0, 3].item(), -1. + 3. + 1. + 2. + 1.5)
        self.assertEqual(torch.count_nonzero(additive), 1)
        shift_logits(logits, ids, cells, bias, None, base)
        z, u, g = -1., 2., -.6
        z += 3. * (1.10 - .0475 * z - .0425 * u)
        z += 1.35 - .03 * z - .125 * u - .38 * g + .64
        # The synthetic metadata is zero with the smallest confidence cell.
        delta = .5 * (-.43 - .27 * z / 4) + .13 * u / 4 + .20 * z / 4 - .19 * u / 4 + .045
        z += 2. * (1.11 - .033 * z - .049 * u + .11 * g) - .36 + delta
        z += 1.5 * (1.11 - .05 * z - .047 * u - .035 * 1.5 - .09 * g) + 1.30
        self.assertAlmostEqual(logits[0, 3].item(), z, places=5)
        self.assertEqual(torch.count_nonzero(logits), 1)

    @unittest.skipUnless(config.TRACK2, "needs the compact model")
    def test_mlp_bank_layout(self):
        from track_1_short.model import gpt
        from track_1_short.model.gpt import GPT

        layers = (0, 1, 2, 3, 5, 8, 9, 10) if config.L2P50 else (0, 3, 8, 10)
        self.assertEqual(gpt.ATTN_LAYERS, layers)
        self.assertEqual(gpt.MLP_LAYERS, layers)
        self.assertEqual(gpt.NUM_MLP_SLOTS, len(gpt.MLP_LAYERS))
        self.assertEqual(gpt.VALUE_EMBED_LAYERS, (8, 10))
        # Exercise the actual weight refresh without allocating the full model.
        net = GPT.__new__(GPT)
        torch.nn.Module.__init__(net)
        net.device = torch.device("cuda")
        net.init_mlp(config.MODEL_DIM)
        self.assertFalse(net.mlp_bank.frozen_matrices)
        self.assertEqual(net.mlp_bank.reshape[0], 2 * len(layers))
        net.mlp_bank.data = net.mlp_bank.data.to(device=net.device, dtype=torch.bfloat16)
        net.mlp_bank.data[:, 1].uniform_(-.1, .1)
        net.post_lambdas = torch.arange(22, device=net.device).reshape(11, 2).float() / 7
        net.quantize_mlp_fp8(refresh_lm=False)
        # Layer 10 uses a dynamic scale. Its slot must keep the identity.
        expected = net.post_lambdas[list(gpt.MLP_LAYERS), 1].bfloat16().float()
        expected[-1] = 1.
        torch.testing.assert_close(net._mlp_fold_p, expected, rtol=0., atol=0.)
        torch.testing.assert_close(net._mlp_down_scales_folded, net._mlp_down_scales * expected)
        torch.testing.assert_close(net._mlp_dq_bwd_folded, net._mlp_dq_bwd * expected)
        for row, col in [(net._mlp_up_f8, net._mlp_up_f8_col), (net._mlp_down_f8_row, net._mlp_down_f8)]:
            self.assertTrue(torch.equal(row.float(), col.float()))

    def test_secondary_calibration(self):
        from track_1_short.perf.kernels.infgram_bias import (
            BIAS_SIZE, NEIGHBOR_TOK, RECENT_BASE, RECENT_SIZE, shift_logits,
        )
        # Exercise every packed vote bin, including those outside the
        # shorter training scan. No other source shifts the chosen token.
        meta = torch.arange(8 * 4 * 8 * 32 * 2, dtype=torch.int32, device="cuda")
        cells = (meta % 200).long()
        ids = meta.new_full((len(meta), RECENT_BASE + RECENT_SIZE), -1)
        ids[:, :28] = 0
        ids[:, 0] = 3 * (meta % 2)
        ids[:, 28] = (meta << 16) | 3
        bias = torch.zeros(BIAS_SIZE, device="cuda")
        bias[NEIGHBOR_TOK + 3] = 4.
        unigram = torch.full((64,), -3., device="cuda")
        logits = torch.zeros((len(meta), 64), device="cuda")
        initial = (meta % 11 - 5).float()
        logits[:, 3] = initial
        shift_logits(logits, ids, cells, bias, None, unigram)

        code = meta // 2 % 32
        votes = torch.where(code < 16, code + 1., 17. * torch.exp2((code - 16) / 3.))
        size = torch.tensor([2, 6, 16, 34, 68, 128, 192, 384], device="cuda")[meta // 64 % 8]
        same = meta // 512 >= 24
        z = initial / 4.
        gain = 1.11 - .033 * initial - .049 * 2 + .11 * (cells // 25 - 2) * .30
        expected = initial + 2. * gain - .36
        bucket = meta // 512
        order = torch.where(same, bucket - 24, bucket // 3)
        peak = .5 * (cells % 5 - 2)
        expected += .5 * (.90 * (meta % 2) + .43 * peak + .76 * same - .27 * z)
        expected += z * (.52 * (votes >= size) - .21 * same) - .065 * peak
        expected += (size >= 128) * (.07 - .45 * (meta % 2) - .53 * .5)
        expected += (order <= 2) * (.20 * z - .095)
        expected += votes.log2() * .25 * (.17 * z + .385 * .5 - .125 * .5)
        expected += (code == 0) * (.0225 * (meta // 64 % 8 + 2))
        torch.testing.assert_close(logits[:, 3], expected, atol=4e-6, rtol=0.)
        logits[:, 3] = 0.
        self.assertEqual(torch.count_nonzero(logits), 0)

    def test_association_rows(self):
        from track_1_short.perf.kernels.infgram_prior import _association_rows

        torch.manual_seed(328)
        tables = torch.randint(-127, 128, (4, 256, 256), device="cuda", dtype=torch.int8)
        for block in (tables[:, 43:97], tables[:, :, 43:97], tables):
            x = block.float()
            pos = x.clamp_min(0.)
            reference = (pos * pos.sqrt() + x.clamp_max(0.)).sum(0).bfloat16()
            torch.testing.assert_close(_association_rows(block), reference, rtol=0.008, atol=1.e-4)

    def test_initial_projection(self):
        torch.manual_seed(26)
        prior = IndexPrior(256, device="cuda")
        prior.pairs[0].random_(-127, 128)
        noise = torch.randn(256, 32, device="cuda", dtype=torch.bfloat16)
        original = noise.clone()
        rows = prior.project(noise)
        self.assertTrue(torch.equal(original, noise))
        self.assertTrue(torch.equal(rows, prior.project(noise)))
        reference_dim = 256 if config.L2P50 else noise.size(1)
        torch.testing.assert_close(rows.square().sum(1), torch.full((256,), reference_dim * 0.065 ** 2, device="cuda"))
        # A zero table must never yield a NaN.
        prior.pairs[0].zero_()
        self.assertEqual(torch.count_nonzero(prior.project(noise)), 0)

    def test_sampled_and_full_prior(self):
        if torch.cuda.get_device_capability()[0] < 9:
            self.skipTest("The fused cross-entropy kernel requires Hopper or later")
        from track_1_short.perf.kernels.cross_entropy import (
            CE_KERNEL_BLOCK_SIZE, SOFTCAP_A, SOFTCAP_B, SOFTCAP_C, compile_ce_kernel,
        )
        from track_1_short.sampled_softmax import ALL_CANDIDATE_COUNTS

        # Use exactly representable shifts to compare the fused addition
        # with a separate reference addition, including the fp8 gradients.
        torch.manual_seed(7)
        n, v = 47, 50304
        prior = IndexPrior(v, device="cuda", contexts=16)
        inputs = torch.randperm(v, device="cuda", dtype=torch.int32)[:n].clone()
        inputs[-1] = v - 1  # offset above signed int32
        prior.pairs[0][inputs] = torch.randint(-1, 2, (n, v), device="cuda", dtype=torch.int8) * 40
        prior.unigram.random_(-3, 4).mul_(0.25)
        inputs[10] = 50256
        keys = inputs[:16].long() * v + inputs[1:17]
        prior.keys.copy_(keys.sort().values)
        # Keep the reference at or below 4, where FP8 can represent 0.25 steps.
        prior.triples.random_(-1, 2).mul_(16)
        mtp = torch.tensor([1., .5, .25], device="cuda")
        prefix = torch.full((n,), -1, device="cuda")
        weight = torch.zeros(1, device="cuda")

        def run(raw, y, extra):
            width = raw.size(1)
            kernel = compile_ce_kernel(width, use_prior=bool(extra))
            loss = torch.empty(n, device="cuda")
            grad = torch.empty_like(raw, dtype=torch.float8_e5m2)
            kernel((n, 1, 1), (CE_KERNEL_BLOCK_SIZE, 1, 1),
                   (raw, y, mtp, prefix, weight, loss, grad, n, 3, SOFTCAP_A, SOFTCAP_B, SOFTCAP_C, 1., *extra),
                   shared_mem=width * 2)
            return loss, grad.float()

        for width in (*ALL_CANDIDATE_COUNTS, v):
            col = torch.randperm(v, device="cuda")[:width].sort().values
            sample = None if width == v else SimpleNamespace(candidates=col, rows=col[:, None])
            args = prior.args(inputs, sample)
            i = 0 if sample is None else 1 + ALL_CANDIDATE_COUNTS.index(width)
            torch.testing.assert_close(args[1], prior.unigram[i, col])
            if sample is not None:
                self.assertTrue(torch.equal(args[-1].long(), col))
            raw = torch.randint(-1, 2, (n, width), device="cuda").float().to(torch.float8_e4m3fn)
            y = torch.randint(width, (n,), device="cuda")
            y[0] = width - 1
            adjusted = raw.float() + args[1] + prior.pairs[0][inputs[:, None], col].float() * (0.7 / 16)
            tri = args[3]
            self.assertEqual((tri >= 0).sum().item(), 15)
            adjusted += prior.triples[tri[:, None], col].float() * ((tri >= 0)[:, None] * (0.5 / 16))
            ref_loss, ref_grad = run(adjusted.to(raw.dtype), y, [])
            loss, grad = run(raw, y, args)
            torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-6)
            self.assertLess((grad != ref_grad).float().mean().item(), 1e-5)
            self.assertTrue(torch.isfinite(grad).all())

    def test_eager_dual_quantization(self):
        if torch.cuda.get_device_capability()[0] < 9:
            self.skipTest("The FP8 kernels require Hopper or later")
        from track_1_short.perf.kernels import mlp

        for fmt, limit in [(torch.float8_e4m3fn, 448.), (torch.float8_e5m2, 57344.)]:
            for n, d in [(257, 256), (119, 131)]:
                x = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
                scale = torch.tensor(1.8 / limit, device="cuda")
                with patch.object(mlp, "TRACK2_EAGER", True):
                    row, col = mlp.quantize_dual_layout_fused(x, scale, fmt)
                ref = (x.float() * (1. / scale)).clamp(-limit, limit).to(fmt).view(torch.uint8)
                self.assertTrue(torch.equal(row.view(torch.uint8), ref))
                self.assertTrue(torch.equal(col.T.view(torch.uint8), ref))

    def test_track2_shard_adam(self):
        from track_1_short.perf.kernels.replicated_adam import fused_adam_
        torch.manual_seed(7)
        b1, b2, eps, rate, decay = .5, .95, 1.e-8, .03, .002
        for dtype in (torch.float16, torch.bfloat16):
            p = torch.randn(5143, device="cuda", dtype=torch.bfloat16)
            g = torch.randn_like(p, dtype=dtype)
            avg = torch.randn_like(p, dtype=torch.float32)
            sq = torch.rand_like(avg)
            a = avg.clone().mul_(b1).add_(g, alpha=1-b1)
            b = sq.clone().mul_(b2).addcmul_(g, g, value=1-b2)
            step = a / (b.sqrt() + eps) * rate
            step.addcmul_(p, (step * p) > 0, value=decay)
            ref = p.clone().sub_(step)
            fused_adam_(p, g, avg, sq, None, (b1, 1-b1, b2, 1-b2, eps, rate, decay))
            torch.testing.assert_close(avg, a)
            torch.testing.assert_close(sq, b)
            torch.testing.assert_close(p, ref)

    def test_eval_residuals(self):
        from track_1_short.perf.kernels.residual_blend import blend

        torch.manual_seed(124)
        kw = dict(device="cuda", dtype=torch.bfloat16)
        x, y, z = torch.randn(3, 1, 21, 256, **kw).unbind()
        coef = torch.randn(1, 21, 10, **kw).split(1, dim=-1)
        scale = torch.randn((), **kw)
        out = blend((x, scale), (y, None), (z, coef[2]))
        self.assertTrue(torch.equal(out, scale * x + y + coef[2] * z))
        sources = list(torch.randn(10, *x.shape, **kw).unbind())
        delta = torch.randn(1, 21, 10, 4, **kw)
        actual = blend((x, None), *zip(sources, coef), delta=delta)
        ref = x.unflatten(-1, (4, 64))
        for i, t in enumerate(sources):
            gate = coef[i] + delta[..., i, :]
            ref = ref + gate.unsqueeze(-1) * t.unflatten(-1, (4, 64))
        self.assertTrue(torch.equal(actual, ref.flatten(-2)))

    def test_residual_gradients(self):
        from track_1_short.perf.kernels.residual_blend import blend
        from track_1_short.perf.residual_fusion import scale

        torch.manual_seed(802)
        kw = dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for n in (519, 12288):
            x, y, z = torch.randn(3, 1, n, 256, **kw).unbind()
            gates = torch.randn(1, n, 10, **kw).split(1, dim=-1)
            r = torch.randn((), **kw)
            dy = torch.randn_like(x)

            def check(out, ref, inputs):
                self.assertTrue(torch.equal(out, ref))
                got = torch.autograd.grad(out, inputs, dy)
                expected = torch.autograd.grad(ref, inputs, dy)
                for a, b in zip(got, expected):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)

            check(blend((x, r), (y, None), (z, gates[3])),
                  scale(r, x) + y + gates[3] * z, (x, y, z, r, gates[3]))

            sources = torch.randn(10, *x.shape, **kw).unbind()
            delta = torch.randn(1, n, 10, 4, **kw)
            actual = blend((x, None), *zip(sources, gates), delta=delta)
            ref = x.unflatten(-1, (4, 64))
            for i, t in enumerate(sources):
                gate = gates[i] + delta[..., i, :]
                ref = ref + gate.unsqueeze(-1) * t.unflatten(-1, (4, 64))
            check(actual, ref.flatten(-2), (x, *sources, *gates, delta))

    def test_validation_loss(self):
        # Includes the actual padded vocabulary width, a partial tile,
        # byte boundaries, extreme logits and masked targets.
        torch.manual_seed(17)
        for n, v in ((19, 80), (27, 50304)):
            ids = torch.randint(v, (n,), dtype=torch.int32, device="cuda")
            targets = torch.randint(v, (n,), device="cuda")
            raw = (torch.randn(n, v, device="cuda") * 20).to(torch.float8_e4m3fn)
            mask = torch.randint(256, (v, v // 8), device="cuda", dtype=torch.uint8)
            bits = torch.arange(8, device="cuda", dtype=torch.uint8)
            w = 2048
            prior = IndexPrior(v, device="cuda", contexts=16, extra_rows=9, extra_width=w)
            prior.extra.random_(0, 256)
            targets[:4] = torch.tensor([0, min(w // 2, v) - 1, w // 2 % v, v - 1], device="cuda")
            cells = torch.randint(0, 200, (n,), device="cuda")
            prior.pairs.random_(-127, 128)
            prior.triples.random_(-127, 128)
            prior.unigram[0].normal_()
            ids[-1] = v - 1  # offset above signed int32
            aux = [torch.randint(-1, v, (n,), device="cuda") for _ in range(3)]
            aux.append(torch.randint(-1, len(prior.triples), (n,), device="cuda"))
            aux[0][1] = aux[3][2] = -1
            aux.extend(torch.randint(-1, 9, (n,), device="cuda") for _ in range(8))
            rows = (ids, *aux)
            dropped = ((mask[ids, :, None] >> bits) & 1).view(n, v).bool()
            for code in (None, cells):
                g = torch.zeros(n, 1, device="cuda") if code is None else (code[:, None] // 25 - 2) * 0.30
                shifts = []
                cols = torch.arange(v, device="cuda")
                for i, t in zip(rows[:5], (*prior.pairs, prior.triples)):
                    shifts.append(t[i[:, None], cols].float() / 16 * (i >= 0)[:, None])
                pair, d2, d3, d4, triple = shifts
                weights = (.60, .22, .185, .25, .27, .16, .145, .20)
                extra = 0.
                for i, t, weight in zip(rows[5:], prior.extra.flatten(0, 1), weights):
                    byte = t[i[:, None], cols % (w // 2)].int()
                    value = ((byte >> (cols % w >= w // 2).int().mul(4)) & 15) - 7
                    extra += weight * (value * value.abs() / 16) * (i >= 0)[:, None]
                skip = (d2 + d3 + d4) / 3.
                z, u = raw.float(), prior.unigram[0] + 5.
                adjusted = 4.59 + .73 * z + .84 * u + .008 * z.square() + .013 * u.square()
                adjusted += .71 * pair + .62 * triple + .165 * d2 + .205 * d3 + .28 * d4 + .90 * extra
                adjusted += g * (.135 * z + .02 * u - .10 * pair - .01 * triple
                                 - .125 * d2 - .08 * d3 - .145 * d4 - .155 * extra)
                adjusted -= z * (.021 * pair + .015 * triple + .025 * skip + .025 * extra)
                adjusted += u * (.017 * pair + .03 * triple - .11 * skip + .07 * extra)
                adjusted += .006 * triple.square() - .10 * skip.square()
                adjusted += extra * (.025 * triple + .16 * skip - .004 * extra)
                scores = 36 * torch.sigmoid(adjusted / 9.)
                expected = F.cross_entropy(scores.masked_fill(dropped, -60.), targets, reduction="none")
                got = eval_ce(raw, targets, mask, prior, rows, code)
                torch.testing.assert_close(got, expected, atol=2e-5, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
