"""Reference checks for the short infgram recipe."""
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

import torch

from track_1_short.config import HINT_COLUMNS, RECENT_BASE
from track_1_short.infgram import PendingLookup
from track_1_short.perf.infgram_prefetch import InfgramTransfers, _LimitedPool


class ValidationPoolTest(unittest.TestCase):
    def test_validation_leaves_room_for_training(self):
        # One running validation job, a second waiting to submit, and a training
        # job which can still run immediately on the shared pool's second worker.
        release = threading.Event()
        waiting = threading.Event()

        def submit_next():
            waiting.set()
            return limited.submit(int, "3")

        with ThreadPoolExecutor(2) as workers, ThreadPoolExecutor(1) as reader:
            limited = _LimitedPool(workers, 1)
            first = limited.submit(release.wait, 10)
            try:
                second = reader.submit(submit_next)
                self.assertTrue(waiting.wait(3))
                self.assertEqual(workers.submit(int, "2").result(3), 2)
                self.assertFalse(second.done())
            finally:
                release.set()
            self.assertTrue(first.result(3))
            self.assertEqual(second.result(3).result(3), 3)

    def test_failed_job_releases_slot(self):
        with ThreadPoolExecutor(1) as workers:
            limited = _LimitedPool(workers, 1)
            with self.assertRaises(ValueError):
                limited.submit(int, "bad").result(3)
            self.assertEqual(limited.submit(int, "1").result(3), 1)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class InfgramCudaTest(unittest.TestCase):
    def test_mean_and_weight_gradient(self):
        from track_1_short.perf.kernels.infgram_mean import InfgramMean
        rng = torch.Generator("cuda").manual_seed(2026)
        for n, vocab, stride in ((1, 3, 20), (397, 259, 21), (1025, 193, 20)):
            ids = torch.randint(vocab, (n, stride), generator=rng, device="cuda", dtype=torch.int32)
            ids[::3, :20] = 0
            ids[1::3, :10] = vocab - 1
            if stride > 20:
                ids[:, 20] = vocab + 1  # metadata must never index the embedding table
            weight = torch.randn(vocab, 256, generator=rng, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn(256, n, generator=rng, device="cuda", dtype=torch.bfloat16).T
            got = InfgramMean.apply(weight, ids)
            ref = torch.nn.functional.embedding(ids[:, :20], weight).mean(1)
            torch.testing.assert_close(got, ref, rtol=.008, atol=.00003)
            grad = torch.autograd.grad(got, weight, dy)[0]
            expected = torch.autograd.grad(ref, weight, dy)[0]
            torch.testing.assert_close(grad, expected, rtol=.01, atol=.0002)

    def test_async_copy_and_worker_error(self):
        with ThreadPoolExecutor(2) as workers:
            pipeline = InfgramTransfers(torch.device("cuda", torch.cuda.current_device()), workers, 2)
            try:
                self.assertNotEqual(pipeline.stream, torch.cuda.current_stream())
                src = torch.arange(12345, dtype=torch.int32, pin_memory=True)
                pending = pipeline.submit(PendingLookup(src, []))
                consumer = torch.cuda.Stream()
                with torch.cuda.stream(consumer):
                    copy = pending.result().clone()
                consumer.synchronize()
                torch.testing.assert_close(copy.cpu(), src)
                bad = pipeline.submit(PendingLookup(src, [workers.submit(int, "bad")]))
                with self.assertRaises(ValueError):
                    bad.result()
            finally:
                pipeline.close()

    def test_validation_pipeline_keeps_training_copies_independent(self):
        from track_1_short.data import Batch
        from track_1_short.perf.pinned_batches import PinnedBatchStaging

        device = torch.device("cuda", torch.cuda.current_device())
        staging = PinnedBatchStaging(7, 2, device)
        blocker = threading.Event()
        ready = threading.Event()

        def validation_loader(*, staging, pool):
            self.assertIsNone(staging)
            for i in range(3):
                x = torch.full((7,), i, dtype=torch.int32)
                y = x.long() + 1
                cu = torch.tensor([0, len(x)], dtype=torch.int32)
                rows = torch.arange(2 * len(x), dtype=torch.int32)
                host = torch.full((7, 21), 100 + i, dtype=torch.int32, pin_memory=True)
                pending = PendingLookup(host, [pool.submit(blocker.wait, 10)])
                ready.set()
                yield Batch(x, y, cu, rows, rows.numpy(), y, x.numpy(), infgram_pending=pending)

        with ThreadPoolExecutor(3) as pool:
            transfers = InfgramTransfers(device, pool, 3)
            try:
                batches = transfers.prefetch_validation(validation_loader, 3)
                self.assertTrue(ready.wait(5))
                ids = torch.arange(31, dtype=torch.int32, pin_memory=True)
                training = transfers.submit(PendingLookup(ids, []))
                torch.testing.assert_close(training.result().cpu(), ids)
                self.assertFalse(batches.done())
                blocker.set()
                for i, batch in enumerate(batches.result(5)):
                    self.assertEqual(batch.inputs.device.type, "cpu")
                    batch = batch.stage(staging).resolve_infgram()
                    self.assertIsNone(batch.infgram_pending)
                    self.assertEqual(batch.infgram_ids.device, device)
                    self.assertTrue((batch.infgram_ids == i + 100).all())
                    self.assertTrue((batch.inputs == i).all())
                    self.assertTrue((batch.targets == i + 1).all())
            finally:
                blocker.set()
                transfers.close()

    def test_confidence_and_injection(self):
        from track_1_short.model.infgram_hints import InfgramHints
        from track_1_short.perf.kernels.infgram_bins import infgram_class
        from track_1_short.model.layers import norm
        rng = torch.Generator("cuda").manual_seed(13)
        n, d = 133, 512
        data = torch.randint(0, 91, (n, HINT_COLUMNS), generator=rng, device="cuda", dtype=torch.int32)
        data[::3, :20] = 0
        data[1::3, :9] = 4
        data[2::3, :15] = 7
        length = torch.arange(n, device="cuda") % 35
        size = (torch.arange(n, device="cuda") * 5) % 32 + 1
        data[:, 20] = length * 33 + size
        ids = data[:, :20]
        votes = (ids[:, :, None] == ids[:, None, :]).sum(-1).amax(-1)
        cell = 25 * sum((length >= k).long() for k in (3, 4, 5, 6, 8, 12, 20))
        cell += 5 * sum((size >= k).long() for k in (2, 3, 6, 16))
        cell += sum((votes >= k).long() for k in (6, 10, 15, 20))
        torch.testing.assert_close(infgram_class(data), cell)
        table = torch.randn(91, d, generator=rng, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        adapter = InfgramHints(d, 50304).cuda()
        with torch.no_grad():
            adapter.local_offset.normal_(std=0.07, generator=rng)
            adapter.offset.normal_(std=0.1, generator=rng)
            adapter.gate.normal_(std=0.002, generator=rng)
        hints = adapter(table, data)
        mean = table.detach()[ids].float().mean(1).bfloat16().float()
        torch.testing.assert_close(hints.mean, mean)
        self.assertFalse(hints.mean.requires_grad)
        values = []
        for site in range(3):
            x = torch.randn(n, d, generator=rng, device="cuda", dtype=torch.bfloat16)
            if site:
                x = x.unsqueeze(0)
            x.requires_grad_()
            actual = adapter.inject(x, hints, site)
            state = norm(x.view(n, d)).float()
            score = (state * adapter.gate[site]).sum(-1, keepdim=True)
            signal = mean * adapter.gain[cell, site, None] + adapter.offset[cell]
            if site == 0:
                length, count, dist = data[:, 25:28].T
                age = (dist > 4).int() + (dist > 16).int() + (dist > 128).int()
                bucket = (length.clamp_max(7) * 4 + (count - 1).clamp(0, 3)) * 4 + age
                signal = signal + (length > 0)[:, None] * adapter.local_offset[bucket]
            add = (adapter.scale[site] * (1 + torch.tanh(score)) * signal).to(x.dtype)
            torch.testing.assert_close(actual, x + add.view_as(x))
            values.append(actual.float().square().mean())
        sum(values).backward()
        self.assertIsNone(table.grad)
        for name, parameter in adapter.named_parameters():
            if name == "bias":  # exercised separately at the softmax
                continue
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertTrue(parameter.grad.any(), name)

    def test_sampled_and_full_logit_shifts(self):
        from track_1_short.perf.kernels.infgram_bias import BIAS_ROWS, BIAS_SIZE, LOCAL, LOCAL_TOK, shift_grad, shift_logits
        from track_1_short.perf.kernels.infgram_bins import NUM_CLASSES
        gen = torch.Generator("cuda").manual_seed(7)
        rows, vocab, scale = 127, 257, 0.125
        cells = torch.randint(NUM_CLASSES, (rows,), generator=gen, device="cuda")
        ids = torch.randint(vocab, (rows, HINT_COLUMNS), generator=gen, device="cuda", dtype=torch.int32)
        ids[::2, :20] = 5
        ids[:, 20] = 2100  # metadata must never be treated as a token
        ids[:, 28:] = -1
        ids[:, 28:38] = torch.arange(10, device="cuda") + torch.randint(
            0, 16384, (rows, 10), generator=gen, device="cuda", dtype=torch.int32) * 65536
        ids[:, RECENT_BASE:RECENT_BASE + 16] = torch.arange(16, device="cuda") + torch.randint(
            0, 480, (rows, 16), generator=gen, device="cuda", dtype=torch.int32) * 65536
        ids[::5, RECENT_BASE:] = -1
        ids[::3, 21:25] = 5  # overlap with the primary update and duplicate a local entry
        ids[:, 26] %= 7
        bias = torch.randn(BIAS_SIZE, device="cuda", generator=gen, requires_grad=True)
        for width, dtype in [(w, d) for w in (vocab, 153) for d in (torch.bfloat16, torch.float8_e4m3fn)]:
            logits = torch.randn(rows, width, generator=gen, device="cuda").to(dtype)
            dy = torch.randn(rows, width, generator=gen, device="cuda").to(torch.float8_e5m2)
            pos = None
            if width < vocab:
                pos = torch.randperm(vocab, generator=gen, device="cuda", dtype=torch.int32)
                pos[pos >= width] = -1
            tokens = ids[:, :20]
            same = tokens[:, :, None] == tokens[:, None, :]
            columns = tokens if pos is None else pos[tokens]
            select = (columns >= 0) & (same.tril().sum(2) == 1)
            row = torch.arange(rows, device="cuda")[:, None].expand_as(tokens)[select]
            col = columns[select]
            votes = same.sum(-1)[select]
            added = bias[cells[row] * 20 + votes - 1] + bias[BIAS_ROWS + tokens[select]]
            expected = logits.float().clone()
            expected[row, col] += added
            objective = (added * dy.float()[row, col] * scale).sum()
            expected = expected.to(dtype).float()
            length, count, age = ids[:, 25:28].T
            local = ids[:, 21:25].clone()
            local[torch.arange(4, device="cuda")[None, :] >= count[:, None]] = -1
            columns = local if pos is None else pos[local]
            same = local[:, :, None] == local[:, None, :]
            valid = (columns >= 0) & (local >= 0) & (same.tril().sum(2) == 1)
            row = torch.arange(rows, device="cuda")[:, None].expand_as(local)[valid]
            col = columns[valid]
            age_bin = (age > 4).int() + (age > 16).int() + (age > 128).int()
            bucket = (length.clamp_max(7) * 4 + (count - 1).clamp(0, 3)) * 4 + age_bin
            hit = (local[:, :, None] == tokens[:, None, :]).any(-1)
            key = (bucket[row] * 4 + same.sum(-1)[valid] - 1) * 2 + hit[valid].int()
            extra = bias[LOCAL + key] + bias[LOCAL_TOK + local[valid]]
            expected[row, col] += extra
            objective = objective + (extra * dy.float()[row, col] * scale).sum()
            from track_1_short.perf.kernels.infgram_bias import NEIGHBOR, NEIGHBOR_TOK
            pairs = ids[:, 28:RECENT_BASE]
            tid = (pairs & 65535).masked_fill(pairs < 0, 0)
            columns = pos[tid] if pos is not None else tid
            valid = (pairs >= 0) & (columns >= 0)
            row = torch.arange(rows, device="cuda")[:, None].expand_as(tid)[valid]
            col = columns[valid]
            shift = 0.5 * (bias[NEIGHBOR + (pairs[valid] >> 16)] + bias[NEIGHBOR_TOK + tid[valid]])
            expected = expected.to(dtype).float()
            expected[row, col] += shift
            objective = objective + (shift * dy.float()[row, col] * scale).sum()
            from track_1_short.perf.kernels.infgram_bias import RECENT, RECENT_SCORE, RECENT_TOK
            pairs = ids[:, RECENT_BASE:]
            tid = (pairs & 65535).masked_fill(pairs < 0, 0)
            columns = pos[tid] if pos is not None else tid
            valid = (pairs >= 0) & (columns >= 0)
            row = torch.arange(rows, device="cuda")[:, None].expand_as(tid)[valid]
            col = columns[valid]
            expected = expected.to(dtype).float()
            meta = pairs[valid] >> 16
            score = ((expected[row, col] + 12.) / 2.5).clamp(0, 11).int()
            recent = (bias[RECENT + meta * 8 + cells[row] // 25]
                      + bias[RECENT_SCORE + meta * 12 + score] + bias[RECENT_TOK + tid[valid]])
            expected[row, col] += recent
            objective = objective + (recent * dy.float()[row, col] * scale).sum()
            grad, = torch.autograd.grad(objective, bias)
            groups = shift_logits(logits, ids, cells, bias.detach(), pos)
            actual = shift_grad(dy, ids, groups, pos, scale, len(bias))
            torch.testing.assert_close(logits.float(), expected.to(dtype).float(), rtol=0, atol=0)
            torch.testing.assert_close(actual, grad, rtol=1e-5, atol=2e-6)


class RecipeConfigTest(unittest.TestCase):
    @staticmethod
    def load(**env):
        # Keep the imports used by other tests on their original configuration.
        import os
        import runpy
        from unittest.mock import patch
        from track_1_short import config

        with patch.dict(os.environ, env, clear=True):
            return runpy.run_path(config.__file__)

    def test_default_schedule_and_mean_are_unchanged(self):
        for env in ({}, {"INFGRAM_EMB": "1", "INFGRAM_RECIPE": "mean"}):
            config = self.load(**env)
            args = config["Hyperparameters"]()
            self.assertFalse(config["USE_HINTS"])
            self.assertEqual(config["MODEL_DIM"], 768)
            self.assertEqual([s.batch_size // 16384 for s in config["TRAINING_STAGES"]], [8, 16, 24, 20, 8])
            total = args.num_scheduled_iterations + config["SCHEDULE_GROWTH_STEPS"] + args.num_extension_iterations
            self.assertEqual(total, 1194)

    def test_hint_default_schedule(self):
        config = self.load(INFGRAM_EMB="1", INFGRAM_RECIPE="hints")
        args = config["Hyperparameters"]()
        self.assertEqual(args.num_scheduled_iterations + args.num_extension_iterations, 590)
        self.assertEqual([stage.batch_size for stage in config["TRAINING_STAGES"]], [131072] * 5)

    def test_100b_hint_default_schedule(self):
        config = self.load(INFGRAM_EMB="1", INFGRAM_RECIPE="hints100b")
        args = config["Hyperparameters"]()
        self.assertTrue(config["USE_HINTS"])
        self.assertTrue(config["HINTS_100B"])
        self.assertEqual(config["MODEL_DIM"], 256)
        self.assertEqual(config["SCHEDULE_GROWTH_STEPS"], 0)
        self.assertEqual((args.num_scheduled_iterations, args.num_extension_iterations), (46, 4))
        self.assertEqual(args.val_tokens, 10485760)
        for stage in config["TRAINING_STAGES"]:
            self.assertEqual(stage.batch_size, 131072)
            self.assertEqual(stage.lr_mul, 1.0)
            self.assertEqual(stage.prefix_weights, (0.0,))

    def test_hint_recipe_and_step_override(self):
        config = self.load(INFGRAM_EMB="1", INFGRAM_RECIPE="hints", NUM_SCHEDULED_ITERATIONS="720", TRAIN_SEED="0")
        args = config["Hyperparameters"]()
        self.assertTrue(config["USE_HINTS"])
        self.assertEqual(config["MODEL_DIM"], 512)
        self.assertEqual(config["SCHEDULE_GROWTH_STEPS"], 0)
        self.assertEqual(args.num_scheduled_iterations, 720)
        self.assertEqual(args.train_seed, 0)
        self.assertEqual(args.val_tokens, 10485760)
        self.assertEqual(len(config["TRAINING_STAGES"]), 5)
        with self.assertRaisesRegex(ValueError, "INFGRAM_RECIPE"):
            self.load(INFGRAM_RECIPE="unknown")
