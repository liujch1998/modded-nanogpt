"""Run with python -m unittest discover -s tests -p test_infgram.py."""
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from track_1_short import data
from track_1_short.config import HINT_COLUMNS, L2P50, RECENT_BASE, TRACK2, TRACK2_EAGER
from track_1_short.infgram import Infgram, NativePool


class InfgramTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        # Two documents: [1, 2, 3] and [4, 2, 5]. The reversed suffix
        # index stores little-endian byte offsets, with 65535 at each end.
        data = np.array([65535, 3, 2, 1, 65535, 5, 2, 4], dtype="<u2").tobytes()
        ranks = sorted(range(0, len(data), 2), key=lambda i: data[i:])
        (self.path / "tokenized").write_bytes(data)
        (self.path / "table").write_bytes(b"".join(i.to_bytes(5, "little") for i in ranks))

    def test_shared_links(self):
        from track_1_short.infgram_links import LinkBuilder
        engine = Infgram(self.path, threads=3, match_info=True)
        tokens = [1, 2, 4, 2, 3, 4, 2, 4, 1, 2]
        bounds = [0, 2, 4, 4, 10]
        reference = engine(tokens, bounds, training=True)
        builder = LinkBuilder(engine, 0, 1)
        self.addCleanup(builder.close)
        builder.publish()
        self.assertFalse(engine._links.flags.writeable)
        self.assertEqual(engine._links.size, 3 * len(engine.tokens))
        torch.testing.assert_close(engine(tokens, bounds, training=True), reference)
        with ThreadPoolExecutor(1) as pool:
            torch.testing.assert_close(engine.submit(pool, tokens, bounds, training=True).result(), reference)
        with NativePool(engine) as pool:
            torch.testing.assert_close(engine.submit(pool, tokens, bounds, training=True).result(), reference)

    def test_links_reused_only_after_complete_build(self):
        from track_1_short.infgram_links import LinkBuilder
        directory = self.path / "cache"

        def launch():
            engine = Infgram(self.path, threads=2, match_info=True)
            job = LinkBuilder(engine, 0, 1, preload=True, cache_dir=directory)
            self.addCleanup(job.close)
            return engine, job

        engine, job = launch()
        self.assertFalse(job.reused)
        job.future.result()
        self.assertFalse(job.cache.exists())
        job.publish()
        self.assertEqual(job.cache.stat().st_size, job.nbytes)
        inputs = [1, 2, 3, 4, 2]
        reference = engine(inputs, [0, len(inputs)], training=False)

        other, reuse = launch()
        self.assertTrue(reuse.reused)
        reuse.publish()
        self.assertGreater(reuse.preload_time, 0)
        self.assertFalse(other._links.flags.writeable)
        torch.testing.assert_close(other(inputs, [0, len(inputs)], training=False), reference)

        # A replaced index file of the same size must invalidate the cache.
        table = self.path / "table"
        replacement = self.path / "replacement"
        replacement.write_bytes(table.read_bytes())
        replacement.replace(table)
        _, fresh = launch()
        self.assertFalse(fresh.reused)
        self.assertNotEqual(fresh.cache, reuse.cache)

    def test_links_cache_rejects_truncated_file(self):
        from track_1_short.infgram_links import LinkBuilder, _cache_file
        engine = Infgram(self.path)
        path = _cache_file(engine, self.path)
        path.write_bytes(b"incomplete")
        job = LinkBuilder(engine, 0, 1, cache_dir=self.path)
        self.addCleanup(job.close)
        with self.assertRaisesRegex(ValueError, "cache size"):
            job.publish()

    def test_incremental_unique_matches_and_fallback(self):
        # Unique, continuing suffixes, including low/high byte ordering,
        # a repeated phrase and a disagreement in the middle of a block.
        from track_1_short.infgram_links import LinkBuilder
        rng = np.random.default_rng(153)
        doc = rng.integers(0, 1000, size=130, dtype="<u2")
        a = np.concatenate([[65535], doc, doc[:48], doc[::-1], doc[::2], [65535]]).astype("<u2")
        raw = a.tobytes()
        ranks = sorted(range(0, len(raw), 2), key=lambda i: raw[i:])
        (self.path / "tokenized").write_bytes(raw)
        (self.path / "table").write_bytes(b"".join(i.to_bytes(5, "little") for i in ranks))
        engine = Infgram(self.path, match_info=True, threads=2)
        seq = doc[::-1].astype(np.int32)
        baseline = engine(seq, [0, len(seq)], training=False)
        edited = seq.copy()
        edited[33] = 50111
        expected = engine(edited, [0, len(seq)], training=False)
        self.assertTrue(torch.equal(baseline[:33], expected[:33]))
        engine.build_directory()
        builder = LinkBuilder(engine, 0, 1)
        self.addCleanup(builder.close)
        builder.publish()
        self.assertFalse(engine._inverse.flags.writeable)
        with NativePool(engine) as pool:
            for x, reference in [(seq, baseline), (edited, expected)]:
                result = engine.submit(pool, x, [0, len(x)], training=True).result()
                torch.testing.assert_close(result, reference[:, :HINT_COLUMNS])
        # The packed inverse stores the same low bits, including when
        # separate rank ranges build disjoint entries in one buffer.
        packed = np.zeros(3 * len(a), dtype=np.uint8)
        links = np.empty_like(engine._links)
        middle = len(a) // 2
        engine.build_links(links, 0, middle, packed)
        engine.build_links(links, middle, len(a), packed)
        np.testing.assert_array_equal(packed.reshape(-1, 3), engine._inverse.view("u1").reshape(-1, 4)[:, :3])
        engine.use_links(links, engine._minima, packed)
        with NativePool(engine) as pool:
            for x, reference in [(seq, baseline), (edited, expected)]:
                result = engine.submit(pool, x, [0, len(x)], training=False).result()
                torch.testing.assert_close(result, reference)
        with self.assertRaises(ValueError):
            engine.use_links(links, engine._minima, packed[:-1])
        engine.use_links(links, engine._minima, np.full_like(packed, 255))
        torch.testing.assert_close(engine(seq, [0, len(seq)], training=True), baseline[:, :HINT_COLUMNS])
        # Out-of-range suggestions must resume normal suffix search.
        wrong = np.full(len(a), 2**32 - 1, dtype=np.uint32)
        engine.use_links(engine._links, engine._minima, wrong)
        torch.testing.assert_close(engine(seq, [0, len(seq)], training=True), baseline[:, :HINT_COLUMNS])

    def test_handles_equal_capped_links(self):
        tokens = np.array([65535] + [2] * 165 + [1, 2, 3, 4, 5], dtype="<u2")
        src = tokens.tobytes()
        (self.path / "tokenized").write_bytes(src)
        ranks = sorted(range(0, len(src), 2), key=lambda x: src[x:])
        (self.path / "table").write_bytes(b"".join(x.to_bytes(5, "little") for x in ranks))
        engine = Infgram(self.path, threads=2, match_info=True)
        engine.build_directory()
        data = [2] * 180
        expected = engine(data, [0, 180], training=True)
        links = np.empty(3 * tokens.size, dtype=np.uint8)
        engine.build_links(links, 0, 70)
        engine.build_links(links, 70, tokens.size)
        self.assertEqual(max(links[2::3]), 64)
        engine.use_links(links)
        torch.testing.assert_close(engine(data, [0, 180], training=True), expected)

    def test_invalid_link_inputs(self):
        table = (self.path / "table").read_bytes()
        (self.path / "table").write_bytes(table[5:10] + table[:5] + table[10:])
        engine = Infgram(self.path, threads=2)
        links = np.empty(3 * engine.tokens.size, dtype=np.uint8)
        with self.assertRaises(ValueError):
            engine.build_links(links[1:], 0, engine.tokens.size)
        with self.assertRaises(ValueError):
            engine.use_links(links[::2])
        with self.assertRaisesRegex(ValueError, "sorted"):
            engine.build_links(links, 0, engine.tokens.size)

    def test_more_than_twenty_distinct_continuations(self):
        # Exactly one long match with continuation 200. All 32 two-token
        # matches remaining after method 5 must occur in the expanded sample.
        examples = [[65535, 200, 2, 1, 7]]
        examples.extend([65535, 201 + t, 2, 1, 8 + t] for t in range(32))
        raw = np.asarray(examples, dtype="<u2").tobytes()
        ranks = sorted(range(0, len(raw), 2), key=lambda p: raw[p:])
        (self.path / "tokenized").write_bytes(raw)
        (self.path / "table").write_bytes(b"".join(p.to_bytes(5, "little") for p in ranks))
        engine = Infgram(self.path, match_info=True, threads=2)
        x = [7, 1, 2, 7, 1, 2]
        y = engine(x, [0, 3, 6], training=True)
        if L2P50:
            # L2p50 samples fewer secondary votes during training.
            train = y
            y = engine(x, [0, 3, 6], training=False)[:, :HINT_COLUMNS]
            torch.testing.assert_close(y[:, :28], train[:, :28])
            secondary = train[2, 28:RECENT_BASE]
            observed = secondary[secondary >= 0] & 65535
            self.assertEqual(len(observed),16)
            self.assertEqual(len(set(observed.tolist())),16)
            self.assertTrue(set(observed.tolist()) <= set(range(201,233)))
        self.assertTrue(torch.equal(y[:3], y[3:]))
        main = set(y[2, :20].tolist())
        self.assertEqual(len(main), 20)
        self.assertNotIn(200, main)
        self.assertEqual(y[2, 20], 2 * 33 + 32)
        extra = [v for v in y[2, 28:RECENT_BASE].tolist() if v >= 0]
        self.assertEqual(len(extra), 32)
        self.assertEqual({v & 65535 for v in extra}, set(range(201, 233)))
        for v in extra:
            # Same-order class, length 2, 24-47 alternatives, one vote.
            self.assertEqual(v >> 16, ((24 + 2) * 8 + 3) * 64 + int((v & 65535) in main))
        links = np.empty(engine.tokens.size * 3, dtype=np.uint8)
        engine.build_links(links, 0, engine.tokens.size)
        engine.use_links(links)
        with NativePool(engine) as workers:
            torch.testing.assert_close(engine.submit(workers, x, [0, 3, 6], training=False).result()[:, :HINT_COLUMNS], y)

    def test_neighbors_exclude_primary_interval(self):
        # For 7,1,2 the unique 3-token match would suggest 101. Method 5
        # drops it and samples only 102. Three 1-token matches remain.
        raw = np.asarray([65535, 101, 2, 1, 7, 65535, 102, 2, 1, 9, 65535, 103, 2, 4,
                          65535, 103, 2, 5, 65535, 104, 2, 6], dtype="<u2").tobytes()
        ranks = sorted(range(0, len(raw), 2), key=lambda p: raw[p:])
        (self.path / "tokenized").write_bytes(raw)
        (self.path / "table").write_bytes(b"".join(p.to_bytes(5, "little") for p in ranks))
        engine = Infgram(self.path, match_info=True, threads=2)
        x = [7, 1, 2, 7, 1, 2]
        y = engine(x, [0, 3, 6], training=True)
        self.assertEqual(y.shape, (6, HINT_COLUMNS))
        self.assertTrue(torch.equal(y[:3], y[3:]))
        self.assertEqual(y[2, :21].tolist(), [102] * 20 + [2 * 33 + 1])
        packed = [v for v in y[2, 28:RECENT_BASE].tolist() if v >= 0]
        # Each token is stored once, with one or two votes in the key.
        self.assertEqual(len(packed), 2)
        self.assertEqual({v & 65535: v >> 16 for v in packed}, {103: 1538, 104: 1536})
        self.assertTrue((y[2, 30:RECENT_BASE] == -1).all())

        links = np.empty(engine.tokens.size * 3, dtype=np.uint8)
        engine.build_links(links, 0, engine.tokens.size)
        engine.use_links(links)
        with NativePool(engine) as workers:
            torch.testing.assert_close(engine.submit(workers, x, [0, 3, 6], training=False).result()[:, :HINT_COLUMNS], y)


    def test_recent_tokens_follow_only_the_current_segment_prefix(self):
        engine = Infgram(self.path, match_info=True, threads=2)
        x = [50256, 1, 2, 1, 4, 5, 2, 4]
        result = engine(x, [0, 5, 8], training=True)
        packed = result[:, RECENT_BASE:]
        self.assertTrue((packed[0] == -1).all())
        self.assertEqual((packed[3, :2] & 65535).tolist(), [1, 2])
        # Token 1 appeared twice and is current. Token 2 appeared once,
        # one position back. The tiny index assigns frequency bucket 0.
        self.assertEqual((packed[3, :2] >> 16).tolist(), [8, 1])
        self.assertEqual(packed[5, 0].item(), 5)
        self.assertTrue((packed[5, 1:] == -1).all())
        for end in range(1, 6):
            prefix = engine(x[:end], [0, end], training=False)
            torch.testing.assert_close(prefix[:, :HINT_COLUMNS], result[:end])
        engine.build_directory()
        with NativePool(engine) as workers:
            actual = engine.submit(workers, x, [0, 5, 8], training=False).result()
            torch.testing.assert_close(actual[:, :HINT_COLUMNS], result)

    @unittest.skipUnless(TRACK2, "Track 2 scans fewer secondary neighbors during training")
    def test_neighbor_budget_per_request(self):
        # A long enough prefix with more distinct followers than either
        # budget, so a dropped training flag changes the extra columns.
        data = np.array([[65535, 100 + i, 3, 2, 1] for i in range(240)], dtype="<u2").tobytes()
        ranks = sorted(range(0, len(data), 2), key=lambda i: data[i:])
        (self.path / "tokenized").write_bytes(data)
        (self.path / "table").write_bytes(b"".join(i.to_bytes(5, "little") for i in ranks))
        engine = Infgram(self.path, match_info=True, threads=3)
        x, bounds = [1, 2, 3], [0, 3]
        train, val = [engine(x, bounds, training=t) for t in (True, False)]
        torch.testing.assert_close(train[:, :28], val[:, :28])
        self.assertFalse(torch.equal(train[-1, 28:RECENT_BASE], val[-1, 28:RECENT_BASE]))
        with NativePool(engine) as native, ThreadPoolExecutor(2) as threaded:
            for pool in (native, threaded):
                a, b = [engine.submit(pool, x, bounds, training=t) for t in (True, False)]
                torch.testing.assert_close(b.result(), val)
                torch.testing.assert_close(a.result(), train)

    def test_native_queue(self):
        # Concurrent train and validation submissions share a single segment
        # pool. Accept repeated boundaries, dropped batches and repeated waits.
        for threads in (1, 4):
            engine = Infgram(self.path, method_eval=2, threads=threads, match_info=True)
            engine.build_directory()
            tokens = [1, 2, 3, 4, 2, 4, 2, 5]
            bounds = [0, 3, 3, 5, 8, 8]
            expected = [engine(tokens, bounds, training=train) for train in (False, True)]
            with NativePool(engine, reserved=threads // 2, spare=threads) as pool:
                def submit(i):
                    return engine.submit(pool, tokens, bounds, training=bool(i % 2))

                with ThreadPoolExecutor(2) as callers:
                    handles = list(callers.map(submit, range(64)))
                    for i, handle in reversed(list(enumerate(handles))):
                        if i % 7:
                            torch.testing.assert_close(handle.result(), expected[i % 2])
                    for result in callers.map(lambda _: handles[0].result(), range(5)):
                        torch.testing.assert_close(result, expected[0])
                self.assertEqual(engine.submit(pool, [], [0, 0], training=False).result().numel(), 0)
                with self.assertRaises(ValueError):
                    Infgram(self.path).submit(pool, tokens, bounds, training=True)
            for i in range(0, len(handles), 7):
                torch.testing.assert_close(handles[i].result(), expected[i % 2])
            with self.assertRaises(RuntimeError):
                submit(0)

    def test_native_worker_failure(self):
        (self.path / "table").write_bytes(bytes([255]) * 40)
        engine = Infgram(self.path, threads=2)
        with NativePool(engine) as pool:
            job = engine.submit(pool, [1, 2], [0, 2], training=True)
            for _ in range(2):
                with self.assertRaises(ValueError):
                    job.result()
        with self.assertRaises(ValueError):
            NativePool(engine, reserved=3)

    def test_opt_in_and_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(Infgram.from_env())
            os.environ.update(INFGRAM_EMB="1", INFGRAM_INDEX=str(self.path))
            cached = 13 if L2P50 else (10 if TRACK2 else 24)
            expected = 16 if TRACK2_EAGER else cached
            self.assertEqual(Infgram.from_env().threads, expected)
            os.environ["INFGRAM_LINK_CACHE"] = str(self.path)
            self.assertEqual(Infgram.from_env().threads, cached)
            os.environ["INFGRAM_THREADS"] = "2"
            engine = Infgram.from_env()
            self.assertEqual(engine.threads, 2)
            for training in (False, True):
                ids = engine([1, 2, 4, 2], [0, 2, 4, 4], training=training)
                self.assertEqual(ids.shape, (4, 20))
                self.assertTrue((ids[1] == 5).all())
                self.assertTrue((ids[3] == 3).all())

    def test_longest_first_preserves_packed_offsets(self):
        engine = Infgram(self.path, method_eval=2, threads=3)
        segments = [[1], [4, 2], [1, 2, 3, 4, 2], [1, 2]]
        packed = [token for segment in segments for token in segment]
        bounds = [0, 1, 3, 8, 10, 10, 10]  # equal lengths and empty padding
        for training in (True, False):
            expected = torch.cat([engine(seq, [0, len(seq)], training=training) for seq in segments])
            actual = engine(packed, bounds, training=training)
            self.assertTrue(torch.equal(actual, expected))

    def test_method_and_segment_boundaries(self):
        engine = Infgram(self.path, method_eval=2)
        ids = [1, 2, 4]
        train = engine(ids, [0, 3], training=True)
        evaluation = engine(ids, [0, 3], training=False)
        self.assertEqual(evaluation[1].tolist(), [3] * 10 + [5] * 10)
        split = engine(ids, [0, 1, 3], training=True)
        self.assertTrue(torch.equal(split[1], evaluation[1]))
        self.assertTrue(torch.equal(train[:2], engine(ids[:2], [0, 2], training=True)))

    def test_eos_and_invalid_inputs(self):
        engine = Infgram(self.path, min_count=1)
        self.assertTrue((engine([3], [0, 1], training=True) == 50256).all())
        with self.assertRaises(ValueError):
            engine([1, 2], [0, 3, 2], training=True)
        with self.assertRaises(ValueError):
            Infgram(self.path, method_eval=99)

    def loader(self, engine, pool, training):
        # Use the real packed loader with a small in-memory shard and CPU staging.
        self.enterContext(patch.object(data.dist, "get_rank", return_value=0))
        self.enterContext(patch.object(data, "cu_seqlens_rows", return_value=4))
        self.enterContext(patch.object(data.dist, "get_world_size", return_value=1))
        tokens = torch.tensor([1, 2, 4, 2, 1, 2, 4, 2, 1, 2], dtype=torch.uint16)
        self.enterContext(patch.object(data, "_load_data_shard", return_value=tokens))
        staging = SimpleNamespace(upload=lambda *args: args)
        return data.distributed_data_generator(str(self.path / "tokenized"), 2, -1, staging,
                                               align_to_bos=False, infgram=engine,
                                               training=training, infgram_pool=pool)

    def test_async_lookahead(self):
        engine = Infgram(self.path, method_eval=2)
        started, release = Event(), Event()

        segment = engine._segment

        def blocked_lookup(*args, **kwargs):
            started.set()
            if not release.wait(5):
                raise TimeoutError("loader blocked on an early peek")
            return segment(*args, **kwargs)

        def lookup(step):
            return SimpleNamespace(batch_size=2 if step == 0 else 4, train_max_seq_len=-1), None

        with ThreadPoolExecutor(max_workers=1) as pool:
            engine._segment = blocked_lookup
            loader = self.loader(engine, pool, training=True)
            batches = data.ScheduledBatches(loader, SimpleNamespace(lookup=lookup), [0, 19])
            try:
                second = batches.peek(19)
                self.assertTrue(started.wait(5))
                self.assertFalse(second.infgram_pending.jobs[0].done())
                self.assertIs(second, batches.peek(19))
            finally:
                release.set()
            for step in (0, 19):
                batch = batches.take(step).resolve_infgram()
                expected = engine(batch.inputs, batch.cum_seqlens, training=True)
                self.assertTrue(torch.equal(batch.infgram_ids, expected))
                self.assertIs(batch.resolve_infgram(), batch)

    def test_async_validation_and_worker_errors(self):
        engine = Infgram(self.path, method_eval=2)
        sync = next(self.loader(engine, None, training=False))
        with ThreadPoolExecutor(max_workers=1) as pool:
            batch = next(self.loader(engine, pool, training=False)).resolve_infgram()
            self.assertTrue(torch.equal(batch.infgram_ids, sync.infgram_ids))

            def failure(*args, **kwargs):
                raise ValueError("bad index")

            engine._segment = failure
            pending = next(self.loader(engine, pool, training=False))
            with self.assertRaisesRegex(ValueError, "bad index"):
                pending.resolve_infgram()

    def test_preload_both_files_and_partial_pages(self):
        # Exercise multiple pages and a non-page-aligned tail without touching the real index.
        for name in ("tokenized", "table"):
            path = self.path / name
            path.write_bytes(path.read_bytes() * 1025)
        engine = Infgram(self.path)
        expected = sum((self.path / name).stat().st_size for name in ("tokenized", "table"))
        self.assertEqual(engine.preload(), expected)
        self.assertEqual(engine.preload(), expected)
        with patch.object(engine.library, "resident_pages", return_value=0):
            with self.assertRaisesRegex(MemoryError, "pages resident"):
                engine.preload()

    def test_worker_crosses_batch_boundary(self):
        engine = Infgram(self.path, threads=2)
        started, release = Event(), Event()
        segment = engine._segment

        def block_longest(ids, output, method, begin, end, training):
            if end - begin == 4:
                started.set()
                if not release.wait(5):
                    raise TimeoutError("next batch did not start")
            segment(ids, output, method, begin, end, training)

        engine._segment = block_longest
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                b = engine.submit(pool, [1, 2, 1, 2, 4, 2], [0, 2, 6, 6], training=True)
                self.assertTrue(started.wait(2))
                c = engine.submit(pool, [4, 2], [0, 2], training=True)
                c.jobs[0].result(timeout=2)
                self.assertFalse(b.jobs[0].done())
                self.assertTrue(b.jobs[1].done())
            finally:
                release.set()
            self.assertTrue(torch.equal(c.result(), engine([4, 2], [0, 2], training=True)))
            self.assertTrue(torch.equal(b.result(), engine([1, 2, 1, 2, 4, 2], [0, 2, 6, 6], training=True)))

    def test_forward_queues_two_more_batches_then_drains(self):
        engine = Infgram(self.path, threads=2)
        stage = SimpleNamespace(batch_size=2, train_max_seq_len=-1)
        schedule = SimpleNamespace(lookup=lambda step: (stage, None))
        steps = [0, 4, 12, 30]
        with ThreadPoolExecutor(max_workers=2) as pool:
            batches = data.ScheduledBatches(self.loader(engine, pool, training=True), schedule, steps)
            for i, step in enumerate(steps):
                batch = batches.for_forward(step)
                self.assertEqual(list(batches.ahead), steps[i:i+3])
                self.assertTrue(torch.equal(batch.infgram_ids, engine(batch.inputs, batch.cum_seqlens, training=True)))
                batches.take(step)
            self.assertFalse(batches.ahead)

    def test_interleaved_search_against_exhaustive_suffix_matches(self):
        # Repeated prefixes, little-endian ordering, an absent ID, ties at the
        # threshold, and segment lengths on either side of the eight-lane tail.
        rng = np.random.default_rng(713)
        alphabet = [1, 2, 256, 257, 50256]
        corpus = np.array([65535, *rng.choice(alphabet, 57), 65535, 1, 2, 1, 2], dtype="<u2")
        raw = corpus.tobytes()
        ranks = sorted(range(len(corpus)), key=lambda i: raw[2*i:])
        (self.path / "tokenized").write_bytes(raw)
        (self.path / "table").write_bytes(b"".join((2*i).to_bytes(5, "little") for i in ranks))
        segments = [rng.choice(alphabet + [999], n).tolist() for n in (1, 7, 8, 9, 17)]
        segments.append(corpus[1:27].tolist()[::-1])
        bounds = np.cumsum([0, *map(len, segments), 0])

        def reference(method, minimum):
            rows = []
            for seq in segments:
                for end in range(1, len(seq) + 1):
                    query = np.asarray(seq[:end][::-1], dtype="<u2").tobytes()
                    for size in range(len(query), -1, -2):
                        hits = [i for i in ranks if raw.startswith(query[:size], 2*i)]
                        if len(hits) >= minimum:
                            break
                    if method == 5 and size < len(query):
                        hits = [i for i in hits if not raw.startswith(query[:size+2], 2*i)]
                    n = len(hits)
                    picked = [hits[(n*k + n//2)//support] for k in range(support)]
                    pred = [50256 if not i or corpus[i-1] == 65535 else int(corpus[i-1]) for i in picked]
                    rows.append(pred + [min(size // 2, 64) * 33 + min(n, 32)])
            return torch.tensor(rows, dtype=torch.int32)

        for support in (7, 20):
            for minimum in (1, 2, 4, len(corpus)):
                engine = Infgram(self.path, method_eval=2, min_count=minimum, support=support, threads=2)
                for method in (2, 5):
                    actual = engine(sum(segments, []), bounds, training=method == 5)
                    expected = reference(method, minimum)
                    self.assertTrue(torch.equal(actual, expected[:, :support]), (minimum, method))
                    extra = Infgram(self.path, method_eval=2, min_count=minimum, support=support,
                                    threads=2, match_info=True)
                    self.assertTrue(torch.equal(extra(sum(segments, []), bounds, training=method == 5)[:, :support + 1], expected))
                    with ThreadPoolExecutor(2) as pool:
                        pending = extra.submit(pool, sum(segments, []), bounds, training=method == 5)
                        self.assertTrue(torch.equal(pending.result()[:, :support + 1], expected))

    def test_repeats_do_not_cross_segment_boundaries_or_read_a_future_token(self):
        engine = Infgram(self.path, match_info=True)
        ids = [1, 2, 3, 1, 2, 4, 1, 2, 2, 5]
        full = engine(ids, [0, len(ids)], training=True)
        self.assertEqual(full[7, 21:28].tolist(), [4, 3, 0, 0, 2, 2, 3])
        # The very next token is another 2. Overlapping occurrences are legal.
        self.assertEqual(full[8, 21:28].tolist(), [2, 4, 3, 0, 1, 3, 1])
        for n in range(1, len(ids)):
            prefix = engine(ids[:n], [0, n], training=False)
            self.assertTrue(torch.equal(prefix[:, :HINT_COLUMNS], full[:n]))
        separate = engine(ids, [0, 6, len(ids)], training=True)
        self.assertTrue(torch.equal(separate[6:], engine(ids[6:], [0, 4], training=False)[:, :HINT_COLUMNS]))
        self.assertFalse(separate[7, 21:28].any())

    def test_directory_preserves_boundaries_and_is_per_index(self):
        # Exercise partial and full blocks, short suffixes ending in zero,
        # many equal 16-byte keys, and queries beyond both ends of the table.
        rng = np.random.default_rng(33)
        alphabet = [0, 1, 255, 256, 257, 42000]
        examples = []
        for size in (2048, 2603):
            path = self.path / str(size)
            path.mkdir()
            tokens = np.concatenate(([65535], rng.choice(alphabet, size - 1131),
                                     np.tile([0, 1], 560), np.zeros(10))).astype("<u2")
            raw = tokens.tobytes()
            ranks = sorted(range(size), key=lambda i: raw[2 * i:])
            (path / "tokenized").write_bytes(raw)
            (path / "table").write_bytes(b"".join((2*i).to_bytes(5, "little") for i in ranks))
            pieces = [[0] * 58, [50256] * 27, [0, 1] * 55, tokens[1:115].tolist()[::-1],
                      rng.choice(alphabet + [50256], 91).tolist()]
            seq = sum(pieces, [])
            bounds = np.cumsum([0, *map(len, pieces)])
            engine = Infgram(path, method_eval=2, threads=2, match_info=True)
            expected = [engine(seq, bounds, training=train) for train in (False, True)]
            self.assertGreater(engine.build_directory(), 0)
            # Each complete 512-suffix block contributes its last token.
            sampled = tokens[ranks[511::512]]
            counts = np.bincount(sampled, minlength=65536)[:50304]
            np.testing.assert_allclose(engine.token_frequencies(50304), counts * 512 / size)
            old_storage = engine._directory
            engine.build_directory()
            self.assertIs(old_storage, engine._directory)
            examples.append((engine, seq, bounds, expected))

        with ThreadPoolExecutor(2) as workers:
            for engine, seq, bounds, expected in examples:
                for train in (False, True):
                    direct = engine(seq, bounds, training=train)
                    queued = engine.submit(workers, seq, bounds, training=train).result()
                    self.assertTrue(torch.equal(direct, expected[train]))
                    self.assertTrue(torch.equal(queued, expected[train]))
                    # Changing later tokens cannot change earlier hints.
                    changed = seq[:16] + [32] * (len(seq) - 16)
                    other = engine(changed, bounds, training=train)
                    self.assertTrue(torch.equal(direct[:16], other[:16]))

    def test_short_hint_initialization_preserves_graph_addresses(self):
        from track_1_short.model.infgram_hints import InfgramHints
        from track_1_short.perf.kernels.infgram_bias import BIAS_ROWS, NEIGHBOR_TOK

        hints = InfgramHints(256, 50304)
        before = hints.bias.data_ptr()
        frequency = np.zeros(50304)
        frequency[1:3] = [1e-4, 0.01]
        hints.initialize_bias(frequency)
        self.assertEqual(hints.bias.data_ptr(), before)
        self.assertTrue(hints.bias.requires_grad)
        self.assertTrue(torch.isfinite(hints.bias).all())
        self.assertGreater(hints.bias[19], hints.bias[0])
        for start in (BIAS_ROWS, NEIGHBOR_TOK):
            rare, neutral, common = hints.bias[start:start+3]
            self.assertGreater(rare, 0)
            self.assertEqual(neutral, 0)
            self.assertLess(common, 0)

    def test_mapped_shard_header_and_truncation(self):
        file = self.path / "shard.bin"
        tokens = np.asarray([50256, 1, 256, 257, 2, 50256, 7], dtype="<u2")
        header = np.zeros(256, dtype="<i4")
        header[:3] = (20240520, 1, len(tokens))
        file.write_bytes(header.tobytes() + tokens.tobytes())
        with patch.object(data, "USE_HINTS", True):
            np.testing.assert_array_equal(data._load_data_shard(file).numpy(), tokens)
            file.write_bytes(header.tobytes() + tokens[:-1].tobytes())
            with self.assertRaisesRegex(ValueError, "Truncated"):
                data._load_data_shard(file)

    @patch.object(data, "HINTS_100B", False)
    def test_partial_document_scan_cannot_truncate_a_batch(self):
        release, waiting = Event(), Event()

        def slow_scan(shard):
            release.wait(5)
            shard._full_idx = np.arange(0, 10, 2)
            shard._ready.set()

        tokens = torch.tensor([50256, 1] * 5, dtype=torch.uint16)
        with patch.object(data.Shard, "_scan", slow_scan):
            shard = data.Shard(tokens)
        shard.bos_idx = shard.bos_idx[:2]
        original_wait = shard._ready.wait

        def notify():
            waiting.set()
            return original_wait(5)

        with patch.object(shard._ready, "wait", side_effect=notify), ThreadPoolExecutor(1) as pool:
            future = pool.submit(shard.next_batch, 5, 10)
            try:
                self.assertTrue(waiting.wait(2))
                self.assertFalse(future.done())
            finally:
                release.set()
            self.assertEqual(future.result(3), ([[0, 2, 4]], [[2, 4, 6]]))

    def test_background_read_error_is_propagated(self):
        with patch.object(data, "_load_data_shard", side_effect=ValueError("truncated test file")):
            get_shard = data.Shard.load_async(self.path / "missing")
            with self.assertRaisesRegex(ValueError, "truncated test file"):
                get_shard()

    def test_direct_packing_matches_canonical_mask(self):
        from track_1_short.canonical_mask import build_canonical_mask
        # All byte values and several overlapping merge trajectories.
        ranks = {bytes([i]): i for i in range(256)}
        for piece in (b"aa", b"bb", b"aab", b"ab", b"ba", b" a", b" ab", b" aab", b"0a"):
            ranks[piece] = len(ranks)
        engine = Infgram(self.path)
        expected = build_canonical_mask(272, ranks)
        self.assertTrue(expected.any())
        actual = build_canonical_mask(272, ranks, pack=engine.library.pack_canonical_mask)
        np.testing.assert_array_equal(actual, expected)

    def test_validation_jobs_preserve_history_and_long_matches(self):
        # Exercise chunk boundaries, the ordering cap, multiple documents,
        # and a short tail. Use a single unaccelerated call as the oracle.
        from track_1_short.infgram_links import LinkBuilder
        rng = np.random.default_rng(371)
        seq = rng.integers(0, 32, size=3401, dtype=np.int32)
        raw = np.r_[65535, seq[::-1], 65535, seq[750:1792][::-1]].astype("<u2").tobytes()
        ranks = sorted(range(0, len(raw), 2), key=lambda i: raw[i:])
        (self.path / "tokenized").write_bytes(raw)
        (self.path / "table").write_bytes(b"".join(i.to_bytes(5, "little") for i in ranks))
        engine = Infgram(self.path, match_info=True, threads=4)
        ids = np.r_[seq, seq[103:2139]].astype(np.int32)
        edges = [0, len(seq), len(seq), len(ids)]
        expected = engine(ids, edges, training=False)
        engine.build_directory()
        builder = LinkBuilder(engine, 0, 1)
        self.addCleanup(builder.close)
        builder.publish()
        engine.reserve_validation(2, len(ids))
        with NativePool(engine, reserved=1, spare=4) as pool:
            a = engine.submit(pool, ids, edges, training=False)
            edited = ids.copy()
            edited[1031:] = 33
            b = engine.submit(pool, edited, edges, training=False)
            self.assertNotEqual(a.result().data_ptr(), b.result().data_ptr())
            torch.testing.assert_close(a.result(), expected, rtol=0, atol=0)
            torch.testing.assert_close(b.result()[:1031], expected[:1031], rtol=0, atol=0)

    def test_incremental_shard_keeps_original_batch_boundaries(self):
        # Force scans to stop in a document, including one larger than a block.
        tokens = torch.zeros(2 ** 22 + 6000, dtype=torch.uint16)
        for i in [0, 600, 2 ** 21 - 3, 2 ** 22 + 1, 2 ** 22 + 1000, 2 ** 22 + 2000, 2 ** 22 + 4000]:
            tokens[i] = data.BOS_ID

        def batches(incremental):
            with patch.object(data, "HINTS_100B", incremental):
                shard = data.Shard(tokens, world_size=2)
                output = []
                while True:
                    try:
                        output.append(shard.next_batch(895, 896))
                    except StopIteration:
                        break
            return output

        expected = batches(False)
        self.assertGreaterEqual(len(expected), 2)
        self.assertEqual(batches(True), expected)

    def test_very_long_queries_keep_reference_tie_order(self):
        # Simulate a suffix array sorted by a bounded prefix. Two long
        # suffixes stay in file order even though their next bytes are 2, 1.
        prefix = list(range(100, 2699))
        tokens = np.asarray([65535, 5, *prefix, 2, 65535, 7, *prefix, 1], dtype="<u2")
        raw = tokens.tobytes()
        ranks = sorted(range(0, len(raw), 2), key=lambda i: raw[i:i + 5120])
        (self.path / "tokenized").write_bytes(raw)
        (self.path / "table").write_bytes(b"".join(i.to_bytes(5, "little") for i in ranks))
        seq = [1, *prefix[::-1]]
        engine = Infgram(self.path, match_info=True)
        engine.build_directory()
        actual = engine(seq, [0, len(seq)], training=False)
        self.assertEqual(actual[-1, :21].tolist(), [5] * 10 + [7] * 10 + [64 * 33 + 2])
