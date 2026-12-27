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
from track_1_short.infgram import Infgram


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

    def test_opt_in_and_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(Infgram.from_env())
            os.environ.update(INFGRAM_EMB="1", INFGRAM_INDEX=str(self.path))
            self.assertEqual(Infgram.from_env().threads, 24)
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

        def block_longest(ids, output, method, begin, end):
            if end - begin == 4:
                started.set()
                if not release.wait(5):
                    raise TimeoutError("next batch did not start")
            segment(ids, output, method, begin, end)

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
        support = 7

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
                    rows.append([50256 if not i or corpus[i-1] == 65535 else int(corpus[i-1]) for i in picked])
            return torch.tensor(rows, dtype=torch.int32)

        for minimum in (1, 2, 4, len(corpus)):
            engine = Infgram(self.path, method_eval=2, min_count=minimum, support=support, threads=2)
            for method in (2, 5):
                actual = engine(sum(segments, []), bounds, training=method == 5)
                self.assertTrue(torch.equal(actual, reference(method, minimum)), (minimum, method))
