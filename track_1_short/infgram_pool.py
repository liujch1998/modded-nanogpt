"""Lifetime and ownership of the C++ workers shared by train and validation."""
import ctypes
import threading

import torch

from track_1_short.config import L2P50, TRACK2


class Request:
    """An outstanding native request owns its input and pinned output until completion."""

    def __init__(self, pool, inputs, result):
        self.pool, self.inputs, self.output = pool, inputs, result
        self.lock = threading.Lock()
        self.ticket = None
        self.status = 0

    def result(self):
        with self.lock:
            if self.ticket is not None:
                self.status = self.pool.lib.wait_for_request(self.pool.ptr, self.ticket)
                self.ticket = self.inputs = None
                with self.pool.lock:
                    self.pool.live.remove(self)
            if self.status == 2:
                raise RuntimeError("Infgram worker failed")
            self.pool.engine._check(self.status)
        return self.output


class NativePool:
    """A single context-managed set of workers for a preloaded index."""

    def __init__(self, engine, *, reserved=None, spare=None, raw_votes=False):
        if raw_votes and not (TRACK2 and not L2P50 and engine.match_info and engine.support == 20):
            raise ValueError("Raw votes require the Track 2 hint layout")
        self.raw_votes = raw_votes
        self.columns = 28 + 160 + 32 if raw_votes else engine.columns
        if reserved is None:
            reserved = min(3, engine.threads // 8)
        if spare is None:
            spare = min(engine.threads, max(6, reserved))
        if not 0 <= reserved <= spare <= engine.threads or spare < 1:
            raise ValueError("Expected 0 <= reserved <= spare <= threads and spare >= 1")
        self.engine, self.lib = engine, engine.library
        self.live = set()
        self.lock = threading.Lock()
        self.closed = False
        ptr, i = ctypes.c_void_p, ctypes.c_int
        self.lib.create_pool.argtypes = [ptr, ptr, ctypes.c_int64, i, i, i, i, i, i, i, ptr, ptr, ptr, ptr, i, i]
        self.lib.create_pool.restype = ptr
        self.lib.enqueue.argtypes = [ptr, ptr, ptr, i, i, i, ptr]
        self.lib.enqueue.restype = ptr
        self.lib.wait_for_request.argtypes = [ptr, ptr]
        self.lib.wait_for_request.restype = i
        self.lib.close_pool.argtypes = [ptr]
        self.lib.close_pool.restype = None
        self.ptr = self.lib.create_pool(
            engine.tokens.ctypes.data, engine.table.ctypes.data, engine.tokens.size, engine.width,
            engine.support, engine.min_count, engine.threads, reserved, spare, engine.match_info,
            engine.directory_ptr, engine.links_ptr, engine.minima_ptr, engine.inverse_ptr, engine.inverse_width, raw_votes,
        )
        if not self.ptr:
            raise RuntimeError("Could not start infgram lookup workers")

    def __enter__(self):
        return self

    def submit_batch(self, ids, bounds, output, method, validation):
        width = self.engine.eval_columns if L2P50 and validation else self.columns
        if (output.shape != (len(ids), width) or output.dtype != torch.int32
                or not output.is_contiguous() or output.device.type != "cpu"):
            raise ValueError("Invalid native lookup output buffer")
        job = Request(self, ids, output)
        with self.lock:
            if self.closed:
                raise RuntimeError("Infgram pool closed")
            # A discarded PendingLookup must not release a buffer while a
            # worker still owns a segment. Shutdown also drains abandoned jobs.
            self.live.add(job)
            try:
                job.ticket = self.lib.enqueue(self.ptr, ids.ctypes.data, bounds.ctypes.data, len(bounds) - 1,
                                              method, int(validation), output.data_ptr())
                if not job.ticket:
                    raise MemoryError("Could not queue infgram request")
            except BaseException:
                self.live.remove(job)
                raise
        return job

    def __exit__(self, exc_type, exc, tb):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            pending = list(self.live)
        error = None
        try:
            for request in pending:
                try:
                    request.result()
                except Exception as e:
                    if error is None:
                        error = e
        finally:
            self.lib.close_pool(self.ptr)
            self.ptr = None
        if error is not None and exc_type is None:
            raise error
