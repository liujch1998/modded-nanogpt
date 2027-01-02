"""Copy retrieval IDs ahead of use and fill spare lookup capacity with validation work.

The main thread owns all dataset staging slots and all collectives. Training has an ordered
copy queue. A separate reader drives the same validation loader using CPU tensors, submitting
at most a few segment jobs at a time to the shared lookup pool. Waiting for a validation
result never blocks the training copy queue. Track 2 also compacts secondary votes on the copy stream.
"""
from collections import deque
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import torch

from track_1_short.config import HINT_COLUMNS, L2P50
from track_1_short.infgram import PendingLookup
from track_1_short.infgram_pool import NativePool, Request


class PendingIDs(Protocol):
    def result(self) -> torch.Tensor: ...


class _LimitedPool:
    """Limit the number of validation jobs outstanding, queued plus running."""

    def __init__(self, pool: ThreadPoolExecutor, limit: int):
        self.pool = pool
        self.slots = threading.BoundedSemaphore(limit)

    def submit(self, func, *args):
        self.slots.acquire()
        try:
            job = self.pool.submit(func, *args)
        except BaseException:
            self.slots.release()
            raise
        job.add_done_callback(lambda _: self.slots.release())
        return job


@dataclass(slots=True)
class _Uploaded:
    ids: torch.Tensor
    ready: torch.cuda.Event

    def result(self):
        stream = torch.cuda.current_stream(self.ids.device)
        stream.wait_event(self.ready)
        # Keep the allocation alive through the consumer's last read on a different stream.
        self.ids.record_stream(stream)
        return self.ids


@dataclass(slots=True)
class _Queued:
    job: Future

    def result(self):
        return self.job.result().result()


class InfgramTransfers:
    def __init__(self, device: torch.device, workers: ThreadPoolExecutor | NativePool, threads: int,
                 validation_depth: int = 1):
        self.validation_depth = validation_depth
        self.stream = torch.cuda.Stream(device=device)
        # Long reference batches can take tens of milliseconds to upload.
        # Let the much smaller training batches get ahead of them.
        self.training_stream = torch.cuda.Stream(device=device, priority=-1) if L2P50 else self.stream
        self.votes = None
        if isinstance(workers, NativePool) and workers.raw_votes:
            from track_1_short.perf.kernels.infgram_votes import VoteCounter
            self.votes = VoteCounter()
            with torch.cuda.stream(self.stream):
                self.votes(torch.full((1, workers.columns), -1, device=device, dtype=torch.int32))
                # Prime the upload stream's allocator with empty memory for the
                # pending validation IDs, the raw votes and the training queue.
                workspace = torch.empty(1536 << 20, dtype=torch.uint8, device=device)
                del workspace
        # Native workers manage their own priority queue. Limit the fallback
        # executor's outstanding validation work before it enters the FIFO.
        self.validation_pool = (workers if isinstance(workers, NativePool) else
                                _LimitedPool(workers, min(2, max(1, threads // 4))))
        # Neither thread runs searches. They wait for the CPU pool, then enqueue copies.
        self.copier = ThreadPoolExecutor(1, thread_name_prefix="infgram_h2d",
                                         initializer=torch.cuda.set_device, initargs=(device,))
        self.reader = ThreadPoolExecutor(1, thread_name_prefix="infgram_val",
                                         initializer=torch.cuda.set_device, initargs=(device,))

    def close(self):
        self.reader.shutdown()
        self.copier.shutdown()

    def _copy(self, pending: PendingLookup | Request) -> _Uploaded:
        host = pending.result()
        long_batch = L2P50 and host.ndim == 2 and host.shape[1] > HINT_COLUMNS
        stream = self.stream if long_batch else self.training_stream
        with torch.cuda.stream(stream):
            if long_batch:
                ids = torch.empty_like(host, device=stream.device)
                # The copy engine can switch between streams at chunk boundaries.
                for i in range(0, len(host), 2048):
                    ids[i:i+2048].copy_(host[i:i+2048], non_blocking=True)
            else:
                ids = host.to(stream.device, non_blocking=True)
            if self.votes is not None:
                ids = self.votes(ids)
            return _Uploaded(ids, stream.record_event())

    def submit(self, pending: PendingLookup | Request) -> _Queued:
        return _Queued(self.copier.submit(self._copy, pending))

    def _prepare(self, val_loader, steps: int):
        # No shared pinned staging ring on this thread. The main thread uploads the
        # ordinary batch tensors once training is done, before the validation pulls.
        loader = val_loader(staging=None, pool=self.validation_pool)
        # Keep multiple requests in flight. At the end of one request the
        # workers can start the next while this thread enqueues the transfer.
        pending = deque()
        batches = []
        for i in range(steps):
            pending.append(next(loader))
            while pending and (len(pending) >= self.validation_depth or i + 1 == steps):
                batch = pending.popleft()
                batches.append(batch._replace(infgram_pending=self._copy(batch.infgram_pending)))
        return batches

    def prefetch_validation(self, val_loader, steps: int) -> Future:
        return self.reader.submit(self._prepare, val_loader, steps)
