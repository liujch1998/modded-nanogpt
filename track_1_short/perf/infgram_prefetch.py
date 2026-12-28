"""Copy retrieval IDs ahead of use and fill spare lookup capacity with validation work.

The main thread owns all dataset staging slots and all collectives. Training has an ordered
copy queue. A separate reader drives the same validation loader using CPU tensors, submitting
at most a few segment jobs at a time to the shared lookup pool. Waiting for a validation
result never blocks the training copy queue. Only the ID copies use the extra CUDA stream.
"""
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import torch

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
    def __init__(self, device: torch.device, workers: ThreadPoolExecutor | NativePool, threads: int):
        self.stream = torch.cuda.Stream(device=device)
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
        with torch.cuda.stream(self.stream):
            ids = host.to(self.stream.device, non_blocking=True)
            return _Uploaded(ids, self.stream.record_event())

    def submit(self, pending: PendingLookup | Request) -> _Queued:
        return _Queued(self.copier.submit(self._copy, pending))

    def _prepare(self, val_loader, steps: int):
        # No shared pinned staging ring on this thread. The main thread uploads the
        # ordinary batch tensors once training is done, before the validation pulls.
        loader = val_loader(staging=None, pool=self.validation_pool)
        batches = []
        for _ in range(steps):
            batch = next(loader)
            batches.append(batch._replace(infgram_pending=self._copy(batch.infgram_pending)))
        return batches

    def prefetch_validation(self, val_loader, steps: int) -> Future:
        return self.reader.submit(self._prepare, val_loader, steps)
