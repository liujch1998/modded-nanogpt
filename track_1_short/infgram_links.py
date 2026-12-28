"""Build a read-only accelerator for the local suffix array during model warmup."""
import fcntl
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch.distributed as dist


class LinkBuilder:
    """Build disjoint ranges in one anonymous shared array, then publish it on all ranks."""

    def __init__(self, engine, rank: int, size: int):
        self.engine = engine
        self.size = size
        # Only index data is needed. The loaders never run on this worker.
        n = engine.tokens.size
        self.rank = rank
        self.link_bytes = n * 3
        self.reverse_bytes = 4 * n
        self.nbytes = self.reverse_bytes + self.link_bytes + n // 30
        where = "/dev/shm"
        with tempfile.NamedTemporaryFile(dir=where) if rank == 0 else nullcontext() as tmp:
            name = [tmp.name if tmp is not None else None]
            if size > 1:
                dist.broadcast_object_list(name, src=0)
            self.file = open(name[0], "r+b")
            if size > 1:
                # Unlink as soon as all local ranks hold a descriptor.
                dist.barrier()

        # Split the sorted suffixes into page-sized work units.
        page = os.sysconf("SC_PAGE_SIZE")
        chunk = ((n + size * page - 1) // (size * page)) * page
        self.start = min(n, rank * chunk)
        self.stop = min(n, self.start + chunk)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="infgram_links")
        self.future = self.pool.submit(self._build)

    def _build(self):
        start = time.perf_counter()
        # Reserve space before touching the mapping. If tmpfs is too small,
        # report an exception instead of faulting during a worker write.
        with self.file as f:
            # The inverse is written by corpus position, so every rank
            # needs the entire region allocated before it starts writing.
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                if os.fstat(f.fileno()).st_size != self.nbytes:
                    os.posix_fallocate(f.fileno(), 0, self.nbytes)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
            storage = np.memmap(f, mode="r+", dtype=np.uint8)
            inverse, links, _ = self._views(storage)
            self.engine.build_links(links, self.start, self.stop, inverse)
        return storage, time.perf_counter() - start

    def _views(self, storage):
        a = self.reverse_bytes
        b = a + self.link_bytes
        return storage[:a].view(np.uint32), storage[a:b], storage[b:]

    def publish(self):
        storage, elapsed = self.future.result()
        inverse, links, minima = self._views(storage)
        if self.size > 1:
            dist.barrier()
        if self.rank == 0:
            self.engine.library.build_minima(links.ctypes.data, self.engine.tokens.size, self.engine.threads,
                                             minima.ctypes.data)
        if self.size > 1:
            dist.barrier()
        self.engine.use_links(links, minima, inverse)
        return elapsed

    def close(self):
        self.pool.shutdown()
