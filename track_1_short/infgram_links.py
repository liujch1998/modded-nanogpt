"""Build or map a node-local accelerator for the suffix array during GPU warmup."""
import fcntl
import hashlib
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch.distributed as dist


def _cache_file(engine, directory):
    # Each entry belongs to one immutable, local pair of index files. Bump
    # this version if the packed Link, inverse or minima layout changes.
    key = ["links-v1"]
    for mapping in (engine.tokens, engine.table):
        path = Path(mapping.filename).resolve()
        st = path.stat()
        key.append((str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    name = hashlib.sha256(repr(key).encode()).hexdigest()
    return Path(directory).expanduser() / f"links-{name}.bin"


class LinkBuilder:
    """One table per node. No queries, model parameters or dataset loaders are inputs."""

    def __init__(self, engine, rank: int, size: int, *, preload=False, cache_dir=None):
        self.engine, self.rank, self.size = engine, rank, size
        self.preload = preload
        self.preload_time = None
        n = engine.tokens.size
        self.link_bytes = n * 3
        self.reverse_bytes = 4 * n
        self.nbytes = self.reverse_bytes + self.link_bytes + n // 30

        # Rank zero chooses the same file and the same action for every rank.
        # A new cache entry becomes visible only after all writers succeeded.
        self.cache = _cache_file(engine, cache_dir) if cache_dir else None
        self.temp = None
        shared = [None, False]
        if rank == 0:
            if self.cache:
                self.cache.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
            if self.cache and self.cache.is_file():
                shared = [str(self.cache), True]
            else:
                where = self.cache.parent if self.cache else "/dev/shm"
                fd, shared[0] = tempfile.mkstemp(dir=where, prefix=".infgram-")
                os.close(fd)
                self.temp = Path(shared[0])
        if size > 1:
            dist.broadcast_object_list(shared, src=0)
        name, self.reused = shared
        self.file = open(name, "rb" if self.reused else "r+b")
        if size > 1:
            dist.barrier()
        if self.temp and not self.cache:
            # The default entry lasts exactly as long as the mappings.
            self.temp.unlink()
            self.temp = None

        page = os.sysconf("SC_PAGE_SIZE")
        chunk = ((n + size * page - 1) // (size * page)) * page
        self.start = min(n, rank * chunk)
        self.stop = min(n, self.start + chunk)
        self.pool = ThreadPoolExecutor(2, thread_name_prefix="infgram_links")
        self.allocation = None if self.reused else self.pool.submit(self._reserve)
        self.future = self.pool.submit(self._build)

    def _reserve(self):
        # Every rank writes the inverse by corpus position. Reserve the
        # entire region before any writer starts, even on a small tmpfs.
        f = self.file
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            if os.fstat(f.fileno()).st_size != self.nbytes:
                os.posix_fallocate(f.fileno(), 0, self.nbytes)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)

    def _build(self):
        start = time.perf_counter()
        if self.preload:
            self.engine.preload()
            self.engine.build_directory()
            self.preload_time = time.perf_counter() - start
        if self.allocation is not None:
            self.allocation.result()
        if os.fstat(self.file.fileno()).st_size != self.nbytes:
            raise ValueError(f"Incorrect infgram link cache size: {self.file.name}")
        storage = np.memmap(self.file, mode="r" if self.reused else "r+", dtype=np.uint8)
        if self.reused:
            self.engine.populate(storage)
        else:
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
        if not self.reused:
            if self.size > 1:
                dist.barrier()
            if self.rank == 0:
                self.engine.library.build_minima(links.ctypes.data, self.engine.tokens.size, self.engine.threads,
                                                 minima.ctypes.data)
                if self.cache:
                    self.temp.replace(self.cache)
                    self.temp = None
            if self.size > 1:
                dist.barrier()
        # Cached pages were already populated during warmup. Use ndarray
        # views to avoid prefaulting them twice. The views own the mapping.
        if self.reused:
            links, minima, inverse = map(np.asarray, (links, minima, inverse))
        self.engine.use_links(links, minima, inverse)
        return elapsed

    def close(self):
        self.pool.shutdown()
        self.file.close()
        if self.temp:
            self.temp.unlink(missing_ok=True)
