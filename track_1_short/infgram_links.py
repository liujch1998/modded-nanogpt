"""Build or map a node-local accelerator for the suffix array during GPU warmup."""
import fcntl
import hashlib
import mmap
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch.distributed as dist


# Separate tmpfs files can allocate pages in parallel. Each rank maps
# the parts end-to-end to preserve the contiguous CPU lookup layout.
SHARD_THRESHOLD = 1 << 31
PARTS = 32


def _cache_file(engine, directory, *, track2=False):
    # Each entry belongs to one immutable, local pair of index files. Bump
    # this version if the layout or index-derived prior changes.
    key = ["links-prior-24-v5" if track2 else "links-v1"]
    for mapping in (engine.tokens, engine.table):
        path = Path(mapping.filename).resolve()
        st = path.stat()
        key.append((str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    name = hashlib.sha256(repr(key).encode()).hexdigest()
    suffix = "parts" if track2 and engine.tokens.size >= SHARD_THRESHOLD else "bin"
    return Path(directory).expanduser() / f"links-{name}.{suffix}"


class LinkBuilder:
    """One table per node. No queries, model parameters or dataset loaders are inputs."""

    def __init__(self, engine, rank: int, size: int, *, preload=False, cache_dir=None, track2=False, direct=False,
                 gpu_device=None, preloaded=None):
        self.engine, self.rank, self.size = engine, rank, size
        self.preloaded = preloaded
        self.preload = preload
        self.preload_time = None
        n = engine.tokens.size
        # The direct path shares just the prefix directory. A full Track 2
        # cache stores the directory, optional index priors, packed inverse,
        # links and range minima. Old 32-bit caches keep their original layout.
        if direct and (not track2 or cache_dir):
            raise ValueError("Direct lookup expects Track 2 without a link cache")
        self.track2, self.direct = track2, direct
        self.sharded = track2 and not direct and n >= SHARD_THRESHOLD
        self.directory_bytes = engine.library.directory_bytes(n) if track2 else 0
        self.cache = _cache_file(engine, cache_dir, track2=track2) if cache_dir else None
        self.inverse_offset = self.directory_bytes
        if track2 and self.cache:
            from track_1_short.perf.kernels.infgram_prior import PRIOR_BYTES
            self.inverse_offset += PRIOR_BYTES
        self.link_offset = self.inverse_offset + (3 if track2 else 4) * n
        self.link_bytes = n * 3
        self.nbytes = self.directory_bytes if direct else self.link_offset + self.link_bytes + n // 30

        # A new cache entry becomes visible only after all writers succeed.
        self.temp = None
        shared = [None, False]
        if rank == 0:
            if self.cache:
                self.cache.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
            if self.cache and self.cache.exists():
                shared = [str(self.cache), True]
            else:
                where = self.cache.parent if self.cache else "/dev/shm"
                if self.sharded:
                    shared[0] = tempfile.mkdtemp(dir=where, prefix=".infgram-")
                else:
                    fd, shared[0] = tempfile.mkstemp(dir=where, prefix=".infgram-")
                    os.close(fd)
                self.temp = Path(shared[0])
        if size > 1:
            dist.broadcast_object_list(shared, src=0)
        name, self.reused = shared
        page = os.sysconf("SC_PAGE_SIZE")
        if self.sharded:
            self.folder = Path(name)
            self.part_size = (self.nbytes + PARTS * page - 1) // (PARTS * page) * page
        else:
            self.file = open(name, "rb" if self.reused else "r+b")
            if size > 1:
                dist.barrier()
            if self.temp and not self.cache:
                # The default entry lasts exactly as long as the mappings.
                self.temp.unlink()
                self.temp = None

        chunk = ((n + size * page - 1) // (size * page)) * page
        self.start = min(n, rank * chunk)
        self.stop = min(n, self.start + chunk)
        self.gpu_links = False
        self.gpu_elapsed = None
        self.host_pages = None
        if track2 and not self.reused and not direct and gpu_device is not None:
            from track_1_short.perf.kernels.infgram_links import supported
            self.gpu_links = supported(engine, size, gpu_device)
        self.pool = ThreadPoolExecutor(2, thread_name_prefix="infgram_links")
        self.allocation = None if self.reused else self.pool.submit(self._reserve)
        self.future = self.pool.submit(self._build)

    def _advise(self, mapping, *, populate):
        # Only pass complete, shared file mappings. The OS will reclaim
        # any remaining pages on unmap if release is unsupported.
        if isinstance(mapping, np.memmap):
            assert mapping.mode in ("r", "r+") and mapping.offset == 0
        else:
            assert self.sharded and mapping.nbytes == self.nbytes
        return self.engine.library.advise_mapping(mapping.ctypes.data, mapping.nbytes, self.engine.threads, populate)

    def _part(self, i):
        return self.folder / f"{i:02d}", min(self.part_size, self.nbytes - i * self.part_size)

    def _allocate_part(self, i):
        path, length = self._part(i)
        with open(path, "a+b") as f:
            # Start on disjoint parts. Checking the other locks lets a
            # rank map the whole region without a background collective.
            fcntl.flock(f, fcntl.LOCK_EX)
            if os.fstat(f.fileno()).st_size != length:
                os.posix_fallocate(f.fileno(), 0, length)

    def _map_parts(self):
        # mmap owns the entire address range from reservation to final
        # unmap. The NumPy view retains that owner, including after close().
        prot = mmap.PROT_READ if self.reused else mmap.PROT_READ | mmap.PROT_WRITE
        arena = mmap.mmap(-1, self.nbytes, flags=mmap.MAP_PRIVATE, prot=prot)
        storage = np.frombuffer(arena, dtype=np.uint8)
        fds = np.empty(PARTS, dtype=np.int32)
        with ExitStack() as opened:
            for i in range(PARTS):
                path, length = self._part(i)
                f = opened.enter_context(open(path, "rb" if self.reused else "r+b"))
                if os.fstat(f.fileno()).st_size != length:
                    raise ValueError(f"Incorrect infgram link cache part size: {path}")
                fds[i] = f.fileno()
            error = self.engine.library.map_link_parts(storage.ctypes.data, self.nbytes, self.part_size,
                                                       fds.ctypes.data, PARTS, not self.reused)
            if error:
                raise OSError(error, os.strerror(error), self.folder)
        return storage

    def _reserve(self):
        # Reserve the entire region before any writer starts, even on
        # a small tmpfs. Truncating a sparse file alone can lead to SIGBUS.
        if self.sharded:
            start = PARTS * self.rank // self.size
            order = [(start + i) % PARTS for i in range(PARTS)]
            with ThreadPoolExecutor(max(1, PARTS // self.size)) as workers:
                list(workers.map(self._allocate_part, order))
            return
        f = self.file
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            if os.fstat(f.fileno()).st_size == self.nbytes:
                return
            try:
                # The kernel can allocate tmpfs pages in parallel. Keep
                # the lock until the entire mapping is safe to write.
                if self.track2 and self.nbytes > 1 << 30:
                    os.ftruncate(f.fileno(), self.nbytes)
                    buf = np.memmap(f, mode="r+", dtype=np.uint8)
                    failed = self._advise(buf, populate=True)
                    self._advise(buf, populate=False)
                    del buf
                    if not failed:
                        return
                os.posix_fallocate(f.fileno(), 0, self.nbytes)
            except BaseException:
                os.ftruncate(f.fileno(), 0)
                raise
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)

    def _build(self):
        start = time.perf_counter()
        if self.preloaded is not None:
            self.preload_time = self.preloaded.result()
        elif self.preload:
            self.engine.preload(parallel=self.track2)
            if not self.track2:
                self.engine.build_directory()
            self.preload_time = time.perf_counter() - start
        if self.allocation is not None:
            self.allocation.result()
        if self.sharded:
            storage = self._map_parts()
        else:
            if os.fstat(self.file.fileno()).st_size != self.nbytes:
                raise ValueError(f"Incorrect infgram link cache size: {self.file.name}")
            storage = np.memmap(self.file, mode="r" if self.reused else "r+", dtype=np.uint8)
        if self.reused:
            self.engine.populate(storage, parallel=self.track2)
        else:
            if self.track2 and self.rank == 0:
                self.engine.build_directory(storage[:self.directory_bytes])
            if not self.direct and not self.gpu_links:
                inverse, links, _ = self._views(storage)
                self.engine.build_links(links, self.start, self.stop, inverse)
        return storage, time.perf_counter() - start

    def _views(self, storage):
        a = self.link_offset
        b = a + self.link_bytes
        inverse = storage[self.inverse_offset:a]
        if not self.track2:
            inverse = inverse.view(np.uint32)
        return inverse, storage[a:b], storage[b:]

    def _build_minima(self, storage):
        _, links, minima = self._views(storage)
        self.engine.library.build_minima(links.ctypes.data, self.engine.tokens.size, self.engine.threads,
                                         minima.ctypes.data)

    def _finish_gpu_links(self, storage):
        # build_links returns after all ranks have finished both copies.
        # The host can reduce the match lengths and fault in other ranks'
        # immutable links while the GPUs warm up the model. Leave the prior
        # and minima regions alone until their writers have finished.
        if self.rank == 0:
            self._build_minima(storage)
        self.engine.populate(storage[self.inverse_offset:self.link_offset + self.link_bytes], parallel=True)

    def prepare_gpu_links(self, device):
        """Use the free HBM before allocating model state and graph pools."""
        import gc
        import torch
        from track_1_short.perf.kernels.infgram_links import build_links

        assert self.gpu_links and self.gpu_elapsed is None

        def destination():
            storage, _ = self.future.result()
            return self._views(storage)[:2]

        start = time.perf_counter()
        build_links(self.engine.tokens, self.engine.table, self.rank, self.size, device, destination)
        gc.collect()
        torch.cuda.empty_cache()
        self.gpu_elapsed = time.perf_counter() - start
        storage, _ = self.future.result()
        self.host_pages = self.pool.submit(self._finish_gpu_links, storage)

    def publish(self, *, load_priors=None):
        storage, elapsed = self.future.result()
        if self.gpu_links:
            if self.host_pages is None:
                raise RuntimeError("Cannot publish incomplete GPU links")
            self.host_pages.result()
            elapsed = self.gpu_elapsed
        if self.track2:
            # The model's CUDA graphs are sealed. The callback either
            # recovers index statistics or builds them across all GPUs.
            prior = None
            if self.cache:
                prior = storage[self.directory_bytes:self.inverse_offset]
            load_priors(self.engine.tokens, self.rank, self.size, prior, self.reused)
        if not self.reused:
            if self.size > 1:
                dist.barrier()
            if self.rank == 0:
                if not self.direct and not self.gpu_links:
                    self._build_minima(storage)
                if self.cache:
                    self.temp.replace(self.cache)
                    self.temp = None
            if self.size > 1:
                dist.barrier()
        if self.track2:
            # Each writer of a new cache still needs to map the other
            # ranks' pages. Existing caches were prefaulted in _build.
            directory = storage[:self.directory_bytes]
            if self.gpu_links:
                self.engine.populate(directory, parallel=True)
                self.engine.populate(storage[self.link_offset + self.link_bytes:], parallel=True)
            elif not self.reused:
                self.engine.populate(storage, parallel=True)
            directory.flags.writeable = False
            self.engine._directory = directory
        if not self.direct:
            inverse, links, minima = self._views(storage)
            if self.reused or self.track2:
                links, minima, inverse = map(np.asarray, (links, minima, inverse))
            self.engine.use_links(links, minima, inverse)
        return elapsed

    def close(self):
        self.pool.shutdown()
        if not self.sharded:
            self.file.close()
        if self.track2 and self.future.exception() is None:
            # Lookup threads have joined. Releasing a terabyte of mappings
            # serially can otherwise take longer than the entire timed run.
            storage, _ = self.future.result()
            for mapping in (storage, self.engine.tokens, self.engine.table):
                self._advise(mapping, populate=False)
        if self.temp:
            if self.sharded:
                for i in range(PARTS):
                    self._part(i)[0].unlink(missing_ok=True)
                self.temp.rmdir()
            else:
                self.temp.unlink(missing_ok=True)
