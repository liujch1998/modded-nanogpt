"""CPU lookup for OLMo-style infgram embeddings. Index pages are shared across ranks."""
import ctypes
import os
import subprocess
import sys
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch


@cache
def _load_library():
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "infgram.so"
        subprocess.run([os.getenv("CXX", "g++"), "-std=c++17", "-O3", "-fopenmp", "-shared",
                        "-fPIC", str(source), "-o", str(lib)], check=True)
        library = ctypes.CDLL(str(lib))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    library.lookup.argtypes = [ptr, ptr, ctypes.c_int64, integer, ptr, ptr, *([integer] * 5), ptr]
    library.lookup.restype = integer
    library.lookup_segment.argtypes = [ptr, ptr, ctypes.c_int64, integer, ptr, *([integer] * 4), ptr]
    library.lookup_segment.restype = integer
    library.preload.argtypes = library.resident_pages.argtypes = [ptr, ctypes.c_size_t]
    library.preload.restype = integer
    library.resident_pages.restype = ctypes.c_int64
    return library


@dataclass(slots=True)
class PendingLookup:
    output: torch.Tensor
    jobs: list[Future]

    def result(self):
        for job in self.jobs:
            job.result()
        return self.output


class Infgram:
    def __init__(self, path, method_train=5, method_eval=5, support=20, min_count=2, threads=1):
        if method_train not in (2, 5) or method_eval not in (2, 5):
            raise ValueError("Infgram methods must be 2 or 5")
        if min(support, min_count, threads) < 1:
            raise ValueError("Infgram support, minimum count and thread count must be positive")
        self.path = Path(path).expanduser()
        self.method_train, self.method_eval = method_train, method_eval
        self.support, self.min_count, self.threads = support, min_count, threads
        self.tokens = np.memmap(self.path / "tokenized", mode="r", dtype="<u2")
        self.table = np.memmap(self.path / "table", mode="r", dtype="u1")
        self.width, remainder = divmod(self.table.size, self.tokens.size)
        if (sys.byteorder != "little" or self.tokens[0] != 65535 or remainder
                or not 1 <= self.width <= 8 or self.tokens.size < min_count):
            raise ValueError(f"Expected a reversed uint16 GPT-2 index at {self.path}")
        self.library = _load_library()

    def preload(self):
        """Fault in both read-only mappings, then verify their combined working set."""
        files = (self.tokens, self.table)
        for arr in files:
            err = self.library.preload(arr.ctypes.data, arr.nbytes)
            if err:
                raise OSError(err, os.strerror(err), arr.filename)
        page_size = os.sysconf("SC_PAGE_SIZE")
        for arr in files:
            present = self.library.resident_pages(arr.ctypes.data, arr.nbytes)
            if present < 0:
                raise OSError(-present, os.strerror(-present), arr.filename)
            pages = (arr.nbytes + page_size - 1) // page_size
            if present != pages:
                raise MemoryError(f"{arr.filename}: {present}/{pages} pages resident after infgram preload")
        return sum(arr.nbytes for arr in files)

    @classmethod
    def from_env(cls):
        if os.getenv("INFGRAM_EMB", "0") == "0":
            return None
        if os.environ["INFGRAM_EMB"] != "1":
            raise ValueError("Set INFGRAM_EMB to 0 or 1")
        return cls(os.getenv("INFGRAM_INDEX", "~/v5_fineweb_10b_gpt2"),
                   method_train=int(os.getenv("INFGRAM_METHOD_TRAIN", "5")),
                   method_eval=int(os.getenv("INFGRAM_METHOD_EVAL", "5")),
                   threads=int(os.getenv("INFGRAM_THREADS", "24")))

    def _prepare(self, inputs, cum_lengths, training):
        ids = np.ascontiguousarray(inputs, dtype=np.int32)
        bounds = np.ascontiguousarray(cum_lengths, dtype=np.int32)
        if (ids.ndim != 1 or bounds.ndim != 1 or len(bounds) < 2 or bounds[0] != 0
                or bounds[-1] != len(ids) or np.any(bounds[1:] < bounds[:-1])):
            raise ValueError("Expected packed inputs and cumulative segment boundaries")
        output = torch.empty((len(ids), self.support), dtype=torch.int32)
        return ids, bounds, output, self.method_train if training else self.method_eval

    def _check(self, failed):
        if failed:
            raise ValueError(f"Invalid suffix offset or GPT-2 continuation in {self.path}")

    def __call__(self, inputs, cum_lengths, *, training):
        ids, bounds, output, method = self._prepare(inputs, cum_lengths, training)
        self._check(self.library.lookup(
            self.tokens.ctypes.data, self.table.ctypes.data, self.tokens.size, self.width,
            ids.ctypes.data, bounds.ctypes.data, len(bounds) - 1, method,
            self.support, self.min_count, self.threads, output.data_ptr()))
        return output

    def _segment(self, ids, output, method, begin, end):
        # Keep both buffers alive in the job, even if the caller drops the batch.
        self._check(self.library.lookup_segment(
            self.tokens.ctypes.data, self.table.ctypes.data, self.tokens.size, self.width,
            ids.ctypes.data + begin * ids.itemsize, end - begin, method, self.support, self.min_count,
            output.data_ptr() + begin * self.support * output.element_size()))

    def submit(self, pool: ThreadPoolExecutor, inputs, cum_lengths, *, training):
        ids, bounds, output, method = self._prepare(inputs, cum_lengths, training)
        offsets = bounds.tolist()
        spans = [(a, b) for a, b in zip(offsets, offsets[1:]) if b > a]
        spans.sort(key=lambda span: span[0] - span[1])
        # FIFO across batches, longest first within a batch. Workers immediately
        # take the next segment, even if other jobs for this batch are still running.
        jobs = [pool.submit(self._segment, ids, output, method, a, b) for a, b in spans]
        return PendingLookup(output, jobs)
