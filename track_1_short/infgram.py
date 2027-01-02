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

from track_1_short.config import HINT_COLUMNS, HINTS_100B, L2P20, L2P50, LOOKUP_COLUMNS, TRACK2, TRACK2_EAGER
from track_1_short.infgram_pool import NativePool


@cache
def _load_library():
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "infgram.so"
        flags = ["-DINFGRAM_100B"] if HINTS_100B else []
        if TRACK2:
            flags.append("-DINFGRAM_TRACK2")
        if L2P50:
            flags.append("-DINFGRAM_L2P50")
        if L2P20:
            flags.append("-DINFGRAM_L2P20")
        subprocess.run([os.getenv("CXX", "g++"), "-std=c++17", "-O3", "-march=native", "-fopenmp", "-shared",
                        "-fPIC", *flags, str(source), str(source.with_name("canonical_mask.cpp")), "-o", str(lib)], check=True)
        library = ctypes.CDLL(str(lib))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    library.lookup.argtypes = [ptr, ptr, ctypes.c_int64, integer, ptr, ptr, *([integer] * 6), ptr, ptr, ptr, ptr, integer, integer, ptr]
    library.lookup.restype = integer
    library.lookup_segment.argtypes = [ptr, ptr, ctypes.c_int64, integer, ptr, *([integer] * 5), ptr, ptr, ptr, ptr, integer, integer, ptr]
    library.lookup_segment.restype = integer
    library.pack_canonical_mask.argtypes = [integer, ctypes.c_char_p, *([ptr] * 6)]
    library.pack_canonical_mask.restype = integer
    library.build_links.argtypes = [ptr, ptr, ctypes.c_int64, integer, ctypes.c_int64, ctypes.c_int64, integer, ptr, ptr, integer]
    library.build_links.restype = integer
    library.build_minima.argtypes = [ptr, ctypes.c_int64, integer, ptr]
    library.build_minima.restype = None
    library.directory_bytes.argtypes = [ctypes.c_int64]
    library.directory_bytes.restype = ctypes.c_size_t
    library.build_directory.argtypes = [ptr, ptr, ctypes.c_int64, integer, integer, ptr]
    library.build_directory.restype = integer
    library.preload.argtypes = library.resident_pages.argtypes = [ptr, ctypes.c_size_t]
    library.advise_mapping.argtypes = [ptr, ctypes.c_size_t, integer, integer]
    library.advise_mapping.restype = integer
    library.map_link_parts.argtypes = [ptr, ctypes.c_size_t, ctypes.c_size_t, ptr, integer, integer]
    library.map_link_parts.restype = integer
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
    def __init__(self, path, method_train=5, method_eval=5, support=20, min_count=2, threads=1, match_info=False):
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
        self.pin_memory = False
        self._validation_buffers = []
        self.match_info = bool(match_info)
        self.columns = support
        if self.match_info:
            self.columns = HINT_COLUMNS if support == 20 else support + 8
        self.eval_columns = LOOKUP_COLUMNS if self.match_info and support == 20 else self.columns
        self._calibration_buffers = []
        self._directory = None
        self._links = None
        self._minima = None
        self._inverse = None

    @property
    def inverse_ptr(self):
        return None if self._inverse is None else self._inverse.ctypes.data

    @property
    def minima_ptr(self):
        return None if self._minima is None else self._minima.ctypes.data

    @property
    def links_ptr(self):
        return None if self._links is None else self._links.ctypes.data

    @property
    def inverse_width(self):
        return 0 if self._inverse is None else self._inverse.nbytes // self.tokens.size

    def _check_inverse(self, inverse):
        if inverse is None:
            return 0
        if inverse.flags.c_contiguous:
            if inverse.dtype == np.uint32 and inverse.flags.aligned and inverse.size == self.tokens.size:
                return 4
            if inverse.dtype == np.uint8 and inverse.size == 3 * self.tokens.size:
                return 3
        raise ValueError("Invalid infgram inverse table")

    def build_links(self, dst, start, stop, inverse=None):
        inverse_width = self._check_inverse(inverse)
        if inverse is not None and not inverse.flags.writeable:
            raise ValueError("Infgram inverse table must be writable")
        if dst.nbytes != 3 * self.tokens.size or not dst.flags.c_contiguous or not dst.flags.writeable:
            raise ValueError("Expected three writable contiguous bytes per suffix")
        error = self.library.build_links(
            self.tokens.ctypes.data, self.table.ctypes.data, self.tokens.size, self.width,
            start, stop, self.threads, dst.ctypes.data,
            None if inverse is None else inverse.ctypes.data, inverse_width)
        if error & 2:
            raise ValueError("The suffix index must be byte sorted to at least 64 tokens")
        self._check(error)

    def use_links(self, links, minima=None, inverse=None):
        if links.nbytes != 3 * self.tokens.size or not links.flags.c_contiguous:
            raise ValueError("Invalid size or layout of infgram links")
        if isinstance(links, np.memmap):
            err = self.library.preload(links.ctypes.data, links.nbytes)
            if err:
                raise OSError(err, os.strerror(err))
        links.flags.writeable = False
        if minima is None:
            minima = np.empty(self.tokens.size // 30, dtype=np.uint8)
            self.library.build_minima(links.ctypes.data, self.tokens.size, self.threads, minima.ctypes.data)
        if minima.nbytes != self.tokens.size // 30 or not minima.flags.c_contiguous:
            raise ValueError("Invalid infgram block minima")
        minima.flags.writeable = False
        self._minima = minima
        self._check_inverse(inverse)
        if inverse is not None:
            if isinstance(inverse, np.memmap):
                self._check(self.library.preload(inverse.ctypes.data, inverse.nbytes))
            inverse.flags.writeable = False
        self._inverse = inverse
        self._links = links

    def build_directory(self, storage=None):
        """Build the sampled prefix search index once. Its storage belongs to this engine."""
        if self._directory is None or storage is not None:
            size = self.library.directory_bytes(self.tokens.size)
            if storage is None:
                storage = np.empty(size, dtype=np.uint8)
            elif (storage.nbytes != size or storage.dtype != np.uint8
                  or not storage.flags.c_contiguous or not storage.flags.writeable):
                raise ValueError("Invalid infgram prefix directory")
            self._check(self.library.build_directory(
                self.tokens.ctypes.data, self.table.ctypes.data, self.tokens.size, self.width,
                self.threads, storage.ctypes.data))
            self._directory = storage
        return self._directory.nbytes

    @property
    def directory_ptr(self):
        return None if self._directory is None else self._directory.ctypes.data

    def token_frequencies(self, vocab_size):
        """Estimate unigram frequencies from the same samples as Index::frequency."""
        if self._directory is None:
            raise RuntimeError("Build the infgram directory before reading its frequencies")
        # The high two bytes of a 3-byte prefix bucket are a byte-swapped
        # token ID. The directory holds one separator per 512 suffixes.
        starts = self._directory.view(np.uint32)
        keys = np.arange(vocab_size, dtype=np.uint16).byteswap().astype(np.int64) << 8
        counts = starts[keys + 256] - starts[keys]
        return counts.astype(np.float64) * 512 / self.tokens.size

    def populate(self, arr, *, parallel=False):
        # Bound each mmap operation so model initialization and CUDA
        # compilation can acquire the process mapping lock between calls.
        chunk = 256 * 1024 * 1024
        if parallel:
            # Parallel first touch avoids a single thread populating hundreds
            # of GiB serially. Verify the index itself with mincore below.
            raw = np.asarray(arr).view(np.uint8).reshape(-1)
            page = os.sysconf("SC_PAGE_SIZE")

            def touch(offset):
                raw[offset:offset + chunk:page].sum()

            with ThreadPoolExecutor(min(8, self.threads)) as pool:
                list(pool.map(touch, range(0, raw.size, chunk)))
            return
        for offset in range(0, arr.nbytes, chunk):
            err = self.library.preload(arr.ctypes.data + offset, min(chunk, arr.nbytes - offset))
            if err:
                raise OSError(err, os.strerror(err), arr.filename)

    def preload(self, *, parallel=False):
        """Fault in both read-only mappings, then verify their combined working set."""
        for arr in (self.tokens, self.table):
            self.populate(arr, parallel=parallel)
        return self.verify_resident()

    def verify_resident(self):
        """Check residency without refaulting either file."""
        files = (self.tokens, self.table)
        page_size = os.sysconf("SC_PAGE_SIZE")
        for arr in files:
            present = self.library.resident_pages(arr.ctypes.data, arr.nbytes)
            if present < 0:
                raise OSError(-present, os.strerror(-present), arr.filename)
            pages = (arr.nbytes + page_size - 1) // page_size
            if L2P20 and present != pages:
                self.populate(arr, parallel=True)
                present = self.library.resident_pages(arr.ctypes.data, arr.nbytes)
                if present < 0:
                    raise OSError(-present, os.strerror(-present), arr.filename)
            if present != pages:
                raise MemoryError(f"{arr.filename}: {present}/{pages} pages resident after infgram preload")
        return sum(arr.nbytes for arr in files)

    @classmethod
    def from_env(cls, *, match_info=False):
        if os.getenv("INFGRAM_EMB", "0") == "0":
            return None
        if os.environ["INFGRAM_EMB"] != "1":
            raise ValueError("Set INFGRAM_EMB to 0 or 1")
        default_index = "~/v5_fineweb_100b_gpt2" if HINTS_100B else "~/v5_fineweb_10b_gpt2"
        # Direct lookup has no continuation cache to hide random reads.
        threads = 24
        if TRACK2:
            threads = 16 if TRACK2_EAGER and not os.getenv("INFGRAM_LINK_CACHE") else (13 if L2P50 else 10)
        return cls(os.getenv("INFGRAM_INDEX", default_index),
                   method_train=int(os.getenv("INFGRAM_METHOD_TRAIN", "5")),
                   method_eval=int(os.getenv("INFGRAM_METHOD_EVAL", "5")),
                   threads=int(os.getenv("INFGRAM_THREADS", threads)), match_info=match_info)

    def reserve_validation(self, batches, rows, columns=None):
        """Allocate empty output slots before the run. Only the validation reader consumes them."""
        if L2P50:
            from track_1_short.l2p50.scorer import ROWS, SHARDS
            self._calibration_buffers = [
                torch.empty((ROWS, self.eval_columns), dtype=torch.int32, pin_memory=self.pin_memory)
                for _ in SHARDS
            ]
        self._validation_buffers = [torch.empty((rows, columns or self.eval_columns), dtype=torch.int32, pin_memory=self.pin_memory)
                                    for _ in range(batches)]

    def _prepare(self, inputs, cum_lengths, training, columns=None):
        ids = np.ascontiguousarray(inputs, dtype=np.int32)
        bounds = np.ascontiguousarray(cum_lengths, dtype=np.int32)
        if (ids.ndim != 1 or bounds.ndim != 1 or len(bounds) < 2 or bounds[0] != 0
                or bounds[-1] != len(ids) or np.any(bounds[1:] < bounds[:-1])):
            raise ValueError("Expected packed inputs and cumulative segment boundaries")
        shape = (len(ids), self.eval_columns if L2P50 and not training else columns or self.columns)
        if not training and self._validation_buffers and self._validation_buffers[-1].shape == shape:
            output = self._validation_buffers.pop()
        elif not training and self._calibration_buffers and self._calibration_buffers[-1].shape == shape:
            output = self._calibration_buffers.pop()
        else:
            output = torch.empty(shape, dtype=torch.int32, pin_memory=self.pin_memory)
        return ids, bounds, output, self.method_train if training else self.method_eval

    def _check(self, failed):
        if failed:
            raise ValueError(f"Invalid suffix offset or GPT-2 continuation in {self.path}")

    def __call__(self, inputs, cum_lengths, *, training):
        ids, bounds, output, method = self._prepare(inputs, cum_lengths, training)
        self._check(self.library.lookup(
            self.tokens.ctypes.data, self.table.ctypes.data, self.tokens.size, self.width,
            ids.ctypes.data, bounds.ctypes.data, len(bounds) - 1, method,
            self.support, self.min_count, self.threads, self.match_info, self.directory_ptr, self.links_ptr, self.minima_ptr,
            self.inverse_ptr, self.inverse_width, not training, output.data_ptr()))
        return output

    def _segment(self, ids, output, method, begin, end, training):
        # Keep both buffers alive in the job, even if the caller drops the batch.
        self._check(self.library.lookup_segment(
            self.tokens.ctypes.data, self.table.ctypes.data, self.tokens.size, self.width,
            ids.ctypes.data + begin * ids.itemsize, end - begin, method, self.support, self.min_count,
            self.match_info, self.directory_ptr, self.links_ptr, self.minima_ptr,
            self.inverse_ptr, self.inverse_width, not training, output.data_ptr() + begin * output.size(1) * output.element_size()))

    def submit(self, pool: ThreadPoolExecutor | NativePool, inputs, cum_lengths, *, training):
        columns = pool.columns if isinstance(pool, NativePool) else self.columns
        ids, bounds, output, method = self._prepare(inputs, cum_lengths, training, columns)
        if isinstance(pool, NativePool):
            if pool.engine is not self:
                raise ValueError("Infgram pool belongs to another index")
            return pool.submit_batch(ids, bounds, output, method, not training)
        offsets = bounds.tolist()
        spans = [(a, b) for a, b in zip(offsets, offsets[1:]) if b > a]
        spans.sort(key=lambda span: span[0] - span[1])
        # FIFO across batches, longest first within a batch. Workers immediately
        # take the next segment, even if other jobs for this batch are still running.
        jobs = [pool.submit(self._segment, ids, output, method, a, b, training) for a, b in spans]
        return PendingLookup(output, jobs)
