"""One frozen copy of the reversed index tokens across the local GPUs.

The CPU prefix search emits a fixed number of offsets per input position.
A GPU reads the words that follow each offset directly from its owner's
memory. The offsets are based on the visible prefix alone. The downstream
alignment kernel checks document boundaries and rejects self-matches.
"""

import numpy as np
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _expand(
    IDS,
    DATA,
    POINTERS,
    COUNT,
    STRIPE,
    PAD: tl.constexpr,
    COLS: tl.constexpr,
    OUT: tl.constexpr,
    BEGIN: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    A: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.program_id(1) * A + tl.arange(0, A)
    src = IDS + row * COLS + BEGIN + lane
    valid = tl.load(src) >= 0
    off = tl.load(src + M).to(tl.uint32).to(tl.int64) + (tl.load(src + 2 * M).to(tl.int64) << 32)
    ok = valid & (off >= 1) & (off <= COUNT)
    off = tl.where(ok, off, 1)
    rank = (off - 1) // STRIPE
    # Each stripe also holds PAD words immediately to its left. Read the
    # continuation and all its successors without changing the owner.
    addr = tl.load(POINTERS + rank)
    table = addr.to(tl.pointer_type(tl.int16))
    j = tl.program_id(2) * B + tl.arange(0, B)
    idx = off - rank * STRIPE + PAD
    a = table[:, None] + idx[:, None] - 2 * j[None, :] - 2
    mask = ok[:, None] & (j[None, :] < H // 2)
    lo = tl.load(a, mask, other=-1).to(tl.int32) & 65535
    hi = tl.load(a - 1, mask, other=-1).to(tl.int32)
    ptr = DATA + row.to(tl.int64) * OUT + BEGIN + (j[None, :] + 1) * M + lane[:, None]
    tl.store(ptr, lo | (hi << 16), j[None, :] < H // 2)


class SharedCorpus:
    """Allocate equal stripes with enough left padding to cover any continuation."""

    def __init__(self, source, device, max_steps=1024, group=None):
        from torch.distributed import _symmetric_memory as sm

        group = dist.group.WORLD if group is None else group
        n = dist.get_world_size(group)
        rank = dist.get_rank(group)
        if source.dtype != np.uint16 or source.ndim != 1:
            raise ValueError("Expected the flat reversed GPT-2 token stream")
        self.count = len(source)
        self.stripe = span = triton.cdiv(self.count, 65536 * n) * 65536
        self.pad = pad = max_steps + 2
        nwords = span + pad
        self.storage = sm.empty(nwords, device=device, dtype=torch.int16)
        lo = rank * span - pad
        start = max(0, lo)
        end = min(self.count, lo + nwords)
        if lo < 0:
            self.storage[:-lo].fill_(-1)
        for i in range(start, end, 32 << 20):
            j = min(i + (32 << 20), end)
            chunk = np.asarray(source[i:j]).view(np.int16)
            # The mapping can be read-only. Bound the scratch copy by the chunk size.
            if not chunk.flags.writeable:
                chunk = chunk.copy()
            self.storage[i - lo : j - lo].copy_(torch.from_numpy(chunk))
        # Each peer sees the same read-only storage for the lifetime of the run.
        self.handle = sm.rendezvous(self.storage, group=group)
        self.buffers = [self.handle.get_buffer(i, (nwords,), torch.int16) for i in range(n)]
        self.ptr = torch.tensor([v.data_ptr() for v in self.buffers], dtype=torch.int64, device=device)
        torch.cuda.synchronize(device)
        dist.barrier(group=group, device_ids=[device.index])

    def expand(self, hints, lanes, steps, base=160):
        """Replace two offset columns per passage with packed pairs of tokens."""
        n, cols = hints.shape
        assert hints.is_contiguous() and hints.dtype == torch.int32
        assert steps % 2 == 0 and 4 <= steps <= self.pad - 2 and lanes % 8 == 0
        assert cols >= base + 3 * lanes and n * cols < 2**31
        ncols = cols + (steps // 2 - 2) * lanes
        assert n * ncols < 2**31
        expanded = hints.new_empty((n, ncols))
        expanded[:, : base + lanes].copy_(hints[:, : base + lanes])
        expanded[:, base + (1 + steps // 2) * lanes :].copy_(hints[:, base + 3 * lanes :])
        a, b = 8, min(128, triton.next_power_of_2(steps // 2))
        _expand[(n, lanes // a, triton.cdiv(steps // 2, b))](
            hints,
            expanded,
            self.ptr,
            self.count,
            self.stripe,
            self.pad,
            cols,
            ncols,
            base,
            lanes,
            steps,
            a,
            b,
            num_warps=4,
        )
        return expanded
