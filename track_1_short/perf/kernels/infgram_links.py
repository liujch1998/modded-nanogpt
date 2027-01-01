"""Build the same 24-bit inverse and link records as infgram_links.h on NVLink GPUs.

Each GPU owns a consecutive slice of the tokens and inverse. Its input
suffixes are a different partition, consecutive in suffix-array order.
Group a block of offsets by token address before reading the prefixes
from peers, then compare adjacent prefixes back in suffix-array order.
"""
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist


_SOURCE = r"""
using u64 = unsigned long long;
using u16 = unsigned short;
using u8 = unsigned char;

__device__ __forceinline__ u64 offset(const u8* a) {
    return u64(a[0]) | (u64(a[1]) << 8) | (u64(a[2]) << 16) | (u64(a[3]) << 24) | (u64(a[4]) << 32);
}

__device__ __forceinline__ bool valid(u64 off) {
    return !(off & 1) && (off >> 1) < NUM;
}

// The extra entry at index zero is the suffix just before the block.
// Use the same fallback in both passes so an invalid offset cannot
// cause an out-of-bounds store before the error reaches the host.
extern "C" __global__ void histogram(const u8* table, unsigned* hist, unsigned* index, int n, int* error) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i > n) return;
    u64 off = offset(table + 5*i);
    if (!valid(off)) { atomicOr(error, 1); off = 0; }
    index[i] = atomicAdd(hist + (off >> 21), 1);
}

extern "C" __global__ void scatter(const u8* table, const unsigned* head, const unsigned* index, u64* records, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i > n) return;
    u64 off = offset(table + 5*i);
    u64 pos = valid(off) ? off >> 1 : 0;
    records[head[pos >> 20] + index[i]] = (pos << 24) | i;
}

extern "C" __global__ void fetch(const u64* records, const u64* peers, const u64* start, uint4* scratch, int n) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i > n) return;
    u64 pos = records[i] >> 24;
    int j = records[i] & 0xffffff;
    auto owner = pos / SHARD;
    auto local = pos - owner * SHARD;
    // The aligned 144-byte window includes the preceding token and
    // 64 tokens of prefix, even at the last position in this shard.
    auto at = (const u16*)peers[owner] + 8 + local;
    auto src = (const uint4*)(u64(at - 1) & ~15ull);
    uint4 temp[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) temp[k] = src[k];
    if (j) {
        u64 rank = *start + j - 1;
        auto inverse = (u8*)peers[owner] + TBYTES + 3*local;
        #pragma unroll
        for (int k = 0; k < 3; ++k) inverse[k] = u8(rank >> (8*k));
    }
    #pragma unroll
    for (int k = 0; k < 9; ++k) scratch[9*j+k] = temp[k];
}

__device__ __forceinline__ u64 load4(const u16* a) {
    auto aligned = (const u64*)(u64(a) & ~7ull);
    int s = (u64(a) & 7ull) * 8;
    u64 lo = aligned[0];
    return s ? (lo >> s) | (aligned[1] << (64-s)) : lo;
}

__device__ __forceinline__ int common(const u16* x, const u16* y, int n) {
    #pragma unroll 1
    for (int j = 0; j < n; j += 4) {
        u64 d = load4(x+j) ^ load4(y+j);
        if (d) return min(j + ((__ffsll(d) - 1) >> 4), n);
    }
    return n;
}

extern "C" __global__ void finalize(const u8* table, const uint4* scratch, const u64* start,
                                    u8* out, int* error, int active) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= active) return;
    auto rank = *start + t;
    u64 a = offset(table + 5*t), b = offset(table + 5*(t+1));
    if (!valid(a) || !valid(b)) { atomicOr(error, 1); return; }
    u64 pos = b >> 1, prev = a >> 1;
    auto x = (const u16*)(scratch + 9*t) + 1 + ((prev-1) & 7);
    auto y = (const u16*)(scratch + 9*(t+1)) + 1 + ((pos-1) & 7);
    int n = int(min(64ull, NUM - max(prev, pos)));
    int length = common(x, y, n);
    int id = pos == 0 ? 65535 : y[-1];
    if (id == 65535) id = 50256;
    else if (id > 50256) atomicOr(error, 4);
    // The index is sorted by the byte representation, not by token ID.
    if (rank) {
        if (length < n) {
            unsigned z = x[length], w = y[length];
            if (((z >> 8) | ((z & 255) << 8)) > ((w >> 8) | ((w & 255) << 8))) atomicOr(error, 2);
        } else if (length < 64 && pos > prev) atomicOr(error, 2);
    }
    out[3*t] = u8(id);
    out[3*t+1] = u8(id >> 8);
    out[3*t+2] = rank ? length : 0;
}
"""


def shard_size(n, size):
    return ((n + size * 4096 - 1) // (size * 4096)) * 4096


def supported(engine, size, device):
    # This path is for a node of Hopper GPUs with direct peer access.
    # The CPU implementation also supports other index widths and devices.
    n = len(engine.tokens)
    if size != 8 or n < 1 << 30 or n >= 1 << 39 or engine.width != 5:
        return False
    try:
        import torch.distributed._symmetric_memory as sm
    except ImportError:
        return False
    # Reserve room for the staging slots, 144-byte windows and NCCL.
    free, _ = torch.cuda.mem_get_info(device)
    available = (hasattr(sm, "empty") and hasattr(sm, "rendezvous")
                 and torch.cuda.device_count() == size and torch.cuda.get_device_capability(device) == (9, 0)
                 and free > 5 * shard_size(n, size) + (5 << 30)
                 and all(i == device.index or torch.cuda.can_device_access_peer(device, i) for i in range(size)))
    # All ranks must choose the same builder, even with uneven free memory.
    use_gpu = torch.tensor(int(available), device=device)
    dist.all_reduce(use_gpu, op=dist.ReduceOp.MIN)
    return bool(use_gpu.item())


def build_links(tokens, table, rank, size, device, destination, *, step=1 << 23):
    """Call destination after token upload, before the first host write."""
    import torch.distributed._symmetric_memory as sm

    n = len(tokens)
    assert 0 < n < 1 << 39 and len(table) == 5 * n and 0 < step < 1 << 24
    chunk = shard_size(n, size)
    first, stop = min(n, rank * chunk), min(n, (rank + 1) * chunk)
    tbytes = 2 * (chunk + 128)
    mem = sm.empty(tbytes + 3 * chunk, device=device, dtype=torch.uint8)
    group = sm.rendezvous(mem, dist.group.WORLD)
    peers = torch.tensor(group.buffer_ptrs, dtype=torch.int64, device=device)
    mem.zero_()
    lo = max(0, first - 8)
    data = tokens[lo:stop + 72].view("u1")
    base = 2 * (8 + lo - first)
    host = torch.empty(5 * (step + 1), dtype=torch.uint8, pin_memory=True)
    for i in range(0, len(data), len(host)):
        v = host[:len(data) - i]
        v.numpy()[:] = data[i:i + len(v)]
        mem[base + i:base + i + len(v)].copy_(v)
    dist.barrier()
    code = f"#define SHARD {chunk}ull\n#define TBYTES {tbytes}ull\n#define NUM {n}ull\n" + _SOURCE
    hist_kernel, scatter, fetch, finalize = (
        torch.cuda._compile_kernel(code, name, compute_capability="90")
        for name in ("histogram", "scatter", "fetch", "finalize")
    )
    hist = torch.empty((n >> 20) + 1, device=device, dtype=torch.int32)
    error = torch.zeros(1, device=device, dtype=torch.int32)
    scratch = torch.empty((step + 1, 144), device=device, dtype=torch.uint8)
    index = torch.empty(step + 1, device=device, dtype=torch.int32)
    records = torch.empty(step + 1, device=device, dtype=torch.int64)
    slots = 3
    upload = torch.empty((slots, 5 * (step + 1)), dtype=torch.uint8, pin_memory=True)
    output = torch.empty((slots, 3 * step), dtype=torch.uint8, pin_memory=True)
    src = torch.empty_like(upload, device=device)
    out = torch.empty_like(output, device=device)
    offset = torch.empty((slots, 1), device=device, dtype=torch.int64)
    stream = torch.cuda.current_stream()
    copies, writes = torch.cuda.Stream(), torch.cuda.Stream()
    copies.wait_stream(stream)
    inverse, links = destination()
    assert len(links) == len(inverse) == 3 * n

    def write(dst, start, part, ready):
        ready.synchronize()
        dst[3*start:3*start + len(part)] = part.numpy()

    # Each slot is reused only after its upload, compute, download and
    # final host copy have all completed. The three stages can overlap.
    pending = [None] * slots
    with ThreadPoolExecutor(1) as pool:
        for i, start in enumerate(range(first, stop, step)):
            j = i % slots
            if pending[j]:
                pending[j].result()
            end = min(stop, start + step)
            active = end - start
            buf = upload[j, :5*(active + 1)]
            buf.numpy()[5:] = table[5*start:5*end]
            prev = max(0, start - 1)
            buf.numpy()[:5] = table[5*prev:5*prev+5]
            with torch.cuda.stream(copies):
                src[j, :len(buf)].copy_(buf, non_blocking=True)
                loaded = copies.record_event()
            stream.wait_event(loaded)
            offset[j].fill_(start)
            grid, block = ((active + 256) // 256, 1, 1), (256, 1, 1)
            hist.zero_()
            hist_kernel(grid, block, (src[j], hist, index, active, error), shared_mem=0)
            heads = hist.cumsum(0, dtype=torch.int32) - hist
            scatter(grid, block, (src[j], heads, index, records, active), shared_mem=0)
            fetch(grid, block, (records, peers, offset[j], scratch, active), shared_mem=0)
            finalize(grid, block, (src[j], scratch, offset[j], out[j], error, active), shared_mem=0)
            writes.wait_stream(stream)
            with torch.cuda.stream(writes):
                part = output[j, :active*3]
                part.copy_(out[j, :len(part)], non_blocking=True)
                pending[j] = pool.submit(write, links, start, part, writes.record_event())
        for job in pending:
            if job:
                job.result()

        # All peer writes must be visible before any owner reads its inverse.
        dist.all_reduce(error, op=dist.ReduceOp.MAX)
        if error.item():
            raise ValueError(f"Invalid suffix offset, prefix ordering or token in index (error {error.item()})")
        for i, start in enumerate(range(first, stop, step)):
            j = i % slots
            if pending[j]:
                pending[j].result()
            count = 3 * (min(stop, start + step) - start)
            pos = tbytes + 3 * (start - first)
            with torch.cuda.stream(writes):
                part = output[j, :count]
                part.copy_(mem[pos:pos + count], non_blocking=True)
                pending[j] = pool.submit(write, inverse, start, part, writes.record_event())
        for job in pending:
            if job:
                job.result()
    dist.barrier()
