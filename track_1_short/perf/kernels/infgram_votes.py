"""Compact Track 2 secondary votes after the asynchronous ID upload."""
import torch

# One block per input. The first 28 and last 32 columns pass through unchanged.
# Match Neighbors::write in infgram_neighbors.h, including the first-appearance
# tie break. The hash table holds at most 160 distinct IDs in 256 slots.
_SOURCE = r"""
extern "C" __global__ void votes(const int* in, int* out) {
    constexpr int threads = 160;
    const int row = blockIdx.x;
    const int i = threadIdx.x;
    const int lane = i & 31, warp = i >> 5;
    in += row * 220;
    out += row * 156;
    __shared__ int keys[256], first[256], total[256], best[256], strongest[256];
    __shared__ int hist[65], score[160], mask[5];
    if (i < 28) out[i] = in[i];
    if (i < 32) out[124+i] = in[188+i];
    int item = in[28+i];
    int length = in[20] / 33;
    int id = item & 65535, order = item >> 16;
    for (int k = i; k < 256; k += threads) {
        keys[k] = -1;
        first[k] = threads;
        total[k] = best[k] = strongest[k] = 0;
    }
    if (i < 65) hist[i] = 0;
    __syncthreads();

    int slot = (unsigned(id) * 2654435761u) >> 24;
    if (item >= 0) {
        for (;;) {
            int got = atomicCAS(keys + slot, -1, id);
            if (got == -1 || got == id) break;
            slot = (slot + 1) & 255;
        }
        atomicMin(first + slot, i);
        atomicMax(best + slot, order);
        atomicAdd(total + slot, 1);
        atomicAdd(hist + order, 1);
    }
    __syncthreads();

    // Rank by the vote total, but encode only the strongest order's count.
    int level = best[slot], votes = total[slot];
    bool emit = item >= 0 && first[slot] == i;
    if (item >= 0 && level == order) atomicAdd(strongest + slot, 1);
    int unique = __syncthreads_count(emit);
    if (unique > 96) {
        int power = 31 - __clz(max(1, votes));
        int rank = (level + power) * 8 + ((votes * 8) >> power) - 8;
        int key = emit ? (rank << 8) + threads - i : -1;
        score[i] = key;
        __syncthreads();
        if (emit) {
            int better = 0;
            #pragma unroll 8
            for (int j = 0; j < threads; ++j) better += score[j] > key;
            emit = better < 96;
        }
    }

    // Pack the winning entries in their original order.
    unsigned ballots = __ballot_sync(0xffffffffu, emit);
    if (lane == 0) mask[warp] = __popc(ballots);
    __syncthreads();
    if (i >= unique && i < 96) out[28+i] = -1;
    if (!emit) return;
    int idx = __popc(ballots & ((1u << lane) - 1));
    for (int j = 0; j < warp; ++j) idx += mask[j];
    int cnt = 0;
    for (int j = level; j <= length; ++j) cnt += hist[j];
    int bin = (cnt >= 4) + (cnt >= 10) + (cnt >= 24) + (cnt >= 48)
            + (cnt >= 96) + (cnt >= 192) + (cnt >= 384);
    int gap = min(3, length - level) - 1;
    int l = min(level, 7);
    int bucket = (gap < 0 ? 24 + l : l * 3 + gap) * 8 + bin;
    int v = strongest[slot];
    int e = 31 - __clz(v);
    int vbin = v <= 16 ? v - 1 : min(31, 16 + (e - 4) * 3 + ((v * 3) >> e) - 3);
    int agreement = 0;
    #pragma unroll
    for (int j = 0; j < 20; ++j) agreement |= in[j] == id;
    int group = bucket * 64 + vbin * 2 + agreement;
    out[28+idx] = (group << 16) | id;
}
"""


class VoteCounter:
    def __init__(self):
        self.kernel = torch.cuda._compile_kernel(_SOURCE, "votes", compute_capability="90")

    def __call__(self, raw):
        n = len(raw)
        assert raw.is_cuda and raw.is_contiguous() and raw.dtype == torch.int32 and raw.shape == (n, 220)
        ids = raw.new_empty((n, 156))
        if n:
            self.kernel((n, 1, 1), (160, 1, 1), (raw, ids), shared_mem=0)
        return ids
