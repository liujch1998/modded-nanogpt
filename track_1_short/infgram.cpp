// Single-shard reversed GPT-2 index. Suffixes are ordered by bytes, not token IDs.
// See allenai/OLMo (liujch1998/wolf), infini_gram/infini_gram.h, ntd_dense.
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include <numeric>
#include <vector>

using i64 = int64_t;
// Populate this rank's page tables while sharing the file cache across ranks.
// Unlike WILLNEED, POPULATE_READ waits for the pages to become readable.
extern "C" int preload(const uint8_t *data, size_t bytes) {
#ifdef MADV_POPULATE_READ
    if (madvise(const_cast<uint8_t *>(data), bytes, MADV_POPULATE_READ) == 0)
        return 0;
    if (errno != EINVAL && errno != ENOSYS) return errno;
#endif
    // Older kernels lack POPULATE_READ. Force one read per page, including the tail.
    const volatile uint8_t *p = data;
    const size_t stride = getpagesize();
    for (size_t i = 0; i < bytes; i += stride) (void)p[i];
    return 0;
}

extern "C" i64 resident_pages(void *data, size_t bytes) {
    const size_t stride = getpagesize();
    std::vector<unsigned char> state((bytes + stride - 1) / stride);
    if (mincore(data, bytes, state.data()) != 0) return -errno;
    return std::count_if(state.begin(), state.end(), [](unsigned char v) { return v & 1; });
}

struct Range {
    i64 lo, hi;
    i64 size() const { return hi - lo; }
};

struct Index {
    const uint16_t *tokens;
    const uint8_t *table;
    i64 count;
    int width;

    i64 offset(i64 rank) const {
        uint64_t bytes = 0;
        std::memcpy(&bytes, table + rank * width, width);
        return bytes % 2 || bytes / 2 >= uint64_t(count) ? -1 : i64(bytes / 2);
    }

    // Each reversed query starts at its own token and ends at the segment start.
    // Locate several insertion points in lockstep. Separate the two dependent
    // loads (suffix offset, then token bytes) so other lanes can make progress.
    static constexpr int lanes = 8;
    struct Search {
        const uint16_t *query;
        int length;
        i64 lo, hi, mid, pos;
    };

    bool locate(Search *batch, int active) const {
        for (;;) {
            bool pending = false;
            for (int j = 0; j < active; ++j) {
                auto &s = batch[j];
                if (s.lo == s.hi) continue;
                pending = true;
                s.mid = (s.lo + s.hi) / 2;
                __builtin_prefetch(table + width * s.mid);
            }
            if (!pending) return true;
            for (int j = 0; j < active; ++j) {
                auto &s = batch[j];
                if (s.lo == s.hi) continue;
                s.pos = offset(s.mid);
                if (s.pos < 0) return false;
                __builtin_prefetch(tokens + s.pos);
            }
            for (int j = 0; j < active; ++j) {
                auto &s = batch[j];
                if (s.lo == s.hi) continue;
                i64 n = std::min<i64>(count - s.pos, s.length);
                int cmp = std::memcmp(tokens + s.pos, s.query, n * 2);
                if (cmp < 0 || (!cmp && n < s.length)) s.lo = s.mid + 1;
                else s.hi = s.mid;
            }
        }
    }

    // Outside a matching interval, common prefix lengths can only decrease
    // in either direction. The closest neighbors determine the next retry.
    int common(i64 rank, const Search &s) const {
        if (rank < 0 || rank >= count) return 0;
        i64 pos = offset(rank);
        if (pos < 0) return -1;
        int n = std::min<i64>(count - pos, s.length);
        int i = 0;
        while (i < n && tokens[pos + i] == s.query[i]) ++i;
        return i;
    }

    // The first neighbor is known to match. Probe exponentially farther out,
    // then bisect only the unknown fringe, never the interval already found.
    i64 extent(i64 first, int direction, const uint16_t *query, int length) const {
        i64 good = 0, limit = direction > 0 ? count - first : first + 1;
        i64 bad = limit;
        for (i64 distance = 1; distance < bad; distance *= 2) {
            i64 pos = offset(first + direction * distance);
            if (pos < 0) return -1;
            if (count - pos < length || std::memcmp(tokens + pos, query, length * 2)) {
                bad = distance;
                break;
            }
            good = distance;
        }
        while (bad - good > 1) {
            i64 mid = (good + bad) / 2;
            i64 pos = offset(first + direction * mid);
            if (pos < 0) return -1;
            if (count - pos >= length && !std::memcmp(tokens + pos, query, length * 2))
                good = mid;
            else bad = mid;
        }
        return bad;
    }

    bool sample(const Search &s, int method, int support, int min_count, int *out) const {
        Range matches{s.lo, s.lo}, skip{};
        while (matches.size() < min_count) {
            // The old interval contains exactly the matches of the next
            // longer context, even when several absent lengths are skipped.
            skip = matches;
            int left = common(matches.lo - 1, s), right = common(matches.hi, s);
            if (left < 0 || right < 0) return false;
            int length = std::max(left, right);
            if (!length) {
                matches = {0, count};
                break;
            }
            if (left == length) {
                i64 extra = extent(matches.lo - 1, -1, s.query, length);
                if (extra < 0) return false;
                matches.lo -= extra;
            }
            if (right == length) {
                i64 extra = extent(matches.hi, 1, s.query, length);
                if (extra < 0) return false;
                matches.hi += extra;
            }
        }
        if (method == 2) skip = {matches.hi, matches.hi};
        i64 n = matches.size() - skip.size();
        if (n <= 0) return false;
        for (int k = 0; k < support; ++k) {
            i64 rank = matches.lo + (n * k + n / 2) / support;
            if (rank >= skip.lo) rank += skip.size();
            i64 p = offset(rank);
            if (p < 0) return false;
            int id = p == 0 ? 65535 : tokens[p - 1];
            if (id > 50256 && id != 65535) return false;
            *out++ = id == 65535 ? 50256 : id;
        }
        return true;
    }

    bool segment(const int *input, int length, int method, int support, int min_count, int *out) const {
        std::vector<uint16_t> reversed(input, input + length);
        std::reverse(reversed.begin(), reversed.end());
        for (int base = 0; base < length; base += lanes) {
            Search batch[lanes];
            int active = std::min(lanes, length - base);
            for (int j = 0; j < active; ++j) {
                int end = base + j + 1;
                batch[j] = {reversed.data() + length - end, end, 0, count, 0, 0};
            }
            if (!locate(batch, active)) return false;
            for (int j = 0; j < active; ++j) {
                if (!sample(batch[j], method, support, min_count, out)) return false;
                out += support;
            }
        }
        return true;
    }
};

extern "C" int lookup(const uint16_t *tokens, const uint8_t *table, i64 count, int width,
                      const int *inputs, const int *bounds, int segments, int method,
                      int support, int min_count, int threads, int *output) {
    Index index{tokens, table, count, width};
    // Schedule long segments first to reduce the wait for the last worker.
    // Only the work queue is reordered. Reads and writes use the packed offsets.
    std::vector<int> order(segments);
    std::iota(order.begin(), order.end(), 0);
    auto length = [bounds](int s) { return bounds[s + 1] - bounds[s]; };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return length(a) > length(b);
    });

    int failed = 0;
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1) reduction(|:failed)
    for (int j = 0; j < segments; ++j) {
        int s = order[j], begin = bounds[s], len = length(s);
        if (len)
            failed |= !index.segment(inputs + begin, len, method, support, min_count,
                                     output + i64(begin) * support);
    }
    return failed;
}

// Async workers already run in parallel. Never launch a nested OpenMP team here.
extern "C" int lookup_segment(const uint16_t *tokens, const uint8_t *table, i64 count, int width,
                              const int *inputs, int length, int method, int support,
                              int min_count, int *output) {
    Index index{tokens, table, count, width};
    return !index.segment(inputs, length, method, support, min_count, output);
}
