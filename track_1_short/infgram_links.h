#pragma once

#pragma pack(push, 1)
struct Link {
    static constexpr int cap = 64;
    uint16_t id;
    uint8_t length;
};
#pragma pack(pop)
static_assert(sizeof(Link) == 3);

// Compare up to 16 uint16 tokens per iteration without reading beyond
// the shorter suffix. Used both when building links and resolving long ties.
inline int prefix_length(const uint16_t *a, const uint16_t *b, int n) {
    int i = 0;
#ifdef __AVX2__
    for (; i + 16 <= n; i += 16) {
        auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a + i));
        auto y = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b + i));
        unsigned differs = ~unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi16(x, y)));
        if (differs) return i + __builtin_ctz(differs) / 2;
    }
#endif
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// A compact view of suffix-array order. Link i is the continuation at rank i
// and its common prefix length with rank i-1, capped at 64 tokens. No queries
// or model state are inputs to this table.
extern "C" int build_links(const uint16_t *tokens, const uint8_t *table, i64 count, int width,
                            i64 start, i64 end, int threads, Link *output, uint8_t *inverse, int inverse_width) {
    if (inverse && inverse_width != 3 && inverse_width != 4) return 1;
    if (start < 0 || start > end || end > count || width < 1 || width > 8) return 1;
    auto offset = [&](i64 rank) {
        uint64_t bytes = 0;
        if (width == 5) std::memcpy(&bytes, table + rank * 5, 5);
        else std::memcpy(&bytes, table + rank * width, width);
        return (bytes & 1) || bytes / 2 >= uint64_t(count) ? i64(-1) : i64(bytes / 2);
    };
    constexpr int chunk = 8192, lanes = 64;
    int failed = 0;
    #pragma omp parallel for schedule(dynamic, 16) num_threads(threads) reduction(|:failed)
    for (i64 first = start; first < end; first += chunk) {
        i64 prev = offset(std::max<i64>(first - 1, 0));
        if (prev < 0) {failed = 1; continue;}
        const i64 stop = std::min(end, first + chunk);
        i64 locations[lanes];
        for (i64 base = first; base < stop; base += lanes) {
            int active = std::min<i64>(stop - base, lanes);
            for (int j = 0; j < active; ++j) {
                i64 pos = offset(base + j);
                if (pos < 0) {failed = 1; pos = 0;}
                __builtin_prefetch(tokens + pos - (pos > 0));
                if (pos + 16 < count) __builtin_prefetch(tokens + pos + 16);
                if (inverse) __builtin_prefetch(inverse + inverse_width * pos, 1);
                locations[j] = pos;
            }
            for (int j = 0; j < active; ++j) {
                i64 rank = base + j, pos = locations[j];
                int n = std::min<i64>(Link::cap, count - std::max(prev, pos));
                int l = prefix_length(tokens + prev, tokens + pos, n);
                // Verify the prefix-order assumption before allowing range minima.
                if (rank > 0) {
                    if (l < n) {
                        if (__builtin_bswap16(tokens[prev + l]) > __builtin_bswap16(tokens[pos + l])) failed |= 2;
                    } else if (l < Link::cap && pos > prev) failed |= 2;
                }
                uint16_t id = pos == 0 ? 65535 : tokens[pos - 1];
                if (id == 65535) id = 50256;
                else if (id > 50256) failed |= 4;
                // The inverse is optional. It only ever suggests a rank:
                // extension verifies it with the original suffix array.
                if (inverse) {
                    if (inverse_width == 3) {
                        // Each suffix has its own three bytes. Even a malformed
                        // table with duplicate offsets cannot race on a store.
                        for (int k = 0; k < 3; ++k)
                            __atomic_store_n(inverse + 3 * pos + k, uint8_t(rank >> (8 * k)), __ATOMIC_RELAXED);
                    } else {
                        __atomic_store_n(reinterpret_cast<uint32_t *>(inverse) + pos, uint32_t(rank), __ATOMIC_RELAXED);
                    }
                }
                output[rank] = {id, uint8_t(rank > 0 ? l : 0)};
                prev = pos;
            }
        }
    }
    return failed;
}

// Each interior boundary of a k-token match interval has LCP >= k.
// Index minima over blocks of 32 boundaries, then 16 blocks, and so on.
// A large interval can be crossed without another suffix-array search.
struct Minima {
    static constexpr int base = 32, fanout = 16;
    const uint8_t *data;
    i64 count;

    template<int direction>
    i64 edge(const Link *links, i64 first, int length) const {
        // Cursor is one past the next boundary on the left, or exactly
        // the next boundary on the right. A block always lies on one side.
        i64 cursor = first + 1;
        auto fits = [&](i64 w) { return direction > 0 ? cursor + w <= count : cursor >= w; };
        auto pos = [&](i64 w) { return direction > 0 ? cursor : cursor - w; };
        while (cursor % base && fits(1)) {
            if (links[pos(1)].length < length) return pos(1);
            cursor += direction;
        }
        int shift = 5;
        i64 width = base;
        const uint8_t *level = data;
        // Ascend as soon as a full, aligned parent block is available.
        while (fits(width) && level[pos(width) >> shift] >= length) {
            cursor += direction * width;
            if ((cursor & (width * fanout - 1)) == 0) {
                level += count >> shift;
                shift += 4;
                width *= fanout;
            }
        }
        // Refine the first block crossing the boundary.
        while (width > base) {
            width /= fanout;
            shift -= 4;
            level -= count >> shift;
            while (fits(width) && level[pos(width) >> shift] >= length) cursor += direction * width;
        }
        while (fits(1)) {
            if (links[pos(1)].length < length) return pos(1);
            cursor += direction;
        }
        return direction > 0 ? count : 0;
    }
};

extern "C" void build_minima(const Link *links, i64 count, int threads, uint8_t *out) {
    // The sum of all complete levels is at most count / 30 bytes.
    i64 n = count / Minima::base;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (i64 i = 0; i < n; ++i) {
        uint8_t best = Link::cap;
        #pragma omp simd reduction(min:best)
        for (int j = 0; j < Minima::base; ++j) best = std::min(best, links[i * Minima::base + j].length);
        out[i] = best;
    }
    while (n >= Minima::fanout) {
        uint8_t *next = out + n;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (i64 i = 0; i < n / Minima::fanout; ++i) {
            const auto *block = out + Minima::fanout * i;
            next[i] = *std::min_element(block, block + Minima::fanout);
        }
        out = next;
        n /= Minima::fanout;
    }
}
