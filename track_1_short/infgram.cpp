// Single-shard reversed GPT-2 index. Suffixes are ordered by bytes, not token IDs.
// See allenai/OLMo (liujch1998/wolf), infini_gram/infini_gram.h, ntd_dense.
#include <algorithm>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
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

// Sample the last suffix of every full block. Their prefixes have the same
// byte ordering as the full suffixes. The small lookup table maps a query's
// first three bytes to the contiguous range of possible separators.
struct Prefix {
    static constexpr i64 stride = 512;
    static constexpr unsigned buckets = 1 << 24;
    uint8_t key[16];

    static unsigned bucket(const void *start) {
        uint32_t word;
        std::memcpy(&word, start, sizeof(word));
        return __builtin_bswap32(word) >> 8;
    }

    // Keep the sampled keys aligned after the bucket boundaries in one buffer.
    static constexpr size_t header = sizeof(uint32_t) * (buckets + 4);
};

extern "C" size_t directory_bytes(i64 count) {
    return Prefix::header + sizeof(Prefix) * (count / Prefix::stride);
}

// A second, much smaller source of evidence is the current packed segment.
// Follow occurrences of the current token backwards. For a previous occurrence
// at j < t, its successor j+1 has already been read, even for overlapping copies.
class LocalHistory {
    static constexpr int bits = 11, slots = 4;
    static constexpr int max_occurrences = 96, max_match = 32;
    int last[1 << bits];
    std::vector<int> link;

public:
    explicit LocalHistory(int length) : link(length) {
        std::fill(last, last + (1 << bits), -1);
    }

    int add(const int *ids, int t, int *out) {
        unsigned bucket = (ids[t] * 2654435761u) >> (32 - bits);
        link[t] = last[bucket];
        last[bucket] = t;
        int length = 0, n = 0, distance = 0, checked = 0;
        for (int j = link[t]; j >= 0 && checked < max_occurrences; j = link[j]) {
            if (ids[j] != ids[t]) continue;  // hash collision
            ++checked;
            int k = 1;
            while (k <= j && k < max_match && ids[j - k] == ids[t - k]) ++k;
            if (k < length) continue;
            if (k > length) {
                length = k;
                n = 0;
                distance = t - j;
            }
            if (n < slots) out[n] = ids[j + 1];
            ++n;
        }
        // The sparse correction uses the nearest four ties, but the confidence
        // embedding can see whether there were more occurrences.
        for (int k = n; k < slots; ++k) out[k] = 0;
        out[slots] = length;
        out[slots + 1] = n;
        out[slots + 2] = distance;
        return checked + 1;  // occurrence count including the current input
    }
};

#include "infgram_links.h"
#include "infgram_neighbors.h"
#include "infgram_recent.h"

struct Index {
    const uint16_t *tokens;
    const uint8_t *table;
    i64 count;
    int width;
    bool match_info;
    const uint8_t *directory;
    const Link *links = nullptr;
    const uint8_t *minima = nullptr;
    const uint32_t *inverse = nullptr;

    // Extra columns are the primary match metadata, four prior continuations
    // and their matched length, multiplicity and distance to the nearest hit.
    // For the 20-sample model, append a fixed-size list of compact
    // secondary candidates and the recent vocabulary of this segment.
    // Other support sizes remain available for tests.
    int columns(int support) const {
        if (!match_info) return support;
        return support + 8 + (support == 20 ? Neighbors::keep + RecentTokens::capacity : 0);
    }

    i64 offset(i64 rank) const {
        uint64_t bytes = 0;
        std::memcpy(&bytes, table + rank * width, width);
        return bytes % 2 || bytes / 2 >= uint64_t(count) ? -1 : i64(bytes / 2);
    }

    // Count directory samples starting at this ID. Sampling once per
    // 512 suffixes gives the same coarse unigram feature in both paths.
    int frequency(unsigned id) const {
        unsigned key = __builtin_bswap16(id);
        i64 samples;
        if (directory) {
            auto *start = reinterpret_cast<const uint32_t *>(directory);
            samples = start[(key + 1) << 8] - start[key << 8];
        } else {
            auto lower = [&](unsigned value) -> i64 {
                i64 lo = 0, hi = count / Prefix::stride;
                while (lo < hi) {
                    i64 mid = lo + (hi - lo) / 2;
                    i64 pos = offset((mid + 1) * Prefix::stride - 1);
                    if (pos < 0) return -1;
                    if (__builtin_bswap16(tokens[pos]) < value) lo = mid + 1;
                    else hi = mid;
                }
                return lo;
            };
            i64 lo = lower(key), hi = lower(key + 1);
            if (lo < 0 || hi < lo) return -1;
            samples = hi - lo;
        }
        return 63 - __builtin_clzll(1 + samples);
    }

    // Each reversed query starts at its own token and ends at the segment start.
    // Locate several insertion points in lockstep. Separate the two dependent
    // loads (suffix offset, then token bytes) so other lanes can make progress.
    static constexpr int lanes = 8;
    // Some external indices only sort by a bounded prefix. The local v5
    // index has adjacent inversions on passages matching for >5000 tokens.
    // Keep the original search and its tie handling for queries beyond the
    // training segment cap. The query itself is never truncated.
    static constexpr int max_ordered_query = 2560;
    struct Search {
        const uint16_t *query;
        int length;
        i64 lo, hi, mid, pos;
        i64 unique = -1;
        int span = 0;
    };

    // A unique longest hit remains unique when extended by a matching
    // token. The next query prepends the current input to the last reversed
    // prefix, preserving the hit's side of the insertion point. A mismatch
    // resumes ordinary lookup for all remaining lanes.
    int extend(const Search &last, Search *batch, int active) const {
        if (!inverse || !links || !directory || last.unique < 0) return 0;
        i64 pos = offset(last.unique);
        auto *start = reinterpret_cast<const uint32_t *>(directory);
        int j = 0;
        while (j < active && pos > 0 && tokens[pos - 1] == batch[j].query[0]) {
            auto &s = batch[j];
            --pos;
            // Recover a 64-bit rank using the beginning of its token bucket
            // and the low 32 bits stored at this corpus position. If a bucket
            // is too large, an offset check makes us fall back to search.
            unsigned bucket = unsigned(__builtin_bswap16(s.query[0])) << 8;
            i64 base = i64(start[bucket]) * Prefix::stride;
            i64 rank = base + uint32_t(inverse[pos] - uint32_t(base));
            if (rank >= count || offset(rank) != pos) break;
            // Beyond the index's ordering guarantee, extend only when
            // the first 64 tokens already isolate this one suffix. Both
            // adjacent links must certify that there is no unresolved tie.
            if (s.length > max_ordered_query &&
                (last.span + j + 1 < Link::cap || links[rank].length == Link::cap ||
                 (rank + 1 < count && links[rank + 1].length == Link::cap))) break;
            s.lo = s.hi = rank + (last.unique < last.lo);
            s.unique = rank;
            s.span = last.span + j + 1;
            __builtin_prefetch(links + rank);
            if (match_info && rank >= 42 && rank + 42 < count) {
                // The two nearest cache lines on each side contain most
                // of the additional votes for a small match interval.
                for (int d : {21, 42}) {
                    __builtin_prefetch(links + rank - d);
                    __builtin_prefetch(links + rank + d);
                }
            }
            ++j;
        }
        return j;
    }

    // Narrow each insertion point to one block, then use the original exact
    // search inside that block. Short queries never read past their own prefix.
    bool bracket(Search *batch, int active) const {
        if (batch[active - 1].length > max_ordered_query) return true;
        if (!directory || batch[0].length <= int(sizeof(Prefix) / 2)) return true;
        auto *start = reinterpret_cast<const uint32_t *>(directory);
        auto *keys = reinterpret_cast<const Prefix *>(directory + Prefix::header);
        for (int j = 0; j < active; ++j) {
            auto &s = batch[j];
            unsigned b = Prefix::bucket(s.query);
            s.lo = start[b];
            s.hi = start[b + 1];
        }
        for (;;) {
            bool pending = false;
            for (int j = 0; j < active; ++j) {
                auto &s = batch[j];
                if (s.lo == s.hi) continue;
                pending = true;
                s.mid = (s.lo + s.hi) / 2;
                __builtin_prefetch(keys + s.mid);
            }
            if (!pending) break;
            for (int j = 0; j < active; ++j) {
                auto &s = batch[j];
                if (s.lo == s.hi) continue;
                int cmp = std::memcmp(keys[s.mid].key, s.query, sizeof(Prefix));
                // Equal keys include zero-padded suffixes at the end of the
                // corpus. The actual suffix length breaks those ties too.
                if (cmp == 0) {
                    i64 pos = offset((s.mid + 1) * Prefix::stride - 1);
                    if (pos < 0) return false;
                    i64 n = std::min<i64>(count - pos, s.length);
                    cmp = std::memcmp(tokens + pos, s.query, n * 2);
                    if (!cmp && n < s.length) cmp = -1;
                }
                if (cmp < 0) s.lo = s.mid + 1;
                else s.hi = s.mid;
            }
        }
        for (int j = 0; j < active; ++j) {
            auto &s = batch[j];
            s.lo *= Prefix::stride;
            s.hi = std::min(count, s.lo + Prefix::stride - 1);
        }
        return true;
    }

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
        return prefix_length(tokens + pos, s.query, n);
    }

    // The first neighbor is known to match. Probe exponentially farther out,
    // then bisect only the unknown fringe, never the interval already found.
    i64 extent(i64 first, int direction, const uint16_t *query, int length) const {
        i64 good = 0, limit = direction > 0 ? count - first : first + 1;
        // A range of adjacent suffixes shares the shortest of the
        // intervening common prefixes. Index the minima to skip entire blocks.
        if (minima && length <= Link::cap) {
            Minima ranges{minima, count};
            if (direction > 0) return ranges.edge<1>(links, first, length) - first;
            return first + 1 - ranges.edge<-1>(links, first, length);
        }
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

    // With a minimum count of two, the second longest common prefix
    // determines the answer. On either side of the insertion point only the
    // nearest two suffixes can win. One unique longer hit is excluded by
    // method 5. Expand only the sides that might contain additional matches.
    bool nearest_two(Search &s, Range &matches, Range &skip, int &length) const {
        int n[4];
        if (s.unique < 0) {
            n[1] = common(s.lo - 1, s);
            n[2] = common(s.lo, s);
        } else {
            // One neighbor is the known unique hit. Recover the other
            // from its common prefix with that hit, unless the link is capped.
            bool left = s.unique < s.lo;
            int adjacent = s.lo == 0 || s.lo == count ? 0 : links[s.lo].length;
            n[1] = left ? s.span : adjacent == Link::cap ? common(s.lo - 1, s) : adjacent;
            n[2] = !left ? s.span : adjacent == Link::cap ? common(s.lo, s) : adjacent;
            s.unique = -1;
        }
        if (n[1] < 0 || n[2] < 0) return false;
        // Recover the two outer lengths via adjacent links. A capped
        // length is only a lower bound, so resolve those ties directly.
        n[0] = n[3] = Link::cap;
        if (links) {
            n[0] = s.lo < 2 ? 0 : std::min(n[1], int(links[s.lo - 1].length));
            n[3] = s.lo + 1 >= count ? 0 : std::min(n[2], int(links[s.lo + 1].length));
        }
        if (n[0] == Link::cap) n[0] = common(s.lo - 2, s);
        if (n[3] == Link::cap) n[3] = common(s.lo + 1, s);
        if (n[0] < 0 || n[3] < 0) return false;
        // If the observed lengths contradict sorted order, let the ordinary
        // range expansion handle it. Returning with an empty interval retries.
        if (n[0] > n[1] || n[3] > n[2]) return true;
        length = std::max({n[0], std::min(n[1], n[2]), n[3]});
        if (std::max(n[1], n[2]) > length) {
            i64 rank = n[1] > n[2] ? s.lo - 1 : s.lo;
            skip = {rank, rank + 1};
            s.unique = rank;
            s.span = std::max(n[1], n[2]);
        }
        if (!length) {
            matches = {0, count};
            return true;
        }
        if (n[1] >= length) --matches.lo;
        if (n[2] >= length) ++matches.hi;
        if (n[0] >= length) {
            i64 extra = extent(s.lo - 2, -1, s.query, length);
            if (extra < 0) return false;
            matches.lo -= extra;
        }
        if (n[3] >= length) {
            i64 extra = extent(s.lo + 1, 1, s.query, length);
            if (extra < 0) return false;
            matches.hi += extra;
        }
        return true;
    }

    int continuation(i64 pos) const {
        int id = pos == 0 ? 65535 : tokens[pos - 1];
        return id == 65535 ? 50256 : id;
    }

    // The 20 equally spaced samples may repeat a suffix. Load its token just
    // once, prefetching table offsets before the dependent token reads.
    bool sample20(Range matches, Range skip, i64 n, int *out) const {
        i64 ranks[20], positions[20];
        int ids[20], size = std::min<i64>(n, 20);
        for (int k = 0; k < size; ++k) {
            i64 rank = matches.lo + (n <= 20 ? k : (n * k + n / 2) / 20);
            if (rank >= skip.lo) rank += skip.size();
            ranks[k] = rank;
            if (links) __builtin_prefetch(links + rank);
            else __builtin_prefetch(table + rank * width);
        }
        if (links) {
            for (int k = 0; k < size; ++k) ids[k] = links[ranks[k]].id;
        } else {
            for (int k = 0; k < size; ++k) {
                i64 pos = offset(ranks[k]);
                if (pos < 0) return false;
                positions[k] = pos;
                if (pos > 0) __builtin_prefetch(tokens + pos - 1);
            }
            for (int k = 0; k < size; ++k) {
                ids[k] = continuation(positions[k]);
                if (ids[k] > 50256) return false;
            }
        }
        if (size == 20) std::copy(ids, ids + 20, out);
        else if (size == 1) std::fill(out, out + 20, ids[0]);
        else for (int k = 0; k < 20; ++k) out[k] = ids[(size * k + size / 2) / 20];
        return true;
    }

    // Spend the sample budget first on the highest order when the original
    // 20 votes don't cover it. The omitted method-5 occurrence stays excluded.
    // Any remaining slots scan progressively shorter matches on both sides.
    bool neighbors(const Search &s, Range matches, Range skip, int length, const int *primary, int *out) const {
        if (!length || length > Link::cap) {
            std::fill_n(out, Neighbors::keep, -1);
            return true;
        }
        Neighbors result;
        i64 available = matches.size() - skip.size();
        int take = available > 20 ? std::min<i64>(available, Neighbors::scan) : 0;
        if (take) {
            i64 ranks[Neighbors::scan];
            for (int j = 0; j < take; ++j) {
                // A contiguous sample needs no division.
                i64 rank = matches.lo + (take == available ? j : (available * j + available / 2) / Neighbors::scan);
                if (rank >= skip.lo) rank += skip.size();
                if (links) __builtin_prefetch(links + rank);
                ranks[j] = rank;
            }
            for (int j = 0; j < take; ++j) {
                if (links) {
                    result.add(links[ranks[j]].id, length);
                } else {
                    i64 pos = offset(ranks[j]);
                    if (pos < 0) return false;
                    int id = continuation(pos);
                    if (id > 50256) return false;
                    result.add(id, length);
                }
            }
        }
        int rest = Neighbors::scan - take;
        int left = length, right = length;
        if (links && length > 1 && matches.lo >= (rest + 1) / 2 && matches.hi + rest / 2 <= count) {
            // Alternate left/right votes in the same order as the scalar
            // fallback. Equal scores break ties by order of first appearance.
            auto before = links + matches.lo;
            auto after = links + matches.hi;
            for (int i = 0; i < rest / 2; i += 20) {
                __builtin_prefetch(before - 1 - i);
                __builtin_prefetch(after + i);
            }
            for (int i = 0; i < rest / 2; ++i) {
                left = std::min(left, int(before[-i].length));
                right = std::min(right, int(after[i].length));
                if (left && left < length) result.add(before[-1 - i].id, left);
                if (right && right < length) result.add(after[i].id, right);
            }
            if (rest % 2) {
                left = std::min(left, int(before[-rest / 2].length));
                if (left && left < length) result.add(before[-1 - rest / 2].id, left);
            }
        } else {
            for (int j = 0; j < rest && length > 1 && (left || right); ++j) {
                bool before = (j & 1) == 0;
                i64 rank = before ? matches.lo - 1 - j / 2 : matches.hi + j / 2;
                int &level = before ? left : right;
                if (rank < 0 || rank >= count) level = 0;
                if (!level) continue;
                if (links) {
                    level = std::min(level, int(links[rank + before].length));
                    if (level && level < length) result.add(links[rank].id, level);
                } else {
                    // Also used during warmup while the links are being built.
                    level = common(rank, s);
                    if (level < 0) return false;
                    if (!level || level >= length) continue;
                    int id = continuation(offset(rank));
                    if (id > 50256) return false;
                    result.add(id, level);
                }
            }
        }
        result.write(length, primary, out);
        return true;
    }

    bool sample(Search &s, int method, int support, int min_count, int *out) const {
        Range matches{s.lo, s.lo}, skip{};
        int length = 0;
        if (min_count == 2 && (s.length <= max_ordered_query || s.unique >= 0)) {
            if (!nearest_two(s, matches, skip, length)) return false;
        }
        while (matches.size() < min_count) {
            // The old interval contains exactly the matches of the next
            // longer context, even when several absent lengths are skipped.
            if (matches.size() == 1 && min_count == 2 && s.length > max_ordered_query) {
                s.unique = matches.lo;
                s.span = length;
            }
            skip = matches;
            int left = common(matches.lo - 1, s), right = common(matches.hi, s);
            if (left < 0 || right < 0) return false;
            length = std::max(left, right);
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
        // The first metadata column indexes the confidence table by matched tokens
        // and available occurrences after exclusion. Neither uses the target.
        if (match_info) out[support] = std::min(length, 64) * 33 + std::min<i64>(n, 32);
        if (support == 20) {
            if (!sample20(matches, skip, n, out)) return false;
            return !match_info || neighbors(s, matches, skip, length, out, out + 28);
        }
        for (int k = 0; k < support; ++k) {
            i64 rank = matches.lo + (n * k + n / 2) / support;
            if (rank >= skip.lo) rank += skip.size();
            i64 p = offset(rank);
            if (p < 0) return false;
            int id = continuation(p);
            if (id > 50256) return false;
            *out++ = id;
        }
        return true;
    }

    bool segment(const int *input, int length, int method, int support, int min_count, int *out,
                 int from = 0, int stop = 0) const {
        // A job writes search results only in [from, stop). Keep the whole
        // input prefix available to every query, including the first in a job.
        if (!stop) stop = length;
        std::vector<uint16_t> reversed(input, input + stop);
        std::reverse(reversed.begin(), reversed.end());
        int *begin = out;
        out += i64(from) * columns(support);
        Search last{};
        for (int base = from; base < stop; base += lanes) {
            Search batch[lanes];
            int active = std::min(lanes, stop - base);
            for (int j = 0; j < active; ++j) {
                int end = base + j + 1;
                batch[j] = {reversed.data() + stop - end, end, 0, count, 0, 0};
            }
            int known = extend(last, batch, active);
            if (known < active && (!bracket(batch + known, active - known) ||
                                   !locate(batch + known, active - known))) return false;
            if (min_count == 2) {
                for (int j = known; j < active; ++j) {
                    i64 lo = batch[j].lo;
                    for (i64 rank = std::max<i64>(0, lo - 2); rank < std::min(lo + 2, count); ++rank) {
                        if (links) {
                            __builtin_prefetch(links + rank);
                            if (rank == lo - 2 || rank == lo + 1) continue;
                        }
                        i64 pos = offset(rank);
                        if (pos < 0) return false;
                        __builtin_prefetch(tokens + pos);
                    }
                }
            }
            for (int j = 0; j < active; ++j) {
                if (!sample(batch[j], method, support, min_count, out)) return false;
                out += columns(support);
            }
            last = batch[active - 1];
        }
        // One pass in the first job owns all history columns. Other jobs
        // only write the disjoint primary, confidence and neighbor columns.
        if (match_info && from == 0) {
            LocalHistory history(length);
            RecentTokens recent;
            for (int t = 0; t < length; ++t) {
                int *row = begin + i64(t) * columns(support);
                int occurrences = history.add(input, t, row + support + 1);
                if (support == 20) {
                    int freq = frequency(input[t]);
                    if (freq < 0) return false;
                    recent.update(input, t, occurrences, freq, row + 28 + Neighbors::keep);
                }
            }
        }
        return true;
    }
};

// The caller owns the directory and both index mappings. Nothing here depends
// on the training or validation queries. Build once as part of index preload.
extern "C" int build_directory(const uint16_t *tokens, const uint8_t *table, i64 count,
                               int width, int threads, uint8_t *storage) {
    Index index{tokens, table, count, width, false, nullptr};
    auto *start = reinterpret_cast<uint32_t *>(storage);
    auto *keys = reinterpret_cast<Prefix *>(storage + Prefix::header);
    i64 n = count / Prefix::stride;
    if (n > UINT32_MAX) return -1;
    int failed = 0;
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(|:failed)
    for (i64 i = 0; i < n; ++i) {
        i64 pos = index.offset((i + 1) * Prefix::stride - 1);
        if (pos < 0) {
            failed = 1;
            continue;
        }
        auto &key = keys[i].key;
        i64 bytes = std::min<i64>(sizeof(key), 2 * (count - pos));
        if (bytes < i64(sizeof(key))) std::memset(key, 0, sizeof(key));
        std::memcpy(key, tokens + pos, bytes);
    }
    if (failed) return -1;
    unsigned next = 0;
    for (i64 i = 0; i < n; ++i) {
        unsigned b = Prefix::bucket(keys[i].key);
        while (next <= b) start[next++] = i;
    }
    while (next <= Prefix::buckets) start[next++] = n;
    return 0;
}

extern "C" int lookup(const uint16_t *tokens, const uint8_t *table, i64 count, int width,
                      const int *inputs, const int *bounds, int segments, int method,
                      int support, int min_count, int threads, int match_info, const uint8_t *directory, const Link *links, const uint8_t *minima,
                      const uint32_t *inverse, int *output) {
    Index index{tokens, table, count, width, match_info != 0, directory, links, minima, inverse};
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
                                     output + i64(begin) * index.columns(support));
    }
    return failed;
}

// Async workers already run in parallel. Never launch a nested OpenMP team here.
extern "C" int lookup_segment(const uint16_t *tokens, const uint8_t *table, i64 count, int width,
                              const int *inputs, int length, int method, int support,
                              int min_count, int match_info, const uint8_t *directory, const Link *links, const uint8_t *minima,
                      const uint32_t *inverse, int *output) {
    Index index{tokens, table, count, width, match_info != 0, directory, links, minima, inverse};
    return !index.segment(inputs, length, method, support, min_count, output);
}

#include "infgram_pool.h"
