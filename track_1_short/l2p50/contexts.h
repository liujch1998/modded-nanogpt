#pragma once

// The scorer gets four suffix histograms and up to three sets of individual
// votes. Each vote includes the similarity of the context BEFORE the suffix.
// See context.py for the corresponding GPU unpack and aggregation.
struct ContextVotes {
    static constexpr int samples = 128;
    static constexpr int span = 64;
    static constexpr int orders = 4;
    static constexpr int summary = 4 + 48;
    static constexpr int horizon = 16;
    static constexpr int lanes = 128;
    static constexpr int capacity[] = {samples, 88, 48, 0};
    static constexpr int start[] = {0, samples, samples + 88, samples + 88 + 48};
    static constexpr int reference = orders * summary + start[3] * 2;
    static constexpr int columns = reference + (1 + horizon / 2) * lanes;
    static_assert(horizon % 2 == 0);

    // Keep only the nearest occurrence of each word in the reversed query.
    // The four bytes contain presence, rarity, recency-weighted
    // rarity, and distance plus one (zero means absent).
    struct History {
        uint32_t token[65536];

        template<class Index>
        int start(const Index &index, const uint16_t *q, int available) {
            int length = 0;
            while (length < available && length < span && q[length] < 50256) ++length;
            for (int j = length - 1; j >= 0; --j) {
                unsigned w = q[j];
                unsigned v = index.rarity(w);
                token[w] = ((j + 1u) << 24) | ((1 + (j < 16) + (j < 48)) * v << 16) | (v << 8) | 1;
            }
            return length;
        }

        void finish(const uint16_t *q, int length) {
            for (int j = 0; j < length; ++j) token[q[j]] = 0;
        }
    };

    // Accumulate counts (7 bits), rarity (11 bits) and recency-weighted
    // rarity (14 bits) in a single addition. Stop at document boundaries.
    static void overlap(const uint32_t *dict, const uint16_t *prefix, int n, int id, int *out) {
        static_assert(span < 128 && 21 * span < 2048 && 63 * span < 16384);
        uint32_t packed = 0, phrase = 0;
        int length = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        __m512i sums = _mm512_setzero_si512(), pairs = _mm512_setzero_si512(), prev = _mm512_setzero_si512();
        for (int i = 0; i < n; i += 16) {
            __mmask16 mask = n - i >= 16 ? 0xffff : (1u << (n - i)) - 1;
            auto in = _mm256_maskz_loadu_epi16(mask, prefix + i);
            auto words = _mm512_cvtepu16_epi32(in);
            unsigned boundary = _mm512_cmpge_epu32_mask(words, _mm512_set1_epi32(50256)) | (~mask & 0xffffu);
            int k = __builtin_ctz(boundary | 65536u);
            length += k;
            auto code = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), (1u << k) - 1, words, dict, 4);
            auto age = _mm512_srli_epi32(code, 24);
            auto prior = _mm512_alignr_epi32(age, prev, 15);
            prev = age;
            // A pair of adjacent reference tokens also occur together in the query.
            auto good = _mm512_cmpeq_epu32_mask(age, _mm512_add_epi32(prior, _mm512_set1_epi32(1))) &
                        _mm512_cmpgt_epi32_mask(prior, _mm512_setzero_si512());
            auto rare = _mm512_and_si512(_mm512_srli_epi32(code, 8), _mm512_set1_epi32(255));
            auto weight = _mm512_and_si512(_mm512_srli_epi32(code, 16), _mm512_set1_epi32(255));
            if (i >= 16) weight = _mm512_min_epu32(weight, i >= 48 ? rare : _mm512_add_epi32(rare, rare));
            auto cnt = _mm512_and_si512(code, _mm512_set1_epi32(1));
            sums = _mm512_add_epi32(sums, _mm512_or_si512(cnt, _mm512_or_si512(
                    _mm512_slli_epi32(rare, 7), _mm512_slli_epi32(weight, 18))));
            pairs = _mm512_mask_add_epi32(pairs, good, pairs, rare);
            if (k < 16) break;
        }
        packed = _mm512_reduce_add_epi32(sums);
        phrase = _mm512_reduce_add_epi32(pairs);
#else
        unsigned prev = 0;
        while (length < n && prefix[length] < 50256) {
            unsigned w = dict[prefix[length]];
            unsigned age = w >> 24, r = (w >> 8) & 255;
            auto weight = std::min((w >> 16) & 255, (1u + (length < 16) + (length < 48)) * r);
            packed += (w & 1) + (r << 7) + (weight << 18);
            if (prev > 0 && age == prev + 1) phrase += r;
            prev = age;
            ++length;
        }
#endif
        out[0] = id | (length << 16) | (std::min(255u, phrase) << 23);
        out[1] = packed;
    }

    template<class Index, class Search>
    static bool collect(const Index &index, const Search &s, Range matches, Range skip, int length, int *out) {
        constexpr int keep = summary - 4, main_scan = 96, extra_scan = 48;
        static_assert(main_scan >= extra_scan && main_scan % 8 == 0 && extra_scan % 8 == 0);
        if (!length || length > Link::cap) {
            std::fill_n(out, columns, -1);
            return true;
        }
        thread_local uint16_t votes[50304]{};
        thread_local History memory{};
        int words[main_scan];
        // Interleave independent memory reads from all orders. Look up
        // ranks first, then offsets, then the actual token spans.
        struct Sample {
            int length, take, want;
            i64 population;
            i64 ranks[main_scan], loc[samples];
        };
        Sample plan[orders];
        // Expand only the matching interval. The very same excluded rank
        // stays excluded at every order, in both sampling schemes.
        auto get_rank = [&](i64 idx) {
            i64 r = matches.lo + idx;
            return r + (r >= skip.lo ? skip.size() : 0);
        };
        auto tokens = index.tokens;
        auto links = index.links;
        int len = length, used = 0;
        int *refs = out + reference;
        for (int level = 0; level < orders; ++level) {
            if (level > 0 && len) {
                // Step to the next distinct set of matches. The first
                // suffixes outside the interval determine its new order.
                int left = matches.lo == 0 ? 0 : links ? links[matches.lo].length : index.common(matches.lo - 1, s);
                int right = matches.hi == index.count ? 0 : links ? links[matches.hi].length : index.common(matches.hi, s);
                if (left < 0 || right < 0) return false;
                len = std::min(len - 1, std::max(left, right));
            }
            int *hist = out + level * summary;
            int *extra = out + orders * summary + start[level] * 2;
            auto &item = plan[level];
            item.length = len;
            if (len <= 0) {
                std::fill_n(hist, summary, -1);
                if (level < 3) std::fill_n(extra, capacity[level] * 2, -1);
                continue;
            }
            if (level > 0) {
                i64 left = index.extent(matches.lo, -1, s.query, len);
                i64 right = index.extent(matches.hi - 1, 1, s.query, len);
                if (left <= 0 || right <= 0) return false;
                matches.lo -= left - 1;
                matches.hi += right - 1;
            }
            i64 n = matches.size() - skip.size();
            int budget = level == 0 ? 128 : level == 1 ? 56 : level == 2 ? 32 : 0;
            // Spend fewer random token reads on common, less specific suffixes.
            if (n > 704) budget = std::min(budget, 5);
            item.population = n;
            auto &loc = item.loc;
            auto &ranks = item.ranks;
            int want = item.want = std::min<i64>(std::min(budget, capacity[level]), n);
            for (int j = 0; j < want; ++j) {
                loc[j] = get_rank(n == want ? j : (n * j + n / 2) / want);
                __builtin_prefetch(index.table + loc[j] * index.width);
            }
            // Sample votes for the histogram in runs of eight adjacent ranks.
            int take = item.take = std::min<i64>(n, level == 0 ? main_scan : extra_scan);
            for (int j = 0; j < take; ++j) {
                i64 a = n > take ? n * (j - j % 8 + 4) / take + j % 8 - 4 : j;
                i64 r = ranks[j] = get_rank(a);
                if (links) __builtin_prefetch(links + r);
                else __builtin_prefetch(index.table + r * index.width);
            }
        }

        for (auto &item : plan) {
            if (item.length <= 0) continue;
            for (int j = 0; j < item.want; ++j) {
                i64 rank = item.loc[j];
                i64 p;
                // Read a five-byte offset with one unaligned load. At
                // the last entry the extra three bytes aren't mapped.
                if (index.width == 5 && rank + 1 < index.count) {
                    uint64_t word;
                    std::memcpy(&word, index.table + rank * 5, sizeof(word));
                    if (word & 1) return false;
                    p = (word & ((1ull << 40) - 1)) >> 1;
                } else {
                    p = index.offset(rank);
                }
                item.loc[j] = p;
                int len = item.length;
                if (p < 0 || p + len > index.count) return false;
                __builtin_prefetch(tokens + p - std::min<i64>(p, 1 + horizon));
                if (p + len + 16 < index.count) __builtin_prefetch(tokens + p + len + 16);
                if (span > 32 && p + len + 48 < index.count) __builtin_prefetch(tokens + p + len + 48);
                if (span > 64 && p + len + 80 < index.count) __builtin_prefetch(tokens + p + len + 80);
            }
        }

        i64 positions[main_scan];
        for (int level = 0; level < orders; ++level) {
            auto &item = plan[level];
            if (item.length <= 0) continue;
            int len = item.length, take = item.take, want = item.want;
            i64 n = item.population;
            auto &loc = item.loc;
            auto &ranks = item.ranks;
            int *hist = out + level * summary;
            int *extra = out + orders * summary + start[level] * 2;
            if (!links) {
                for (int j = 0; j < take; ++j) {
                    i64 p = positions[j] = index.offset(ranks[j]);
                    if (p < 0) return false;
                    __builtin_prefetch(tokens + p - (p > 0));
                }
            }

            int best = 0, distinct = 0, singles = 0;
            for (int j = 0; j < take; ++j) {
                int id = links ? links[ranks[j]].id : index.continuation(positions[j]);
                if (id > 50256) return false;
                int v = ++votes[id];
                if (v == 1) words[distinct++] = id;
                singles += (v == 1) - (v == 2);
                best = std::max(best, v);
            }
            hist[0] = int(std::min<i64>(n, INT32_MAX));
            hist[1] = (distinct << 16) | take;
            hist[2] = (singles << 16) | best;
            hist[3] = len;
            // Reserve room for repeated IDs before admitting singletons.
            int k = 0, left = std::max(0, keep - (distinct - singles));
            for (int j = 0; j < distinct; ++j) {
                int id = words[j], v = votes[id];
                if (k < keep && (v > 1 || left-- > 0)) hist[4 + k++] = (v << 16) | id;
                votes[id] = 0;
            }
            std::fill_n(hist + 4 + k, keep - k, -1);
            if (level >= 3) continue;
            if (!want) {
                std::fill_n(extra, capacity[level] * 2, -1);
                continue;
            }
            int seen = memory.start(index, s.query + len, s.length - len);
            hist[3] |= seen << 20;
            for (int j = 0; j < want; ++j) {
                i64 p = loc[j];
                overlap(memory.token, tokens + p + len, std::min<i64>(span, index.count - p - len),
                        index.continuation(p), extra + j * 2);
            }
            // Prefer longer contexts. Every reference comes from the
            // eligible set above. Only the indexed text supplies the words
            // that follow the match, never the future of the input.
            int take_refs = std::min(want, lanes - used);
            for (int j = 0; j < take_refs; ++j) {
                int k = want == take_refs ? j : (want * j + want / 2) / take_refs;
                i64 p = loc[k];
                int id = extra[2 * k] & 65535;
                int phrase = extra[2 * k] >> 23;
                int local = uint32_t(extra[2 * k + 1]) >> 18;
                int score = std::min(1023, (local * 28 + phrase * 45 + 15) / 31);
                int r = used++;
                refs[r] = id | (score << 16) | (level << 26);
                for (int pair = 0; pair < horizon / 2; ++pair) {
                    int d = 2 + 2 * pair;
                    uint32_t lo = p >= d ? tokens[p - d] : 65535;
                    uint32_t hi = p > d ? tokens[p - d - 1] : 65535;
                    refs[(pair + 1) * lanes + r] = int32_t(lo | (hi << 16));
                }
            }
            memory.finish(s.query + len, seen);
            std::fill_n(extra + 2 * want, 2 * (capacity[level] - want), -1);
        }
        for (int i = 0; i <= horizon / 2; ++i)
            std::fill(refs + lanes * i + used, refs + lanes * (i + 1), -1);
        return true;
    }
};
