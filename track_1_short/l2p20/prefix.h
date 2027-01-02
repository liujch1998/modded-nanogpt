#pragma once

// Extend the exact suffix lookup with evidence from words *before* that
// suffix. At most four distinct non-empty intervals enter this search.
// Each candidate carries one 32-byte feature vector, consumed by the
// correction network after sparse shortlisting.
struct PrefixVotes {
    static constexpr int orders = 4;
    static constexpr int keep = 64;
    static constexpr int fields = 32;
    static constexpr int columns = keep + keep * fields / sizeof(int);
    static constexpr int budget = 1664;
    static constexpr int span = 96;
    static_assert(span <= 192 && 21 * span < 4096);

    struct Overlap {
        int length = 0, hits = 0, rarity = 0, near = 0, local = 0;
        int phrase = 0, aligned = 0, pairs = 0, exact = 0;

        // Both contexts are in reverse order. The high half of each
        // dictionary entry holds the distance to the nearest occurrence
        // of a word plus one. The low byte holds its inverse frequency.
        void compare(const int *dict, const uint16_t *text, int n) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
            // Pack independent sums in each register. At most 192 matches
            // need 8 bits for a count and 12 for a sum of rarity scores.
            auto zero = _mm512_setzero_si512();
            auto one = _mm512_set1_epi32(1);
            auto counts = zero, previous = zero, nearby = zero, aligned_counts = zero;
            const auto offsets = _mm512_setr_epi32(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16);
            auto add = [&](int i, __m512i v) {
                auto age = _mm512_srli_epi32(v, 16);
                auto prior = _mm512_alignr_epi32(age, previous, 15);
                previous = age;
                auto r = _mm512_and_si512(v, _mm512_set1_epi32(255));
                auto seen = _mm512_cmpgt_epi32_mask(age, zero);
                auto pair = _mm512_cmpeq_epu32_mask(age, _mm512_add_epi32(prior, one)) &
                            _mm512_cmpgt_epi32_mask(prior, zero);
                auto shift = _mm512_abs_epi32(_mm512_sub_epi32(
                    age, _mm512_add_epi32(_mm512_set1_epi32(i), offsets)));
                auto close = _mm512_cmple_epi32_mask(shift, _mm512_set1_epi32(4));
                auto same = _mm512_cmpeq_epi32_mask(shift, zero);
                if (i < 48) {
                    auto recent = _mm512_cmple_epi32_mask(age, _mm512_set1_epi32(40));
                    nearby = _mm512_mask_add_epi32(nearby, recent, nearby, r);
                    aligned_counts = _mm512_mask_add_epi32(aligned_counts, same, aligned_counts,
                                                           _mm512_slli_epi32(r, 20));
                }
                if (i < 16) {
                    auto last = _mm512_cmple_epi32_mask(age, _mm512_set1_epi32(12));
                    nearby = _mm512_mask_add_epi32(nearby, last, nearby, _mm512_slli_epi32(r, 16));
                }
                counts = _mm512_add_epi32(counts, _mm512_slli_epi32(r, 8));
                counts = _mm512_mask_add_epi32(counts, seen, counts, one);
                counts = _mm512_mask_add_epi32(counts, pair, counts, _mm512_slli_epi32(r, 20));
                aligned_counts = _mm512_mask_add_epi32(aligned_counts, close, aligned_counts, r);
                aligned_counts = _mm512_mask_add_epi32(aligned_counts, pair, aligned_counts,
                                                       _mm512_slli_epi32(one, 12));
            };

            // Most windows have 96 words and no document separator.
            // Check the whole window once, then use six full gathers.
            if (n == 96) {
                auto p = reinterpret_cast<const __m512i *>(text);
                auto top = _mm512_max_epu16(_mm512_loadu_si512(p), _mm512_loadu_si512(p + 1));
                top = _mm512_max_epu16(top, _mm512_loadu_si512(p + 2));
                if (!_mm512_cmpge_epu16_mask(top, _mm512_set1_epi16(50256))) {
                    length = 96;
                    #pragma GCC unroll 6
                    for (int i = 0; i < 96; i += 16) {
                        auto words = _mm512_cvtepu16_epi32(
                            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(text + i)));
                        add(i, _mm512_i32gather_epi32(words, dict, 4));
                    }
                }
            }
            for (int i = length; i < n; i += 16) {
                __mmask16 m = n - i >= 16 ? 0xffff : (1u << (n - i)) - 1;
                auto words = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(m, text + i));
                unsigned stop = _mm512_cmpge_epu32_mask(words, _mm512_set1_epi32(50256)) | (~m & 65535u);
                int k = __builtin_ctz(stop | 65536u);
                length += k;
                auto v = _mm512_mask_i32gather_epi32(zero, (1u << k) - 1, words, dict, 4);
                add(i, v);
                if (stop) break;
            }
            unsigned a = _mm512_reduce_add_epi32(counts);
            unsigned b = _mm512_reduce_add_epi32(nearby);
            unsigned c = _mm512_reduce_add_epi32(aligned_counts);
            hits = a & 255;
            rarity = (a >> 8) & 4095;
            phrase = a >> 20;
            near = b & 65535;
            local = b >> 16;
            aligned = c & 4095;
            pairs = (c >> 12) & 255;
            exact = c >> 20;
#else
            int previous = 0;
            while (length < n && text[length] < 50256) {
                int entry = dict[text[length]];
                int age = entry >> 16, r = entry & 255;
                hits += age > 0;
                rarity += r;
                if (length < 48 && age <= 40) near += r;
                if (length < 16 && age <= 12) local += r;
                if (std::abs(age - length - 1) <= 4) aligned += r;
                if (length < 48 && age == length + 1) exact += r;
                if (previous && age == previous + 1) {
                    ++pairs;
                    phrase += r;
                }
                previous = age;
                ++length;
            }
#endif
        }
    };

    // Hit counts and overlap features recur across candidate words.
    // Avoid recomputing the same integer logarithms in each search.
    static float log_count(int n) {
        struct Values {
            float table[4097];
            Values() {
                for (int i = 0; i <= 4096; ++i) table[i] = std::log1p(float(i));
            }
        };
        static const Values values;
        return n <= 4096 ? values.table[n] : std::log1p(float(n));
    }

    struct Evidence {
        float sums[orders]{}, maxima[orders]{};
        int counts[orders]{};
        float best = -100.f, density = 0, local = 0, broad = 0;
        float strength = -1.e9f;
        int phrase = 0, far = 0, exact = 0, aligned = 0;
        int order = 0, population = 0, level = 0;
        Overlap top;

        // Accumulate both position-sensitive agreement and the broader
        // lexical overlap. The MLP sees these separately as well as the
        // features of the strongest individual hit.
        void add(int j, int length, int size, float prior, int seen, const Overlap &s) {
            float norm = std::sqrt(1.f + float(s.length * seen));
            float words = std::min(24.f, .029f * s.rarity + .028f * s.near + .042f * s.local +
                                         .045f * s.phrase + .020f * s.aligned);
            float ratio = std::min(12.f, s.rarity * 3.2f / norm);
            float positional = std::min(18.f, .043f * s.aligned + .065f * s.exact +
                                              .22f * s.pairs + .05f * s.phrase);
            float similarity = std::min(25.f, .75f * words + .2f * ratio + .37f * positional);
            ++counts[j];
            sums[j] += std::exp(similarity);
            maxima[j] = std::max(maxima[j], similarity);
            float value = prior + similarity;
            if (value > best) {
                best = value;
                level = j;
                order = length;
                top = s;
                population = size;
                density = ratio;
            }
            local += std::exp(prior + positional);
            broad += std::exp(prior + .5f * words + .7f * ratio);
            phrase = std::max(phrase, s.phrase);
            exact = std::max(exact, s.exact);
            aligned = std::max(aligned, s.aligned);
            far = std::max(far, s.rarity - s.near);
            strength = std::max(strength, value + .65f * log_count(counts[j]));
        }

        void encode(float high, const float *total, uint8_t *dst) const {
            auto log = [](float x) { return std::log1p(x); };
            float f[fields];
            for (int j = 0; j < orders; ++j) {
                f[4*j] = log_count(counts[j]);
                f[4*j+1] = log(sums[j]);
                f[4*j+2] = maxima[j];
                f[4*j+3] = log(100.f * sums[j] / std::max(1.f, total[j]));
            }
            f[16] = high - best;
            f[17] = 10.f + best;
            f[18] = log(local);
            f[19] = log(broad);
            f[20] = density;
            f[21] = log_count(far);
            f[22] = log_count(phrase);
            f[23] = log_count(exact);
            f[24] = log_count(aligned);
            f[25] = log_count(population);
            f[26] = log_count(order);
            f[27] = level;
            f[28] = log_count(top.rarity);
            f[29] = log_count(top.near);
            f[30] = log_count(top.local);
            f[31] = log_count(top.length);
            for (int i = 0; i < fields; ++i) dst[i] = uint8_t(std::clamp(f[i] * 10.f + .5f, 0.f, 255.f));
        }
    };

    // At a shorter suffix the preceding interval would match one more
    // word, so the later mismatch check would discard the entire interval.
    Range longer{};
    // Each worker owns a reusable dictionary. Clear only the entries
    // touched by the current suffix or query.
    int dict[65536]{}, positions[65536]{};
    struct Candidate {
        int word;
        float rank;
        Evidence value;
    };
    std::vector<Candidate> items;
    std::vector<int> order;

    // Use otherwise empty alignment lanes for specific matches from
    // the wider prefix search. The best overlap in each group of five
    // is enough to produce candidates without sorting the whole sample.
    struct Guide {
        i64 p;
        int meta, quality;
    };
    static constexpr int select_block = 5;
    std::vector<Guide> guide;

    template<int Lanes>
    void extend(const i64 *taken, int &used, int *out) {
        if (used < Lanes && !guide.empty()) {
            // Do not revisit an offset already present in the regular
            // sample. A collision can only remove an extra suggestion.
            uint8_t mark[2048]{};
            auto key = [](uint64_t p) { return (p * 0x9e3779b97f4a7c15ull) >> (64 - 11); };
            for (int j = 0; j < used; ++j) mark[key(taken[j])] = 1;
            int k = std::min(int(guide.size()), Lanes - used + 10);
            if (k < int(guide.size()))
                std::nth_element(guide.begin(), guide.begin() + k, guide.end(), [](const Guide &a, const Guide &b) {
                    return a.quality > b.quality;
                });
            for (int j = 0; used < Lanes && j < k; ++j) {
                i64 p = guide[j].p;
                if (mark[key(p)]) continue;
                int r = used++;
                out[r] = guide[j].meta;
                out[Lanes + r] = int32_t(p);
                out[2 * Lanes + r] = int32_t(p >> 32);
            }
        }
        guide.clear();
    }

    template<class Index, class Search>
    bool collect(const Index &index, const Search &s, Range matches, Range skip, int length, int level) {
        Range exclude = level ? longer : skip;
        longer = matches;
        if (length < 2 || s.length <= length || s.query[0] >= 50256) return true;
        i64 n = matches.size() - skip.size();
        // Concentrate the scan on less frequent, longer contexts.
        int cap = budget >> ((level == orders - 1) + (length == 2));
        if (length == 2 && n > 12000) cap >>= 2;
        if (level && n > 64000 && length >= 3) cap >>= 1;
        if (level >= 2 && length < 4) cap = (cap * 3) >> 2;
        int take = std::min<i64>(cap, n);
        if (!take) return true;
        auto past = s.query + length;
        int seen = 0;
        while (seen < span && seen < s.length - length && past[seen] < 50256) ++seen;
        if (!seen) return true;
        for (int j = seen - 1; j >= 0; --j) dict[past[j]] = index.rarity(past[j]) + ((j + 1) << 16);
        float prior = .92f * std::min(length, 14) - .27f * std::log1p(float(n)) - .50f * std::log(float(take));
        constexpr int lanes = 64;
        i64 ranks[lanes], locations[lanes];
        for (int start = 0; start < take; start += lanes) {
            int attempted = std::min(lanes, take - start);
            int m = 0;
            for (int j = 0; j < attempted; ++j) {
                i64 rank = matches.lo + (n * (start + j) + n / 2) / take;
                if (rank >= skip.lo) rank += skip.size();
                if (rank >= exclude.lo && rank < exclude.hi) continue;
                ranks[m++] = rank;
                __builtin_prefetch(index.table + rank * index.width);
            }
            auto tokens = index.tokens;
            for (int j = 0; j < m; ++j) {
                i64 rank = ranks[j], p;
                if (index.width == 5 && rank + 1 < index.count) {
                    uint64_t word;
                    std::memcpy(&word, index.table + rank * 5, sizeof(word));
                    if (word & 1) return false;
                    p = (word & ((1ull << 40) - 1)) >> 1;
                } else {
                    p = index.offset(rank);
                }
                locations[j] = p;
                if (p < 0 || p + length > index.count) return false;
                __builtin_prefetch(tokens + p - (p > 0));
                for (int i = 30; i < span && p + length + i < index.count; i += 32)
                    __builtin_prefetch(tokens + p + length + i);
            }
            Guide win = {0, 0, 0};
            for (int j = 0; j < m; ++j) {
                if (j % select_block == 0 && win.p) {
                    guide.push_back(win);
                    win = {0, 0, 0};
                }
                i64 p = locations[j];
                // At the same occurrence the word immediately before the
                // suffix would agree. Reject that case and any missing word.
                if (p < 1 || p + length >= index.count || tokens[p + length] == past[0]) continue;
                int word = index.continuation(p);
                if (word > 50256) return false;
                Overlap hit;
                hit.compare(dict, tokens + p + length, std::min<i64>(span, index.count - p - length));
                if (!positions[word]) {
                    items.push_back({word, 0, {}});
                    positions[word] = int(items.size());
                }
                items[positions[word]-1].value.add(level, length, std::min<i64>(n, INT32_MAX), prior, seen, hit);
                if (n > 20 && level < 3 && word < 50256) {
                    int score = std::min(1023, hit.near + 2 * hit.local + 2 * hit.phrase +
                                               hit.exact + (hit.rarity >> 1));
                    // Remove the unit contribution of common words.
                    int rare = hit.rarity - hit.hits;
                    int quality = std::min(18, length) * 11 + score + 2 * rare
                                  + hit.aligned + hit.phrase - 3 * level;
                    // The preceding tokens differed in the check above.
                    bool distinct = tokens[p + length] < 50256 && past[0] < 50256;
                    int meta = word | (score << 16) | (level << 26) | (int(distinct) << 28);
                    if (quality > win.quality) win = {p, meta, quality};
                }
            }
            if (win.p) guide.push_back(win);
        }
        for (int j = 0; j < seen; ++j) dict[past[j]] = 0;
        return true;
    }

    template<class Index>
    void finish(const Index &index, int *out) {
        std::fill_n(out, keep, -1);
        std::fill_n(out + keep, columns - keep, 0);
        int n = int(items.size());
        if (!n) return;
        float high = items[0].value.best, total[orders]{};
        for (auto &item : items) {
            positions[item.word] = 0;
            auto &v = item.value;
            item.rank = v.strength + .042f * index.rarity(item.word);
            high = std::max(high, v.best);
            for (int j = 0; j < orders; ++j) total[j] += v.sums[j];
        }
        order.resize(n);
        std::iota(order.begin(), order.end(), 0);
        if (n > keep) {
            auto better = [&](int i, int j) { return items[i].rank > items[j].rank; };
            std::nth_element(order.begin(), order.begin() + keep, order.end(), better);
        }
        auto bytes = reinterpret_cast<uint8_t *>(out + keep);
        for (int j = 0; j < std::min(keep, n); ++j) {
            auto &item = items[order[j]];
            out[j] = item.word;
            item.value.encode(high, total, bytes + j * fields);
        }
        items.clear();
    }
};
