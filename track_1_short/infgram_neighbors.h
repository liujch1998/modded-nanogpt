#pragma once

// Compact a wider sample to distinct tokens. The 20 method-5 IDs stay intact
// for embedding. Only the additional sparse logit updates are stored here.
class Neighbors {
public:
    static constexpr int keep = 128;
#ifdef INFGRAM_100B
    static constexpr int scan = 192;
#else
    static constexpr int scan = 512;
#endif

    void add(int id, int length) {
        ++hist[length];
        // A stale entry is harmless. It is valid only if this query has
        // already written that slot and the word in it matches. Each worker
        // pays for initializing the map just once.
        static thread_local uint16_t slot[50304]{};
        int j = slot[id];
        if (j >= n || words[j].id != id) {
            words[n] = {uint16_t(id), 1, uint16_t(length), 1};
            slot[id] = n++;
        } else {
            auto &w = words[j];
            ++w.votes;
            // Rank candidates by their total votes. In the confidence
            // label use just the votes from the longest matching context.
            if (length > w.length) {
                w.length = length;
                w.strongest = 1;
            } else if (length == w.length) {
                ++w.strongest;
            }
        }
    }

    void write(int length, const int *primary, int *out) {
        // For each order, count all the observations that match at least that
        // many tokens. This is the denominator for a vote at that order.
        for (int l = length - 1; l > 0; --l) hist[l] += hist[l + 1];
        // All candidates at the same order share this part of the code.
        int codes[Link::cap + 1];
        for (int order = 1; order <= length; ++order) {
            int count = hist[order];
            int bin = (count >= 4) + (count >= 10) + (count >= 24) + (count >= 48)
                    + (count >= 96) + (count >= 192) + (count >= 384);
            int gap = std::min(3, length - order) - 1;
            int l = std::min<int>(order, 7);
            int bucket = (gap < 0 ? 24 + l : l * 3 + gap) * 8 + bin;
            codes[order] = bucket * 64;
        }
        int threshold = 0, ties = keep;
        uint16_t rank[scan];
        if (n > keep) {
            // Rank by match length + log2(votes), breaking ties by first
            // occurrence. Find the cut with a histogram instead of sorting.
            int scores[(Link::cap + 11) * 8] = {};
            for (int i = 0; i < n; ++i) {
                int score = rank[i] = words[i].score();
                ++scores[score];
                threshold = std::max(threshold, score);
            }
            while (scores[threshold] < ties) ties -= scores[threshold--];
        }

#if defined(__AVX512F__) && defined(__AVX512VL__)
        auto first16 = _mm512_loadu_si512(primary);
        auto last4 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(primary + 16));
#endif
        int k = 0;
        for (int i = 0; i < n && k < keep; ++i) {
            const auto &w = words[i];
            if (threshold) {
                int score = rank[i];
                if (score < threshold || (score == threshold && ties-- <= 0)) continue;
            }
#if defined(__AVX512F__) && defined(__AVX512VL__)
            int agreement = bool(_mm512_cmpeq_epi32_mask(first16, _mm512_set1_epi32(w.id)) |
                                 _mm_cmpeq_epi32_mask(last4, _mm_set1_epi32(w.id)));
#else
            int agreement = 0;
            for (int j = 0; j < 20; ++j) agreement |= primary[j] == w.id;
#endif
            int group = codes[w.length] + w.vote_bin() * 2 + agreement;
            // One int32 per unique ID. The high bits index the learned bias
            // table, the low 16 bits hold the vocabulary ID. -1 is padding.
            out[k++] = (group << 16) | w.id;
        }
        std::fill(out + k, out + keep, -1);
    }

private:
    struct Word {
        uint16_t id, votes, length, strongest;

        int score() const {
            // Linear interpolation between powers of two, in eighths.
            int e = 31 - __builtin_clz(votes);
            return (length + e) * 8 + ((votes * 8) >> e) - 8;
        }

        int vote_bin() const {
            if (strongest <= 16) return strongest - 1;
            int e = 31 - __builtin_clz(strongest);
            return std::min(31, 16 + (e - 4) * 3 + ((strongest * 3) >> e) - 3);
        }
    };

    Word words[scan];
    int hist[Link::cap + 1]{};
    int n = 0;
};
