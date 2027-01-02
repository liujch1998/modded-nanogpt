#pragma once

// Compact a wider sample to distinct tokens. The 20 method-5 IDs stay intact
// for embedding. Only the additional sparse logit updates are stored here.
class Neighbors {
public:
#ifdef INFGRAM_TRACK2
    static constexpr int keep = 96;
#ifdef INFGRAM_L2P50
    static constexpr int scan = 112;
    static constexpr int train_scan = 16;
#else
    static constexpr int scan = 160;
    static constexpr int train_scan = 128;
#endif
#else
    static constexpr int keep = 128;
#ifdef INFGRAM_100B
    static constexpr int scan = 192;
#else
    static constexpr int scan = 512;
#endif
#endif

    // A generation occupies one range of slots. With fewer than 256
    // suffixes per query, the smaller Track 2 table improves cache locality.
#ifdef INFGRAM_L2P50
    using Entry = uint32_t;
    static constexpr unsigned stride = 128;
#elif defined(INFGRAM_TRACK2)
    using Entry = uint16_t;
    static constexpr unsigned stride = 256;
#else
    using Entry = uint32_t;
    static constexpr unsigned stride = 512;
#endif

    explicit Neighbors(int * = nullptr) {
        // Unsigned subtraction detects a stale slot. Clear on wrap so
        // no generation can reuse entries from an earlier query.
        static_assert(scan <= stride);
        if (!stamp) {
            std::fill_n(slots.entry, 50304, 0);
            stamp = slots.base = stride;
        }
    }

    void add(int id, int length) {
        ++hist[length];
        unsigned j = slots.entry[id] - stamp;
        if (j >= stride) {
            words[n] = {uint16_t(id), 1, uint16_t(length), 1};
            slots.entry[id] = stamp + n++;
        } else {
            auto &w = words[j];
            ++w.votes;
            // Rank candidates by their total votes. In the confidence
            // label use just the votes from the longest matching context.
            w.strongest = length > w.length ? 1 : w.strongest + (length == w.length);
            w.length = std::max(w.length, uint16_t(length));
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
            int scores[(Link::cap + 14) * 8] = {};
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

    struct Slots {
        Entry base, entry[50304];
    };
    static Slots &local() {
        static thread_local Slots slots{};
        return slots;
    }
    Slots &slots = local();
    Entry stamp = (slots.base += stride);
    Word words[scan];
    int hist[Link::cap + 1]{};
    int n = 0;
};


#ifdef INFGRAM_TRACK2
// Defer the vote count to the GPU. Each entry is one unaggregated
// (order, token) observation. The primary 20 IDs and their order stay intact.
class RawVotes {
    int *out;
    int n = 0;
public:
    static constexpr int keep = Neighbors::scan;
    explicit RawVotes(int *dest) : out(dest) {}
    void add(int id, int length) {
        out[n++] = (length << 16) | id;
    }
    void write(int, const int *, int *) {
        std::fill(out + n, out + keep, -1);
    }
};
#endif
