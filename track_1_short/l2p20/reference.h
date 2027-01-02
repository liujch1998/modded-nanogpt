#pragma once

#include "prefix.h"

// Reuse the L2p50 overlap measure for the short, evenly spaced sample.
// Only the lengths and references feed the L2p20 alignment kernels.
// The wider prefix search replaces the separate histograms.
struct ReferenceVotes : ContextVotes {
    static constexpr int lanes = 32;
    static constexpr int reference = orders;
    static constexpr int columns = reference + 3 * lanes + PrefixVotes::columns;

    template<class Index, class Search>
    static bool collect(const Index &index, const Search &s, Range matches, Range skip, int length, int *out) {
        if (!length || length > Link::cap) {
            std::fill_n(out, columns, -1);
            return true;
        }
        thread_local History memory{};
        thread_local PrefixVotes prefix;
        auto tokens = index.tokens;
        auto links = index.links;
        int *refs = out + reference;
        i64 taken[lanes], selected[lanes];
        int used = 0;
        for (int level = 0; level < orders; ++level) {
            if (level && length) {
                // Step out to the next distinct interval. The excluded
                // rank is fixed as the interval expands in both directions.
                int left = matches.lo == 0 ? 0 : links ? links[matches.lo].length : index.common(matches.lo - 1, s);
                int right = matches.hi == index.count ? 0 : links ? links[matches.hi].length : index.common(matches.hi, s);
                if (left < 0 || right < 0) return false;
                length = std::min(length - 1, std::max(left, right));
                if (length) {
                    i64 a = index.extent(matches.lo, -1, s.query, length);
                    i64 b = index.extent(matches.hi - 1, 1, s.query, length);
                    if (a <= 0 || b <= 0) return false;
                    matches.lo -= a - 1;
                    matches.hi += b - 1;
                }
            }
            out[level] = length;
            if (length == 0) continue;
            if (!prefix.collect(index, s, matches, skip, length, level)) return false;
            i64 n = matches.size() - skip.size();
            int budget = level == 0 ? 128 : level == 1 ? 56 : level == 2 ? 32 : 0;
            if (n > 704) budget = std::min(budget, 3);
            // At high support leave room for the overlap-ranked sample.
            if (length >= 2 && n > 20)
                budget = std::min(budget, level == 0 ? lanes / 3 : level == 1 ? lanes / 6 : lanes / 8);
            int sample = std::min<i64>(n, budget);
            int take = std::min(sample, lanes - used);
            if (!take) continue;
            // Keep the spaced subset of the original sample that enters
            // the alignment buffer. Avoid reading offsets for the rest.
            for (int j = 0; j < take; ++j) {
                int k = (sample * j + sample / 2) / take;
                i64 rank = matches.lo + (n * k + n / 2) / sample;
                if (rank >= skip.lo) rank += skip.size();
                selected[j] = rank;
                __builtin_prefetch(index.table + rank * index.width);
            }
            int found = 0;
            for (int j = 0; j < take; ++j) {
                i64 p = index.offset(selected[j]);
                if (p < 0 || p + length > index.count) return false;
                // Ranks within one level are distinct. A shorter suffix
                // can sample an offset already selected at a longer one.
                if (std::find(taken, taken + used, p) != taken + used) continue;
                taken[used + found++] = p;
                if (p + length + 16 < index.count) __builtin_prefetch(tokens + p + length + 16);
                if (p + length + 48 < index.count) __builtin_prefetch(tokens + p + length + 48);
            }
            take = found;
            int seen = memory.start(index, s.query + length, s.length - length);
            for (int j = 0; j < take; ++j) {
                i64 p = taken[used];
                int id = index.continuation(p);
                int extra[2];
                overlap(memory.token, tokens + p + length, std::min<i64>(span, index.count - p - length), id, extra);
                int phrase = extra[0] >> 23;
                int local = uint32_t(extra[1]) >> 18;
                int score = std::min(1023, (local * 28 + phrase * 45 + 15) / 31);
                int r = used++;
                // A differing word just before the shared suffix proves
                // the indexed passage is a different occurrence. Missing
                // words and document boundaries provide no such evidence.
                bool distinct = length < s.length && p + length < index.count
                                && s.query[length] < 50256 && tokens[p + length] < 50256
                                && tokens[p + length] != s.query[length];
                refs[r] = id | (score << 16) | (level << 26) | (int(distinct) << 28);
                refs[lanes + r] = int32_t(p);
                refs[2 * lanes + r] = int32_t(p >> 32);
            }
            memory.finish(s.query + length, seen);
        }
        prefix.finish(index, out + columns - PrefixVotes::columns);
        prefix.extend<lanes>(taken, used, refs);
        for (int i = 0; i <= 2; ++i)
            std::fill(refs + lanes * i + used, refs + lanes * (i + 1), -1);
        return true;
    }
};
