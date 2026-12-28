// Build the same bit-packed canonical mask as canonical_mask.py. Python supplies
// the GPT-2 vocabulary and Unicode seam classes. The thread running this routine
// releases the GIL and writes directly into the pinned validation buffer.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
using Token = std::string_view;
constexpr int classes = 5;

struct Span {
    int token, start, end;
};

struct Rule {
    int left = -1, right = -1;
};

// A token on the left of the seam contributes its last piece. A token on
// the right contributes its first. Record the ranks where each piece is live.
using Spans = std::vector<std::vector<Span>>;
void trajectories(const char *bytes, const int *offsets, std::vector<Rule> &rules,
                  Spans &left, Spans &right) {
    const int vocab = rules.size();
    std::unordered_map<Token, int> ranks;
    ranks.reserve(vocab);
    for (int t = 0; t < vocab; ++t) {
        int size = offsets[t + 1] - offsets[t];
        if (size) ranks.emplace(Token(bytes + offsets[t], size), t);
    }
    std::vector<int> pieces;
    for (int t = 0; t < vocab; ++t) {
        int n = offsets[t + 1] - offsets[t];
        if (!n) continue;  // Special or padding token.
        const char *b = bytes + offsets[t];
        pieces.resize(n + 1);
        std::iota(pieces.begin(), pieces.end(), 0);
        int first = ranks.at(Token(b, 1)), last = ranks.at(Token(b + n - 1, 1));
        int begin_first = 0, begin_last = 0;
        while (n > 1) {
            int rank = vocab, which = -1;
            for (int i = 0; i < n - 1; ++i) {
                auto it = ranks.find(Token(b + pieces[i], pieces[i + 2] - pieces[i]));
                if (it != ranks.end() && it->second < rank) {
                    rank = it->second;
                    which = i;
                }
            }
            if (which < 0) break;
            // Ties merge the leftmost pair first. The last piece changes
            // at the merge rank, the first changes one rank later.
            if (which == 0) {
                if (begin_first <= rank) right[first].push_back({t, begin_first, rank + 1});
                first = rank;
                begin_first = rank + 1;
            }
            if (which == n - 2) {
                if (begin_last < rank) left[last].push_back({t, begin_last, rank});
                last = rank;
                begin_last = rank;
            }
            if (n == 2) {
                rules[t] = {ranks.at(Token(b, pieces[1])), ranks.at(Token(b + pieces[1], pieces[2] - pieces[1]))};
            }
            pieces.erase(pieces.begin() + which + 1);
            --n;
        }
        left[last].push_back({t, begin_last, vocab});
        right[first].push_back({t, begin_first, vocab});
    }
}

// Invert the trajectories once. Only visit rules that actually use this piece
// at a rank in the interval, even for very common one-byte pieces.
template<class F>
void active(const std::vector<Rule> &rules, const Spans &spans, int Rule::*side, F save) {
    std::vector<std::vector<int>> uses(rules.size());
    for (int rank = 0; rank < int(rules.size()); ++rank) {
        int piece = rules[rank].*side;
        if (piece >= 0) uses[piece].push_back(rank);
    }
    for (int id = 0; id < int(spans.size()); ++id) {
        const auto &ranks = uses[id];
        if (ranks.empty()) continue;
        for (auto part : spans[id]) {
            auto it = std::lower_bound(ranks.begin(), ranks.end(), part.start);
            for (; it != ranks.end() && *it < part.end; ++it) save(part.token, *it);
        }
    }
}
}  // namespace

extern "C" int pack_canonical_mask(int vocab, const char *bytes, const int *offsets,
                                   const uint8_t *starts, const uint8_t *ends, const uint8_t *closed,
                                   const uint8_t *allowed, uint8_t *mask) {
    if (vocab <= 0 || vocab % 8) return 1;
    try {
        std::vector<Rule> rules(vocab);
        Spans left(vocab), right(vocab);
        trajectories(bytes, offsets, rules, left, right);
        std::vector<std::vector<int>> merges(vocab);
        std::vector<std::array<std::vector<int>, classes>> candidates(vocab);
        active(rules, left, &Rule::left, [&](int t, int rank) {
            if (!closed[t]) merges[t].push_back(rank);
        });
        active(rules, right, &Rule::right, [&](int t, int rank) {
            candidates[rank][starts[t]].push_back(t);
        });
        // Assign complete rows to workers. Different rules can set bits
        // in the same byte of a row.
        const int stride = vocab / 8;
        #pragma omp parallel for schedule(dynamic, 64) num_threads(4)
        for (int t = 0; t < vocab; ++t) {
            auto *row = mask + int64_t(t) * stride;
            std::memset(row, 0, stride);
            const auto *seam = allowed + classes * ends[t];
            for (int rank : merges[t]) {
                for (int k = 0; k < classes; ++k) {
                    if (!seam[k]) continue;
                    for (int x : candidates[rank][k]) row[x / 8] |= 1 << (x % 8);
                }
            }
        }
        return 0;
    } catch (...) {
        return 2;
    }
}
