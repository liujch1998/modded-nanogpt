// The Python canonical-mask builder derives the same BPE rules, merge
// trajectories and Unicode seam classes as before. Write directly to the
// bit-packed rows so a background validation job does not need a second,
// 2.5 GB dense boolean matrix while infgram workers use the memory channels.
#include <cstdint>
#include <cstring>
#include <vector>

struct Span {
    int32_t token, start, end;
};

extern "C" void pack_canonical_mask(int vocab, const int32_t *rules,
                                    const int32_t *left_ptr, const Span *last,
                                    const int32_t *right_ptr, const Span *first,
                                    const intptr_t *start_class, const intptr_t *end_class,
                                    const uint8_t *closed, const uint8_t *allowed, uint8_t *mask) {
    const int classes = 5;
    std::memset(mask, 0, int64_t(vocab) * vocab / 8);
    std::vector<int> candidates[classes];
    for (int rank = 0; rank < vocab; ++rank) {
        int a = rules[2 * rank], b = rules[2 * rank + 1];
        if (a < 0 || b < 0) continue;
        // Group the right-hand tokens once per merge. The possible left-hand
        // tokens of the rule share these groups and only check the seam class.
        for (auto &group : candidates) group.clear();
        for (int i = right_ptr[b]; i < right_ptr[b + 1]; ++i) {
            const Span &x = first[i];
            if (x.start <= rank && rank < x.end)
                candidates[start_class[x.token]].push_back(x.token);
        }
        for (int i = left_ptr[a]; i < left_ptr[a + 1]; ++i) {
            const Span &p = last[i];
            if (p.start > rank || rank >= p.end || closed[p.token]) continue;
            uint8_t *row = mask + int64_t(p.token) * (vocab / 8);
            const uint8_t *seam = allowed + classes * end_class[p.token];
            for (int k = 0; k < classes; ++k) {
                if (!seam[k]) continue;
                for (int x : candidates[k]) row[x / 8] |= 1 << (x % 8);
            }
        }
    }
}
