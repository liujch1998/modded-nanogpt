#pragma once

// Keep the most recent distinct uncommon tokens in this attention segment.
// For each ID remember when it last appeared, how often it has appeared in
// this segment, and how common it is in the corpus. No target IDs are read.
class RecentTokens {
public:
#ifdef INFGRAM_TRACK2
    static constexpr int capacity = 32;
#else
    static constexpr int capacity = 64;
#endif
    static constexpr int cutoff = 10;

    void update(const int *input, int t, int count, int frequency, int *out) {
        int id = input[t];
        if (id < 50256 && frequency < cutoff) {
            int j = 0;
            while (j < size && input[position[j]] != id) ++j;
            if (j == size && size < capacity) ++size;
            // Move an existing ID to the front, or evict the oldest.
            j = std::min(j, capacity - 1);
            std::memmove(position + 1, position, j * sizeof(int));
            std::memmove(code + 1, code, j * sizeof(int));
            position[0] = t;
            int times = (count >= 2) + (count >= 3) + (count >= 5) + (count >= 8) + (count >= 16);
            code[0] = ((frequency * 6 + times) * 8 << 16) | id;
        }
        for (int j = 0; j < size; ++j) {
            int d = t - position[j];
            int age = (d > 0) + (d > 3) + (d > 10) + (d > 28) + (d > 64) + (d > 128) + (d > 256);
            out[j] = code[j] | (age << 16);
        }
        std::fill(out + size, out + capacity, -1);
    }

private:
    int position[capacity], code[capacity], size = 0;
};
