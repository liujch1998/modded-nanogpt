#pragma once

// One worker queue for all outstanding training batches in a rank. Entries
// leave the queue as soon as their last segment is *assigned*. A slow final
// segment never prevents another worker from taking the next batch.
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

struct Request {
    struct Segment { int start, length, from, stop; };
    const int *input;
    int *output;
    int method;
    bool validation;
    std::vector<Segment> segments;
    size_t assigned = 0, remaining = 0;
    int failed = 0;
    std::condition_variable completed;

    Request(const int *input, int *output, int method, bool validation, const int *bounds, int n) :
        input(input), output(output), method(method), validation(validation) {
        for (int i = 0; i < n; ++i) {
            int length = bounds[i + 1] - bounds[i];
            // Split long validation documents by query position so that
            // workers can return to training promptly between jobs.
#if defined(INFGRAM_L2P20)
            const int limit = validation ? 32 : 512;
#elif defined(INFGRAM_TRACK2)
            const int limit = validation ? 768 : 512;
#else
            const int limit = validation ? 1024 : length;
#endif
            for (int from = 0; from < length; from += limit) {
                segments.push_back({bounds[i], length, from, std::min(length, from + limit)});
            }
        }
        std::stable_sort(segments.begin(), segments.end(), [](Segment a, Segment b) {
            return a.length > b.length;
        });
        remaining = segments.size();
    }
};

class LookupPool {
    const Index index;
#ifdef INFGRAM_L2P50
    // Shared by this pool only. The cached index format stays unchanged.
    std::vector<uint8_t> weights;
#endif
    const int support, minimum, reserved, spare;
    std::mutex mutex;
    std::condition_variable available;
    std::deque<Request *> train, validation;
    int reading = 0;

    // When all currently queued training segments have been assigned, idle
    // workers may help validation. They recheck training at each boundary.
    bool can_validate() const {
        return !validation.empty() && reading < (train.empty() ? spare : reserved);
    }
    bool stopping = false;
    std::vector<std::thread> workers;

    void work() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            available.wait(lock, [&] {
                return !train.empty() || can_validate() ||
                       (stopping && validation.empty());
            });
            if (stopping && train.empty() && validation.empty()) return;
            bool eval = can_validate();
            auto &queue = eval ? validation : train;
            if (eval) ++reading;
            auto *task = queue.front();
            auto span = task->segments[task->assigned++];
            if (task->assigned == task->segments.size()) queue.pop_front();
            lock.unlock();

            int error = 0;
            try {
                Index reader = index;
#ifdef INFGRAM_L2P50
                if (!weights.empty()) reader.weights = weights.data();
#endif
                reader.validation = task->validation;
                error = !reader.segment(task->input + span.start, span.length, task->method, support,
                                        minimum, task->output + i64(span.start) * reader.columns(support), span.from, span.stop);
            } catch (...) {
                error = 2;
            }

            lock.lock();
            if (eval) --reading;
            task->failed = std::max(task->failed, error);
            if (--task->remaining == 0) task->completed.notify_one();
            // The current worker can immediately take the next pending job.
        }
    }

public:
    LookupPool(Index index, int support, int minimum, int reserved, int spare) :
        index(index), support(support), minimum(minimum),
        reserved(reserved), spare(spare) {}

    void start(int count) {
#ifdef INFGRAM_L2P50
        if (index.directory && index.match_info && support == 20) {
            weights.resize(50257);
            for (unsigned id = 0; id < weights.size(); ++id) weights[id] = index.rarity(id);
        }
#endif
        workers.reserve(count);
        for (int i = 0; i < count; ++i) workers.emplace_back(&LookupPool::work, this);
    }

    void submit(Request *task) {
        if (task->segments.empty()) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            (task->validation ? validation : train).push_back(task);
        }
        available.notify_all();
    }

    int wait(Request *task) {
        std::unique_lock<std::mutex> lock(mutex);
        task->completed.wait(lock, [task] { return task->remaining == 0; });
        return task->failed;
    }

    ~LookupPool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        available.notify_all();
        for (auto &thread : workers) thread.join();
    }
};

extern "C" LookupPool *create_pool(const uint16_t *tokens, const uint8_t *table, i64 count, int width,
                                   int support, int minimum, int n, int reserved, int spare,
                                   int match_info, const uint8_t *directory, const Link *links, const uint8_t *minima,
                                   const uint8_t *inverse, int inverse_width, int raw_votes) {
    try {
        Index index{tokens, table, count, width, match_info != 0, directory, links, minima, inverse, inverse_width};
#ifdef INFGRAM_TRACK2
        if (raw_votes && (!match_info || support != 20)) return nullptr;
        index.raw_votes = raw_votes != 0;
#else
        if (raw_votes) return nullptr;
#endif
        auto pool = std::make_unique<LookupPool>(index, support, minimum, reserved, spare);
        pool->start(n);
        return pool.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" Request *enqueue(LookupPool *pool, const int *input, const int *bounds, int n,
                             int method, int validation, int *output) {
    try {
        auto task = std::make_unique<Request>(input, output, method, validation != 0, bounds, n);
        pool->submit(task.get());
        return task.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" int wait_for_request(LookupPool *pool, Request *task) {
    int status = pool->wait(task);
    delete task;
    return status;
}

extern "C" void close_pool(LookupPool *pool) { delete pool; }
