# How the wolf recipe evolved

*December 27–28, 2026 · Track 1 · eight H100 80 GB GPUs*

The session began with a timing run of upstream `modded-nanogpt`. The goal then became minimizing
training time to **3.28 validation loss** with infgram. Three changes mattered at different points.
Scheduling reduced the time spent waiting for lookups. Learned hints reduced the number of updates
needed. Once training was shorter than validation retrieval, getting the validation IDs ready became
a major part of the job.

The result is the [50-step recipe](BEST_RECIPE.md). It passed on five pilot seeds with a median
**0.721 s training timer** and **1.260 s through validation**. Both FineWeb indices overlap the
validation text extensively. The change from 10B to 100B also changed the evidence available to
the model. The figures below describe these experiments and cannot support a held-out speed record.

## How to read the timings

- **Training timer** means the final `train_time` printed with `val_loss`. It includes validation
  data preparation and retrieval. The validation forward passes follow the timer.
- **Through loss** starts at the same point and includes the final validation computation.
  **Launch to loss** also includes process startup, preload, compilation and warmup.
- A **fresh run** starts a new eight-rank job. A **warm pilot** reuses the loaded index and compiled
  graphs across trials, resets weights and optimizer state, and runs fresh data reads and lookups.
  The profile replays below were diagnostic controls only.
- Each schedule was scored at its end on 10,485,760 tokens. Shortening a schedule changes the
  training stages. A passing 50-step run does not reveal the first crossing in a longer run.

## 1. Establish a baseline, then make lookup asynchronous

We cloned [upstream at `4ea6b93`](https://github.com/KellerJordan/modded-nanogpt/commit/4ea6b937337a4889b8cfe3f38a93d120048d8f71).
The first build could not find `cuda_bf16.h`. Pointing `CUDA_HOME` at the NVIDIA headers shipped
with Triton resolved it. The upstream run reached 3.2746 in 40.902 s. The first successful run took
9 min 26 s including compilation, validation and shutdown.

The first integration followed [OLMo's wolf branch](https://github.com/allenai/OLMo/tree/94f75730b6cd024f17d02695def356d519009024/infini_gram).
For every packed input position, method 5 supplied 20 continuation IDs from the 10B index.
We averaged their embeddings and added the result to the input. Training and evaluation both
used method 5. The initial synchronous implementation more than doubled training time.

| Successive 1,194-step runs | Training timer | Final loss |
|---|---:|---:|
| Upstream, retrieval off | 40.902 s | 3.2746 |
| Synchronous lookup, 13 workers per rank | 104.126 s | 3.0583 |
| Asynchronous prefetch | 71.911 s | 3.1415 |
| Preload and verify both index files | 72.107 s | 3.0532 |
| Increase to 24 workers per rank | 51.725 s | 3.0691 |
| Schedule the longest segments first | 46.241 s | 3.0587 |
| Let workers cross batch boundaries | 45.587 s | 3.0549 |
| Reuse search intervals and interleave searches | 45.712 s | 3.0603 |

These were individual runs with different initializations. Small differences include run-to-run
noise. In particular, the last search change improved isolated lookup throughput without a visible
end-to-end gain here.

The early CPU profile averaged **18.09 µs per input position**. The initial suffix search took
10.93 µs, shorter retries 3.13 µs, method-5 exclusion 1.22 µs and gathering continuations 2.81 µs.
Long segments concentrated that cost on a few workers. At 16,384 tokens per rank, increasing the
document cap from 896 to 3,072 raised mean lookup time from 21.1 to 39.5 ms. The pool could start
the next batch as soon as every segment of the current batch had an owner. It kept outputs in
packed order. Reusing intervals and interleaving eight searches then cut the 16,384-token,
896-cap queue benchmark from 13.09 to 9.84 ms per batch.

## 2. Find the remaining overhead and shorten the run

Four seed-42 runs compared retrieval off, replay of saved IDs from GPU memory, replay from host
memory and live search. Rank 0's CUDA stream measured **40.269 s** without retrieval and
**45.900 s** with it. The extra 5.631 s broke down as follows.

| Extra time exposed on the training stream | Seconds |
|---|---:|
| Forward graph | 2.162 |
| Backward graph | 1.345 |
| Waiting for validation IDs | 0.610 |
| Training ID upload | 0.478 |
| Graph input staging | 0.324 |
| Direct wait for training IDs | 0.009 |
| Other setup, synchronization and finalization | 0.703 |

The 9 ms is the incremental wait at the point where training consumes the IDs, summed across
1,194 steps. CPU work can also affect other intervals. GPU-resident replay alone added 3.369 s.
This motivated a fused Triton embedding lookup and mean with a specialized backward pass,
pinned transfers on a dedicated CUDA stream and validation prefetch during training.

The loss margin also made shorter runs possible. A 586-step pilot took 52.295 s while a separate
index build competed for resources. After indexing stopped, a fresh seed-42 run took **23.176 s**
and scored **3.2429**. Warm 544-step trials passed on seeds 42 and 43. At 520 steps the losses
were 3.27429 and 3.28104, and both 496-step trials missed. The first commit,
[`e3503ff`](https://github.com/liujch1998/modded-nanogpt/commit/e3503ff18e69ced11171eddc6b8d9938ef535fa1),
preserved the optional mean embedding, asynchronous lookup and schedule controls.

## 3. Give the model several ways to use a hint

Inspired by [PR #367](https://github.com/KellerJordan/modded-nanogpt/pull/367), we moved to a
512-wide transformer, a constant 131,072-token batch and a confidence class derived from match
length, eligible count and vote agreement. We tested how the model should use that information.

| 10B index, 680 steps, seed 42 | Validation loss |
|---|---:|
| Hints disabled in the smaller model | 3.65904 |
| Only adjust output logits | 3.39032 |
| Inject at three depths without a state gate or output adjustment | 3.34108 |
| Combined model without the learned confidence offset | 3.33868 |
| Combined model without the state gate | 3.33303 |
| Combined model without the output adjustment | 3.32973 |
| Three gated additions, confidence offset and output adjustment | **3.32161** |

At 800 steps, adding local match statistics and logit shifts improved loss on all five paired
seeds, from 3.29280 to 3.27654 on average. Adding another local embedding mean gave back part
of that gain, averaging 3.28383. We kept the statistics and shifts. We also added a wider suffix
sample and a list of recent uncommon tokens from the same segment.

A correctness check caught an assumption about suffix ordering for very long prefixes. We
restored the reference search for ambiguous long queries and checked candidate IDs and metadata
against it on 10,485,760 training positions and the entire validation slice. Later optimizations
kept a verified shortcut for unique matches. The [native mask builder](../track_1_short/canonical_mask.cpp)
also matched the Python canonical mask byte for byte.

The 590-step variant with recent-token evidence passed seeds 42–46 at a **7.890 s** median
training time in warm pilots. Its worst loss was 3.27676. We saved this as `INFGRAM_RECIPE=hints` in
[`cabf344`](https://github.com/liujch1998/modded-nanogpt/commit/cabf344fb16b6a6d8f33ab07988d221e57781ac9).
The two commits went to `liujch1998/modded-nanogpt` on `wolf`. We restored `master` to the upstream
starting commit.

## 4. Change the index and audit the validation text

With the new index, the same 590-step recipe scored **2.6332574**. We tested shorter schedules
before changing the model. Warm 88-step runs passed 0/5 seeds, 90 steps passed 3/5 and 92 steps
passed 10/10. Seed 101 was reserved for a fresh confirmation of the 92-step schedule.

| Fresh processes on the 100B index | Loss | Training timer | Through loss | Launch to loss |
|---|---:|---:|---:|---:|
| 590 steps, seed 42 | 2.6332574 | 8.482 s | 20.949 s | 11 min 41.69 s |
| 92 steps, seed 101 | 3.2667549 | 4.114 s | 7.837 s | 10 min 57.85 s |

The 92-step launch spent 93.35 s preloading the index. Rank 0 reported 478.58 s building its
part of the shared table during warmup. That table holds continuation IDs, adjacent common-prefix
lengths, range minima and an inverse map. It depends only on the index. Setup intervals overlap.

### Why the index matters

We split the validation inputs into 163,840 disjoint 64-token blocks and excluded blocks containing
BOS. An independent search tested the remaining 148,860 blocks. A separate replay measured what
method 5 retained at every validation position.

| Validation audit | 10B index | 100B index |
|---|---:|---:|
| Blocks found before exclusion | 148,816 | 148,816 |
| Blocks with multiple occurrences | 3,685 | 23,743 |
| Positions retaining a match of at least 64 tokens | 234,750 | 1,516,738 |
| Share of all 10,485,760 positions | 2.24% | 14.46% |

Both indices covered 99.97% of the sampled blocks. The larger index had many more repeated
occurrences. Method 5 can discard a unique longer match and still find a long duplicate. These
counts describe input contexts. They do not tell us how many next-token targets were exposed.

## 5. Get validation ready before training ends

The 92-step warm pilots had a median **3.605 s** training timer. About 2.280 s elapsed after the
last training progress message. Across eight instrumented runs near that length, CPU lookup
workers remained active for a median 2.212 s past the message. This was evidence of unfinished
validation retrieval. The host progress message alone cannot measure GPU idle time.

The new run needed 10.49 million validation lookups alongside only 6.55 million training lookups.
We queued all five validation batches and divided long documents into smaller jobs while preserving
their context. With training jobs queued, up to six workers per rank could serve validation,
up from three. With the training queue empty, the limit rose from six to 17.
We also deferred scanning unused training data, overlapped index preparation
with compilation, and reduced the wider suffix budget from 512 to 192 while retaining all 20
primary votes.

On the model side, initializing the shift tables from vote strength and token frequencies helped
early updates. We kept the learning rate level, shortened averaging, removed the prefix objective
and reduced the auxiliary prediction weights. A narrower model needed a higher embedding and
output learning rate to compete.

| Selected 100B warm pilots | Steps | Passed | Median timer | Median through loss | Worst loss |
|---|---:|---:|---:|---:|---:|
| Original 512-wide hints | 92 | 10/10 | 3.605 s | 4.315 s | 3.27693 |
| Early 512-wide variant, 192 suffixes | 48 | 6/6 | 0.861 s | 1.570 s | 3.27074 |
| 512-wide, half batch and adaptive sampling | 66 | 4/4 | 0.797 s | 1.510 s | 3.27374 |
| 512-wide, fixed 192-suffix budget | 46 | 5/5 | 0.741 s | 1.452 s | 3.27206 |
| 512-wide, adaptive budget | 46 | 5/5 | 0.745 s | 1.455 s | 3.26470 |
| 512-wide, adaptive budget | 44 | 5/5 | 0.739 s | 1.449 s | 3.27752 |
| 256-wide, alternate Adam settings | 48 | 0/5 | 0.700 s | 1.239 s | 3.33027 |
| **256-wide, higher embedding and output LR** | **50** | **5/5** | **0.721 s** | **1.260 s** | **3.27944** |

The fastest group that passed on every seed used **more steps** than the 44-step version. Its cheaper steps
and faster validation outweighed the extra updates. The 44-step variant also had a 2.115 s
training-time outlier. For seeds 42–46 common to the earlier 92-step and final 50-step pilots,
median training time fell from 3.598 s to 0.721 s, about **5.0×**. Median time through loss
fell from 4.310 s to 1.260 s, about **3.4×**. Several settings changed together.

## Where the session stopped

A further experiment with a background token prior stopped at a tensor-shape error during
compilation. It produced no measured improvement and is absent from the preset. We stopped the
sweep, released the temporary shared-memory tables and packaged the selected settings as
`INFGRAM_RECIPE=hints100b` in
[`e722264`](https://github.com/liujch1998/modded-nanogpt/commit/e7222646d930438d9fa87de05393b5e672d5c23a).
All 44 tests passed. A separate comparison checked all 220 fields from the optimized lookup
against a reference using the same sampling budget across the full validation slice and a
10,485,760-position training sample.

The [winning pilot's five measurements](BEST_RECIPE.md#measured-results) are the evidence for
the 50-step result. The **92-step run** remains the shortest schedule in this session confirmed
in a fresh process on the 100B index. A fresh end-to-end timing of the packaged 50-step preset
and evaluation on a disjoint index remain open.
