# Infgram recipes for Tracks 1 and 2

[Track 1 · 50 steps](#measured-results) · [Track 2 · 56 steps](#optimized-track-2-recipe) · [230-step baseline](#track-2-results)

## Track 1 preset

**`INFGRAM_RECIPE=hints100b`** was the fastest configuration in this session to finish at or below
**3.28 validation loss on all five pilot seeds**. On eight H100s, the median was **0.721 s** on the
training timer and **1.260 s** from training start through the validation result. Each run trained
on 6,553,600 tokens and scored 10,485,760 tokens. [Per-seed measurements](#measured-results)
and the [experiment history](EVOLUTION_HISTORY.md) explain the comparison.

> [!IMPORTANT]
> The 100B index contained 148,816 of 148,860 sampled 64-token validation spans without a document
> boundary. Method 5 still retained matches at least 64 tokens long at 14.46% of validation positions.
> These results measure performance with this overlapping index. They cannot establish held-out
> generalization or a speedrun record.

### Run the preset

Start in the repository root on the `wolf` branch. Use the [Track 1 setup](../README.md#running-the-current-record)
for dependencies, the attention kernel and FineWeb shards. Supply a single reversed GPT-2 index
containing `tokenized` and `table`. The 100B index is separate from the FineWeb training shards.

<details>
<summary>Environment used on the original host with a local wheel install and a cached attention kernel</summary>

The benchmark host had a Python 3.12 virtual environment in `.venv` and the kernel cache in
`.hf`. Run this preparation block only for that layout. It supplies the NVIDIA headers for
NVRTC and the CUDA 13 runtime for FlashAttention.

```bash
source .venv/bin/activate
packages="$VIRTUAL_ENV/lib/python3.12/site-packages"
export CUDA_HOME="$packages/triton/backends/nvidia"
export LD_LIBRARY_PATH="$packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$PWD/.hf" HF_HUB_OFFLINE=1 DATA_PATH="$PWD"
```

</details>

Launch all eight ranks from the repository root.

```bash
unset NUM_SCHEDULED_ITERATIONS INFGRAM_LINK_CACHE
time env INFGRAM_EMB=1 INFGRAM_RECIPE=hints100b \
  INFGRAM_INDEX="$HOME/v5_fineweb_100b_gpt2" \
  INFGRAM_METHOD_TRAIN=5 INFGRAM_METHOD_EVAL=5 \
  INFGRAM_THREADS=24 INFGRAM_PREFETCH=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TRAIN_SEED=42 \
  bash run.sh
```

The preset supplies the index path, methods, worker count and prefetch settings shown above.
The shell's `time` includes startup and teardown. Read `train_time` from the **final line containing
`val_loss`** for the training timer. The progress message at step 50 precedes finalization.

#### Resource budget

The test node had eight H100 80 GB GPUs, two Xeon Platinum 8480+ CPUs with 208 hardware threads
in total, and about 1.73 TiB of host RAM. The software stack used Python 3.12, PyTorch 2.10.0+cu128,
Triton 3.6, the CUDA 13 runtime for the attention kernel and a C++17 compiler with OpenMP.

| Host allocation for the tested index | Size | Lifetime |
|---|---:|---|
| Token IDs and suffix array for 102,833,259,466 tokens | 670.40 GiB | Read-only pages shared across ranks |
| Inverse map, continuation IDs, adjacent prefix lengths and range minima | 673.59 GiB | Shared across the node in `/dev/shm` |
| Sampled prefix directory | 3.06 GiB per rank | One per process |

Budget about **1.34 TiB of RAM** for these structures together, plus room for the OS, the loaders
and pinned buffers. The shared memory counts toward that RAM budget. Check `df -h /dev/shm` before
launch, especially in containers. The default temporary table is released on exit.

For repeated launches, set `INFGRAM_LINK_CACHE` to a private directory on a RAM disk shared by all
eight ranks and omit the corresponding `unset` above. The [link builder](../track_1_short/infgram_links.py)
can reuse the index-only table across processes. It keys entries by file identity, size, timestamps and
layout version. Keep the index immutable and remove the cached table when finished to reclaim its RAM.
Each launch still performs the input lookups and verifies index residency on all ranks.

### How a hint changes the prediction

For each input token `x[t]`, the lookup sees the packed segment through `t`. The model predicts
`x[t+1]`. The lookup never receives that target. It searches a reversed index so the newest tokens
come first in the search key.

```mermaid
flowchart TB
    accTitle: Two routes from the packed prefix to the prediction
    accDescr: The model uses retrieval to change hidden states at three depths and to adjust individual output logits before the softcap.
    P["Packed prefix through position t"] --> E["Token<br/>embedding"]
    P --> V["20 method-5<br/>votes"]
    P --> L["Local repeats<br/>and recent IDs"]
    P --> W["Wider suffix<br/>sample"]
    V --> H["Mean embedding<br/>and class offset"]
    L -. "local offset" .-> H
    H --> M["Transformer<br/>3 gated additions"]
    E --> M
    V --> S["Sparse shifts<br/>by token ID"]
    L --> S
    W --> S
    M --> |Raw logits| A["Add shifts and apply softcap"]
    S --> A
    A --> Y["Predict token t + 1"]
    classDef evidence fill:#e1f3ef,stroke:#218271,color:#103e3a
    classDef model fill:#e9eeff,stroke:#4664aa,color:#182e68
    classDef scores fill:#fff2db,stroke:#b57915,color:#623c08
    classDef token fill:#f2f4f7,stroke:#657386,color:#1b283b
    class V,L,W evidence
    class E,H,M model
    class S,A scores
    class P,Y token
```

*Figure 1. The same retrieval supplies a signal inside the transformer and direct evidence for
particular output tokens. The dotted path applies only at the input.*

**Primary votes.** [Method 5](../track_1_short/infgram.cpp) finds the longest suffix with at least two
matches, then excludes matches of the next longer suffix when one exists. It takes 20 evenly spaced
continuations from the remaining occurrences. One eligible occurrence can supply all 20 votes.
The match length, eligible count and largest vote count select one of 200 confidence classes.
This exclusion cannot guarantee that the source document was removed.

**Three gated additions.** The [hint module](../track_1_short/model/infgram_hints.py) averages the
20 rows of the current token embedding table with a fused Triton lookup. This read is detached.
A learned gain rescales the mean and a class embedding adds an offset. A gate reads the normalized
hidden state at each site. The model adds the result at the input, before layer 7 (zero-based)
and just before final normalization. A local match embedding also enters at the first site.

**Sparse output shifts.** [Triton kernels](../track_1_short/perf/kernels/infgram_bias.py) adjust a
candidate's raw logit once per source. Votes for the same ID within a source change its confidence.
Several sources can support the same ID.

| Source | Evidence for one prediction |
|---|---|
| Primary | The 20 votes and their confidence class |
| Local repeats | Up to four continuations of an earlier matching context in the segment, with length, count and distance |
| Wider index sample | Up to 128 distinct IDs from a budget of 192 eligible suffixes, including shorter matches |
| Recent vocabulary | Up to 64 distinct uncommon IDs from the segment, with frequency, repetition and age |

The CPU packs these fields into **220 int32 values per input**. The model initializes the learned
shifts using match strength, vote fractions and frequency estimates from one directory sample per
512 suffixes. Strong matches and uncommon tokens get more weight at initialization. This gives the
first updates useful signal even with only 25 Adam updates. The learned hashed bigram and trigram
tables remain active.

### Training schedule

The 11-layer model has width 256, two attention heads and 1,024-wide MLPs. Every step processes **131,072
tokens**, with one packed microbatch of 16,384 tokens per rank. Document counts vary. A document
can contribute up to 3,072 tokens, with an extra segment boundary after 2,560. For example, a
3,072-token training span becomes segments of 2,560 and 512. Both attention and retrieval respect
the boundary. Validation uses its own document boundaries and rank slices.

| Steps, counted from 1 | Document cap | Segment cap | Short / long attention window in tokens | Training softmax columns |
|---|---:|---:|---:|---:|
| 1–13 | 896 | 896 | 128 / 384 | 10,240 |
| 14–28 | 2,048 | 2,048 | 384 / 896 | 10,240 |
| 29–36 | 3,072 | 2,560 | 640 / 1,408 | 14,336 |
| 37–46 | 3,072 | 2,560 | 640 / 1,408 | 24,576 |
| 47–50 | 3,072 | 2,560 | 768 / 1,664 | Full 50,304 |

- The [schedule](../track_1_short/config.py) uses 46 main steps plus four extension steps. It
  disables prefix prediction. Auxiliary prediction weights start at 0.25 and 0.125 for the
  second and third tokens. The third tapers off first. From step 29 only the next token contributes.
- The [optimizer](../track_1_short/training.py) uses a constant schedule multiplier of 1.0,
  ANVIL base LR 0.023 and Adam base LR 0.008. Input and output embeddings use an Adam multiplier
  of `1.22 × 2.15`. The hint bias uses `40×` and betas `(0.8, 0.95)`. The embeddings untie after
  step 48. [Tail averaging](../track_1_short/tail_average.py) uses 20-step and 16-step windows.
- [Sampled softmax](../track_1_short/sampled_softmax.py) includes all targets and fills the remaining
  columns with negatives. Shifts apply only to selected columns during sampling. Final validation
  extends the long window to 2,560 tokens and uses the full padded vocabulary, the original softcap
  and the canonical tokenizer mask.

### How lookup overlaps training

Each Python rank calls the C++ library in process through `ctypes`. A [native queue](../track_1_short/infgram_pool.h)
shares 24 workers between training and validation. The [loader](../track_1_short/data.py) keeps at least
two future training batches available while they remain. Workers take longer segments first within
a batch. As soon as the last segment of B has been **assigned**, a free worker can start C.

```text
Time runs left to right →

Training stream    [ train A                  ][ train B            ][ train C ]
CPU worker 1       [ B long segment  ][ C segment      ]
CPU worker 2       [ B short ][ C segment      ][ C segment ]
ID copy stream                        [B copy]               [C copy]
Other workers      [ validation jobs interleaved with training jobs             ]
```

*Figure 2. Example work ordering, with durations drawn for clarity. Worker 2 starts C while
worker 1 is still finishing B. Each batch keeps its original packed token order.*

Workers write to pinned buffers. A [separate CUDA stream](../track_1_short/perf/infgram_prefetch.py)
copies completed IDs and records an event for the consuming stream. The validation reader queues
five batches of 262,144 positions per rank. Up to six workers per rank take validation jobs while
training jobs are queued, rising to 17 when the training queue is empty. Long validation segments
are divided into jobs of at most 1,024 query positions, each retaining its earlier context.
Over the timed run, each rank queries 819,200 training positions and 1,310,720 validation positions.

### Measured results

Each pilot reset model and optimizer state, reread the data and performed fresh lookups. The
process reused the resident index, compiled kernels and CUDA graphs. The code in
[`e722264`](https://github.com/liujch1998/modded-nanogpt/commit/e7222646d930438d9fa87de05393b5e672d5c23a)
packages the selected settings. The original pilots did not time a fresh launch of that packaged preset.

| Seed | Training timer | Training start through loss | Validation loss |
|---:|---:|---:|---:|
| 42 | 750.651 ms | 1.28967 s | 3.27944469 |
| 43 | 714.060 ms | 1.25342 s | 3.27317357 |
| 44 | 708.867 ms | 1.24966 s | 3.27884221 |
| 45 | 721.222 ms | 1.26215 s | 3.27581835 |
| 46 | 721.999 ms | 1.26023 s | 3.27347898 |
| **Median** | **721.222 ms** | **1.26023 s** | **3.27581835** |

The [training clock](../train_gpt.py) covers data loading, training, all training and validation
lookups and transfers, mask construction, averaging and final row pulls. The next column adds
the validation forwards and loss reduction. Both exclude preload, table construction, compilation,
warmup and process shutdown. Only the end of each schedule was scored. The first step at which
the loss crossed 3.28 is unknown. The smallest observed margin was about 0.00056, so new seeds
can miss the target.

## Track 2 results

**All six runs reached the [2.92 target](../README.md#speedrun-track-2-gpt-2-medium) in 230 steps.**
Mean validation loss was **2.90861**. The median training timer was **2.918 s** and the median
from training start through validation was **6.422 s**.

On December 31, 2026, we ran the same `hints100b` model on eight H100 80 GB GPUs at
[`2a6bffa`](https://github.com/liujch1998/modded-nanogpt/commit/2a6bffa908f273b5307b39c1d14d4611c7322797).
The only training change was the schedule length. In the [preset command](#run-the-preset),
add `NUM_SCHEDULED_ITERATIONS=226` after `time env` and set `TRAIN_SEED` to a seed below. Four extension
steps bring the total to 230, or **30,146,560 training tokens**. Validation still scores
10,485,760 tokens.

### Choosing the schedule

Each seed-42 pilot trained from scratch and scored only the final model. We chose 230 steps
between the 220-step miss and the 240-step pass, then fixed that length for six new seeds.
The pilots are excluded from the confirmation statistics.

| Pilot steps | Training timer | Training start through loss | Validation loss |
|---:|---:|---:|---:|
| 200 | 2.739 s | 6.4900 s | 2.9376538 |
| 240 | 3.004 s | 6.5587 s | 2.9011683 |
| 220 | 2.804 s | 6.7798 s | 2.9238319 |

### Confirmation runs

| Seed | Training timer | Training start through loss | Setup through loss | Validation loss |
|---:|---:|---:|---:|---:|
| 201 | 2.904 s | 6.5005 s | 170.82 s | 2.9066608 |
| 202 | 2.965 s | 6.2941 s | 169.71 s | 2.9056070 |
| 203 | 2.877 s | 6.2144 s | 171.80 s | 2.9107621 |
| 204 | 2.932 s | 6.5478 s | 173.35 s | 2.9068396 |
| 205 | 2.881 s | 6.3432 s | 172.85 s | 2.9144197 |
| 206 | 3.010 s | 34.0648 s | 659.87 s | 2.9073927 |

The sample standard deviation of loss was 0.00334. A one-sided one-sample t-test against
2.92 gave **p = 0.000202**, with a 99% upper confidence bound of **2.91320** for mean loss.

Each run launched eight new processes and recomputed the retrieval hints. We locked the
670.40 GiB index in RAM and shared one read-only prefix directory across ranks in a
temporary copy of the trainer, saving about 21 GiB. Seeds 201–205 reused the resident index,
link tables and compiler caches. Seed 206 rebuilt the tables with empty compiler caches.
Its setup time includes 55.872 s to lock the index before launch. Setup through loss includes
warmup and scoring but excludes creating the original index, downloading data and teardown.

### Same-node comparison

The unmodified [stock Medium trainer](../train_gpt_medium.py) ran twice for 4,740 steps
each, scoring 2.9166 and 2.9176 in 1,046.368 s and 1,046.236 s on the training timer.
Both trainers stop the timer before validation forward passes. The hints timer includes
retrieval for validation.

| Measurement | 230-step hints | Stock Medium | Stock time / hints time |
|---|---:|---:|---:|
| Median training timer | 2.918 s | 1,046.302 s | 358.6× |
| Fresh setup through loss, one run each | 659.87 s | 2,010.87 s | 3.05× |
| Cached setup through loss, five hints runs (median) and one stock run | 171.80 s | 1,280.46 s | 7.45× |

> [!IMPORTANT]
> The 100B index overlaps validation. After method 5 applied its exclusion rule, 1,516,738
> positions (14.46%) retained matches at least 64 tokens long. At 99.59% of those positions,
> all 20 votes matched the target. A single occurrence can supply all 20 votes. These results
> measure performance with this index and cannot establish a held-out speedrun record.

## Optimized Track 2 recipe

The median training timer fell from **2.918 s to 0.5235 s** (5.57×) and the median from
training start through validation fell from **6.422 s to 0.8618 s** (7.45×). Mean validation loss
was **2.913973** over six compiled runs. For repeated launches, eager capture reached
the result in **37.06 s** from process start, including warmup and validation.

In the [32-seed comparison](#step-count-and-accuracy), 56 steps was the fastest
schedule with every loss below 2.92. Use 60 steps for a lower mean loss, or
[direct lookup](#six-seeds-with-empty-caches) to avoid building the link cache
for a short experiment.

`INFGRAM_RECIPE=track2` targets **2.92** on the same 10,485,760 validation targets as the
[230-step baseline](#track-2-results). It takes **56 steps** on eight H100s, with 98,304 training
tokens per step and 5,505,024 total. The Track 1 preset stays at 50 steps.

> [!IMPORTANT]
> The local 100B index contained 99.970% of the sampled validation spans. Method 5
> applies the same exclusion on both splits. Longer matches remain, as the
> [overlap audit](#track-2-results) shows. The new count tables also use the
> entire index. Discounting counts by one does not remove a particular document.
> These results cannot establish a held-out speedrun record.

### Run the optimized recipe

Start in the repository root with the same dependencies, cached attention kernel, FineWeb shards
and local GPT-2 index as [Track 1](#run-the-preset). The launcher uses all eight local GPUs.
The 100B index has 102,833,259,466 tokens and takes 670.40 GiB of host memory while resident.

```bash
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export DATA_PATH="$PWD"
export INFGRAM_EMB=1 INFGRAM_RECIPE=track2
export INFGRAM_INDEX=/data/jiacheng/v5_fineweb_100b_gpt2
export INFGRAM_METHOD_TRAIN=5 INFGRAM_METHOD_EVAL=5 INFGRAM_PREFETCH=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 HF_HUB_OFFLINE=1
unset NUM_SCHEDULED_ITERATIONS INFGRAM_THREADS TRACK2_GPU_LINKS
```

For the shortest training timer, use the compiled trainer and a private cache on local tmpfs.
The first run fills it with index-derived data. Later seeds can reuse the same directory
and compiler artifacts. Every seed starts training and scoring from scratch.

```bash
export INFGRAM_LINK_CACHE="$(mktemp -d /dev/shm/wolf-track2.XXXXXXXX)"
TRACK2_EAGER=0 TRAIN_SEED=601 bash run.sh
# Eager capture with the same cache cuts setup time on repeated launches.
TRACK2_EAGER=1 TRAIN_SEED=601 bash run.sh
```

For a single launch with no prebuilt link tables, set `TRACK2_EAGER=1` and leave
`INFGRAM_LINK_CACHE` unset. This captures CUDA graphs from eager PyTorch, builds a
3.06 GiB shared prefix directory and searches the suffix array directly. It still
builds the 31.41 GiB of index priors on the GPUs during setup.

```bash
env -u INFGRAM_LINK_CACHE TRACK2_EAGER=1 TRAIN_SEED=42 bash run.sh
```

For a first run with GCC and Triton 3.6, the optional
[launcher](../track_1_short/perf/precompile_triton.py) precompiles the Python and CUDA
headers once for all eight ranks. It sets `-O0` on the generated C argument wrappers only.
The GPU kernels use the same compilation settings. The helper uses a
private temporary directory for the header and removes it at exit.

```bash
env -u INFGRAM_LINK_CACHE TRACK2_EAGER=1 TRAIN_SEED=42 python -m track_1_short.perf.precompile_triton
```

With a cache directory, both modes use packed links. Without a cache directory, the compiled
trainer still builds temporary links each time.
The full cache takes 612.28 GiB, including 31.41 GiB of static priors. Budget about
1.4 TiB of host memory for a cached run. The cache uses a directory of 32 files
for this index. It becomes visible to subsequent launches only after all ranks finish.
The GPU builder requires eight peer-accessible Hopper GPUs and enough free device
memory before allocating the model. `TRACK2_GPU_LINKS=0` selects CPU construction.
Once all runs have finished, the private cache directory can be removed.

### What changes in the 56-step run

* The 256-wide, two-head transformer uses 768-wide MLPs, keeps the value embeddings
  at positions 8 and 10 and drops the learned hashed n-gram table. Attention and
  MLP blocks run at positions 0, 3, 8 and 10. The residual stream retains the skip
  connection and the mid-network hint injection. The schedule has 52 main steps and
  four full-vocabulary extension steps. The cached setup uses 10 lookup
  threads per rank on this 128-thread host. Direct lookup uses 16 per rank.
* All 20 primary method-5 IDs remain available. The auxiliary scan considers up to
  128 suffixes in training and 160 in validation, with a shorter scan for very short
  or long unanimous matches. For large intervals it reads groups of eight adjacent suffixes
  around evenly spaced midpoints to share cache lines. It keeps up to 96 distinct suggestions
  and 32 recent tokens. The upload stream counts the extra votes on the GPU.
* The trainer builds index statistics from raw tokens before timing. These include
  pair counts at distances 1–4, full-vocabulary continuations for the 126,976 most
  frequent consecutive pairs, and eight compressed tables. Each compressed table
  uses 2,097,152 two-token contexts and 2,048 output buckets. The two input spacings
  and four prediction distances share the same four-bit encoding.
* Warmup uses training inputs with placeholder hints and empty priors. The trainer
  restores the initial parameters and optimizer state.
  On the clock, the trainer combines pair log-ratios at four distances and projects
  incoming and outgoing associations onto this seed’s random token vectors. Each
  token then aggregates representations of neighbors in the opposite direction.
  Whitening keeps common directions from dominating the token embeddings.
  The clock also covers mask construction and all training and validation lookups.
  The launch measurements include the cost of constructing or loading the static
  count tables and search structures. The training timer excludes that work.
* Training adds unigram, bigram and trigram terms inside the loss kernel.
  The bigram and trigram log-ratio weights are 0.7 and 0.5. The learning rate
  decays to 80% of its starting value over the second half of the schedule.
  Adam uses squared decay factors except for the value embeddings, which follow
  a four-step update cycle. Auxiliary prediction weights are scaled by 0.7.
* Validation combines the neural scores, retrieved votes and static priors before the softcap.
  Secondary votes use their agreement with primary votes, concentration and
  match length to account for shared evidence.
  The model stores neural logits in FP8, applies the canonical tokenizer mask and normalizes
  in FP32 over all 50,304 columns in blocks of 65,536 tokens. The scoring coefficients
  were developed on FineWeb training shards 3, 8, 13 and 19. Pilot runs on the benchmark
  split guided recipe selection.

### Wall time by launch mode

The **training timer** is the final `train_time` printed with `val_loss`. The step-56
progress update comes before finalization. **Through loss** starts with training and adds
full validation. The last two columns start at process launch and include warmup. Exit
also includes teardown. Each row gives the median for the indicated launches.

| Mode | Runs | Training timer | Through loss | Launch to loss | Launch to exit |
|---|---:|---:|---:|---:|---:|
| Compiled, empty caches | 1 | 0.6680 s | 1.0066 s | 304.09 s | 316.54 s |
| Compiled, reused caches | 5 | 0.5180 s | 0.8557 s | 78.25 s | 90.03 s |
| Eager, reused caches | 6 | 0.5695 s | 0.9178 s | 37.06 s | 47.89 s |
| Direct, empty caches | 1 | 4.9500 s | 5.2889 s | 109.77 s | 117.90 s |
| Direct, empty caches and precompiled headers | 1 | 4.9970 s | 5.3362 s | 82.99 s | 91.20 s |

The first compiled launch (seed 601) built the link tables and started with empty
Inductor and Triton directories. The other five compiled runs and all six eager runs
reused those caches. The [230-step baseline](#track-2-results) took 171.80 s from
launch to loss with warm caches. The 56-step recipe took 78.25 s compiled and
37.06 s with eager capture (4.64× faster than the earlier baseline).

The two direct launches used seed 42, separate empty compiler directories and no link
cache. They scored 2.9112978 and 2.9112682 respectively. Header preparation is
included in the last row. In these two launches, precompiling the headers cut
26.78 s from startup through loss. Both runs are outside the confirmation statistics.

All launches used the same eight H100 80 GB GPUs, Python 3.12, PyTorch 2.10.0+cu128
and Triton 3.6.0. The external index was resident in the host page cache. Every run
verified residency. The times exclude downloading data and constructing the original
suffix index. The earlier baseline also locked the index in memory for its fresh run.

### Schedule selection

The first 66-step pilot met the target on two of six launches with seeds 401–406.
Its mean loss was 2.9232307 and its median training timer was 0.575 s.

The subsequent screening covered 6,038 runs across 1,370 configurations, including
repeated timing trials in reused processes. That search repeatedly used the same
validation split. For six screening seeds, reducing the chosen recipe from 56 to 54
steps saved 14 ms on the median timer and raised mean loss from 2.91176 to 2.91724.
The 56-step schedule gives more headroom.

An initial confirmation on seeds 501–506 with 12 threads per rank gave mean loss
2.911472, a median training timer of 0.566 s and 0.9076 s through loss. The final
runtime changes initialize weights on the GPU, allow several seeds per launch, and
use 10 lookup threads per rank with the cache. In 16 paired trials with compiled
training, 10 threads beat 12 in 13 pairs and saved a median 31.5 ms. The GPU uses
a different random number stream, so identical seeds across versions can give
different initial weights.
The final confirmation uses new seeds and excludes all earlier trials.

### Per-seed measurements

Each run started eight new processes. The schedule, index, input stream, target count
and scoring rule were fixed before testing these seeds.

| Seed | Compiled loss | Timer | Through loss | Eager loss | Timer | Through loss |
|---:|---:|---:|---:|---:|---:|---:|
| 601 | 2.9133692 | 0.668 s | 1.0066 s | 2.9135418 | 0.551 s | 0.8888 s |
| 602 | 2.9150383 | 0.531 s | 0.8689 s | 2.9144044 | 0.578 s | 0.9163 s |
| 603 | 2.9181612 | 0.510 s | 0.8493 s | 2.9139161 | 0.561 s | 0.8994 s |
| 604 | 2.9109416 | 0.529 s | 0.8679 s | 2.9105830 | 0.581 s | 0.9192 s |
| 605 | 2.9156673 | 0.518 s | 0.8557 s | 2.9138966 | 0.560 s | 0.9365 s |
| 606 | 2.9106624 | 0.516 s | 0.8540 s | 2.9122822 | 0.589 s | 0.9275 s |

| Capture | At or below 2.92 | Mean loss | Sample SD | Highest loss | 99% upper bound | One-sided p |
|---|---:|---:|---:|---:|---:|---:|
| Compiled | 6/6 | 2.9139733 | 0.0029004 | 2.9181612 | 2.9179576 | 0.001901 |
| Eager | 6/6 | 2.9131040 | 0.0014284 | 2.9144044 | 2.9150662 | 3.805e-05 |

Each row uses a one-sided, one-sample t-test against a mean of 2.92 with a lower
alternative. The upper bound is for the mean across seeds on these fixed data.
The test cannot resolve the index overlap described above.

### Six seeds in one launch

To measure several seeds with one warmup, pass comma-separated integers in
`TRAIN_SEED`. Use the same environment and link cache as for a single cached run.

```bash
TRACK2_EAGER=1 TRAIN_SEED=601,602,603,604,605,606 bash run.sh
```

Every seed gets new parameters, an empty optimizer, fresh tail averages and new data
loaders. The workers reuse the index, read-only statistics, memory buffers and CUDA
graphs. The trainer checks graph addresses after each reset and reruns the timed
projection, mask construction, retrieval, training and validation. GPU reductions can
still give small differences when repeating a seed.

| Mode | Six process launches | One launch | Through sixth loss | Speedup | Mean loss | Highest loss |
|---|---:|---:|---:|---:|---:|---:|
| Compiled | 541.69 s | 97.44 s | 84.08 s | 5.56× | 2.913027 | 2.916947 |
| Eager | 286.00 s | 52.35 s | 40.91 s | 5.46× | 2.912767 | 2.914933 |

The first two timing columns include setup and teardown with reusable caches. For
each mode the separate-launch total sums the runs for seeds 602–606 and a new cached
run for seed 601. The one-launch column covers all six seeds including resets.
These extra runs are excluded from the per-seed confirmation statistics.

### Six seeds with empty caches

These two eager launches started with separate empty compiler directories and no
prebuilt links. Both used the precompiled-header launcher, the resident index and
seeds 601–606. Each row represents a single process launch, including header preparation.

| Lookup | First result | Sixth result | Exit | At or below 2.92 | Mean loss |
|---|---:|---:|---:|---:|---:|
| Direct | 83.73 s | 110.99 s | 119.24 s | 6/6 | 2.912747 |
| Build links on eight GPUs | 147.94 s | 152.30 s | 163.75 s | 6/6 | 2.913176 |

For six seeds with empty caches, direct lookup reached the sixth loss
41.315 s sooner. Building packed links pays the construction cost once and leaves
the tables available for later launches.

### Step count and accuracy

Seven more compiled launches used the same 32 new seeds (701–732). Each launch shared
a warmup and ran the seeds in order, resetting the model and optimizer each time.
We tested 58, 52, 56, 60 and 54 steps in order, then added 53 and 55 steps to check
the boundary. Each row gives median times and a one-sided 99% upper bound for
that schedule’s mean loss.
These runs are separate from the six independent launches above.

| Steps | Main steps | At or below 2.92 | Mean loss | Highest loss | 99% upper bound | Timer | Through loss |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 52 | 48 | 14/32 | 2.920267 | 2.923605 | 2.921095 | 0.5000 s | 0.8397 s |
| 53 | 49 | 25/32 | 2.918364 | 2.922891 | 2.919246 | 0.4820 s | 0.8207 s |
| 54 | 50 | 31/32 | 2.917472 | 2.921985 | 2.918192 | 0.5090 s | 0.8481 s |
| 55 | 51 | 30/32 | 2.915744 | 2.926029 | 2.916973 | 0.5320 s | 0.8712 s |
| 56 | 52 | 32/32 | 2.912202 | 2.917317 | 2.913031 | 0.5315 s | 0.8707 s |
| 58 | 54 | 27/32 | 2.912767 | 2.929206 | 2.915493 | 0.5375 s | 0.8763 s |
| 60 | 56 | 32/32 | 2.904314 | 2.908899 | 2.905307 | 0.5400 s | 0.8789 s |

**53 steps** gave the shortest median timer in this comparison among schedules
that met the mean-loss criterion. Seven of the 32 seeds exceeded 2.92.
[Fresh launches](#independent-check-of-the-53-step-schedule) did not repeat the gain.
The **56-step default** was the fastest schedule with 32 of 32 passes.
**60 steps** reduced mean loss by 0.00789 relative to 56 steps.
The 99% paired confidence interval for that reduction was 0.00718–0.00859.
The difference between their median training timers was 8.5 ms. Timings can
vary by launch, so small gaps may change across machines or repeats.

Set `NUM_SCHEDULED_ITERATIONS` to the main-step count in the second column.
The trainer adds four extension steps. For example, to run 60 total steps
with the same cached setup, use

```bash
NUM_SCHEDULED_ITERATIONS=56 TRACK2_EAGER=0 TRAIN_SEED=701 bash run.sh
```

### Independent check of the 53-step schedule

Among schedules with one-sided p < 0.01 in the 32-seed comparison, **53 steps**
had the shortest median timer. The sweep used known benchmark data for selection.
To check that choice separately, eight more compiled launches used seeds 801–808
and reused the compiler and link caches. Only the step count and seed changed from
the default cached command.

```bash
NUM_SCHEDULED_ITERATIONS=49 TRACK2_EAGER=0 TRAIN_SEED=801 bash run.sh
```

| Seed | Loss | Timer | Through loss | Launch to loss |
|---:|---:|---:|---:|---:|
| 801 | 2.9181323 | 0.513 s | 0.8516 s | 77.88 s |
| 802 | 2.9190919 | 0.538 s | 0.8768 s | 78.79 s |
| 803 | 2.9166980 | 0.543 s | 0.8824 s | 79.72 s |
| 804 | 2.9175775 | 0.534 s | 0.8722 s | 77.34 s |
| 805 | 2.9204044 | 0.526 s | 0.8786 s | 79.59 s |
| 806 | 2.9202104 | 0.531 s | 0.8693 s | 78.64 s |
| 807 | 2.9190962 | 0.537 s | 0.8846 s | 79.11 s |
| 808 | 2.9181092 | 0.512 s | 0.8508 s | 77.51 s |

On these independent launches, 6/8 losses were at or below 2.92.
Mean loss was **2.9186650** (sample SD 0.0012776, upper 99% bound
2.9200192, one-sided p = 0.01062). The median timer was
**0.5325 s**, and the median through validation was
**0.8745 s**. The launch-to-loss median was
78.72 s. The eight-launch test missed the p < 0.01 criterion.
It also did not reproduce the timing advantage. The [56-step default](#optimized-track-2-recipe)
had a shorter median timer and more margin below 2.92 in independent launches.

A separate compiled launch used seeds 901–932 with one warmup. This second sample
size was fixed before either follow-up began. Of these 32 runs, 26 finished at or below
2.92. Mean loss was **2.9185425** (sample SD 0.0019472, upper 99% bound
2.9193868, one-sided p = 9.486e-05). The median timer was 0.4830 s
and the median through validation was 0.8227 s. These results reproduced the
shorter timer in the shared process. The two samples are reported separately.

### Sensitivity to the scoring data

With the recipe fixed, four extra runs used seed 601 and eager capture. Each trained
on the same prefix as the standard run, then scored 10,485,760 targets from a separate
FineWeb training shard. These samples were outside the training prefix and the four shards
used to develop the scoring coefficients. None is a clean test set for this index.

For each slice, the audit searched the index for non-overlapping 64-token input spans
without a document boundary. The percentages count spans present at least once and
at least twice before any retrieval exclusions.

| Scoring slice | Spans checked | In index | At least twice | Loss |
|---|---:|---:|---:|---:|
| Validation | 148,860 | 99.970% | 15.950% | 2.9135418 |
| Training shard 10 | 148,581 | 99.974% | 14.461% | 3.0060279 |
| Training shard 12 | 148,948 | 99.948% | 13.759% | 3.0015595 |
| Training shard 14 | 148,409 | 99.967% | 12.633% | 3.0641711 |
| Training shard 17 | 149,094 | 99.941% | 14.271% | 2.9378216 |

The extra runs have a mean loss of 3.002395. They are outside
the benchmark statistics. Loss varies across slices even when the fraction of spans in the
index is similar.

### Correctness checks

The reference loader and the optimized loader returned identical input IDs, target
IDs and attention boundaries for all eight rank slices of the 56-step training
schedule and all five validation batches. Direct suffix search, packed links,
the compressed inverse and GPU voting agreed on all 2,494,562,304 output fields.
Additional tests covered modified and repeated sequences and checked whether a
change at one position could affect an earlier lookup.

The GPU copies of the 31.41 GiB of priors matched the shared table on all eight
devices. All 503 checksums covering the cached priors also matched the earlier
independent build and the new cold start with eager capture. These checks verify
the implementation on this index. The overlap with validation remains.

## Timing variation across Track 2 cache builds

Repeating the 56-step compiled run with a rebuilt cache gave **0.4495 s** on the
training timer and **0.7879 s** through validation. The first six launches
gave 0.5235 s and 0.8618 s. The second group used the same six seeds and fresh processes,
with the cache from the [eager build](#six-seeds-with-empty-caches) ready for all six launches.
The first group included one cold launch. Its five warm launches had a median timer of 0.5180 s.

| Seed | Loss | Timer | Through loss | Launch to loss |
|---:|---:|---:|---:|---:|
| 601 | 2.9195113 | 0.440 s | 0.7782 s | 77.12 s |
| 602 | 2.9132812 | 0.444 s | 0.7821 s | 76.10 s |
| 603 | 2.9177783 | 0.447 s | 0.7854 s | 76.00 s |
| 604 | 2.9114494 | 0.452 s | 0.7904 s | 74.76 s |
| 605 | 2.9142327 | 0.460 s | 0.7985 s | 76.64 s |
| 606 | 2.9126732 | 0.490 s | 0.8289 s | 75.15 s |

All six repeats passed. Mean loss was **2.9148210**, with sample SD 0.0031446,
an upper one-sided 99% bound of 2.9191408 and p = 0.00499. The two groups
are separate estimates for the same seeds. The executable code was unchanged.

### Host memory placement

The host has two NUMA nodes. We repeated the 32-seed comparison at 56 steps on three
additional cache builds, using seeds 701–732 and a shared warmup for each. The same
compiled command ran after each build. Only the third build requested interleaved
allocation across both nodes. The fourth returned to the default allocation policy.
All cached prior tables matched the original checksums.

The first two percentages estimate the share of the inverse and link tables on NUMA
node 0. We sampled pages in each of the 32 cache files. The first cache was released
before the placement study, so there is no measurement for that row.

| Cache build | Inverse on node 0 | Links on node 0 | At or below 2.92 | Mean loss | Timer | Through loss |
|---|---:|---:|---:|---:|---:|---:|
| Original | — | — | 32/32 | 2.912202 | 0.5315 s | 0.8707 s |
| Rebuilt | 78.3% | 27.0% | 32/32 | 2.912308 | 0.4365 s | 0.7763 s |
| Interleaved | 50.0% | 50.0% | 32/32 | 2.912155 | 0.4565 s | 0.7954 s |
| Default again | 58.5% | 49.4% | 32/32 | 2.912131 | 0.4680 s | 0.8070 s |

The interleaved build took 109.38 s to construct the links versus 68.29 s for
the next default build. Its 0.4565 s median timer fell between the two recent
default builds (0.4365 s and 0.4680 s). We kept the default allocation policy.
With one 32-seed launch per build and no placement sample for the first cache,
the cause of the timing change is uncertain. Repeat measurements across cache
builds before attributing a small speedup to a change in the trainer.
