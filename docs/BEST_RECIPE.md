# Infgram recipes for Tracks 1 and 2

[Track 1 · 50 steps](#measured-results) · [Track 2 · 230 steps](#track-2-results)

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
