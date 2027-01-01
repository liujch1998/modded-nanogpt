# Track 2 best recipe

**Use `INFGRAM_RECIPE=track2` for the 2.92 target on `wolf`.** The preset takes 56 updates
on eight H100s. Six independent compiled launches averaged **2.91397 validation loss**.
Median time was **0.5235 s for training** and **0.8618 s through validation**. For a warm
launch, eager capture reached the result in **37.06 s** including startup and warmup.

[Run the recipe](#run-the-recipe) · [Read the timings](#read-the-timings) ·
[How it works](#how-it-works) · [Measurements](#measurements) ·
[Experiment history](TRACK2_EVOLUTION_HISTORY.md)

> [!IMPORTANT]
> The local FineWeb 100B index contained **148,816 of 148,860** sampled 64-token
> validation spans (99.970%). Method 5 still retained a match of at least 64 tokens at
> 14.46% of validation positions. The count tables also use the entire index. These are
> results with overlapping data. They cannot establish a held-out speedrun record.
> See the [overlap audit](TRACK2_EVOLUTION_HISTORY.md#what-the-index-overlap-means).

## Run the recipe

Choose the mode by the time you want to minimize. The original index was already in host
RAM for every measurement. A cold start here means empty compiler and link caches.

| Goal | Mode | Training timer | Launch to result |
|---|---|---:|---:|
| One run from cold | [Direct lookup with precompiled headers](#one-run-from-cold) | 4.9970 s | 82.99 s |
| Shortest benchmark timer with a warm cache | [Compiled with packed links](#repeated-runs-with-a-cache) | 0.5180 s | 78.25 s |
| Fastest warm launch | [Eager with packed links](#repeated-runs-with-a-cache) | 0.5695 s | 37.06 s |
| Six seeds with one warmup, warm cache | [Eager with a seed list](#several-seeds-in-one-launch) | 0.5595 s per seed | 40.91 s to the sixth result |

The direct lookup row is a single run. The other training times are medians. The
headline 0.5235 s includes one cold compiled launch and the five warm launches above.
See [measurements](#measurements) for the individual runs.

### Environment

Run from the root of the `wolf` checkout with the Track 2 changes. The entry point is
[run.sh](../run.sh), which starts eight ranks of [train_gpt.py](../train_gpt.py).
The [stock Medium trainer](../train_gpt_medium.py) is a separate baseline.

Activate your Python environment. Follow the
[repository setup](../README.md#running-the-current-record) for dependencies, GPT-2
FineWeb shards and the patched FlashAttention-3 kernel. The benchmark used Python
3.12, PyTorch 2.10.0+cu128, Triton 3.6.0, CUDA 13 for FlashAttention, a C++17 compiler
with OpenMP and **8 × H100 80 GB**. The offline setting below assumes the attention
kernel is already cached. Adjust the local paths to match your host.

```bash
cd /data/jiacheng/modded-nanogpt
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export DATA_PATH="$PWD" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
export INFGRAM_EMB=1 INFGRAM_RECIPE=track2
export INFGRAM_INDEX=/data/jiacheng/v5_fineweb_100b_gpt2
export INFGRAM_METHOD_TRAIN=5 INFGRAM_METHOD_EVAL=5 INFGRAM_PREFETCH=1
unset INFGRAM_THREADS NUM_SCHEDULED_ITERATIONS TRACK2_GPU_LINKS
```

The index is a separate reversed GPT-2 suffix index with 102,833,259,466 tokens.
The trainer reads its `tokenized` and `table` files alongside the training and validation
shards in `data/fineweb10B/`. Check the files and memory budget before launching.

```bash
ls -lh "$INFGRAM_INDEX"/{tokenized,table} \
  data/fineweb10B/fineweb_{train_000001,val_000000}.bin
df -h /dev/shm
free -h
```

| Allocation | Direct lookup | Reusable packed links |
|---|---:|---:|
| Original index in host RAM, shared across ranks | 670.40 GiB | 670.40 GiB |
| Additional host memory in shared files | 3.06 GiB | 612.28 GiB |
| Static count tables on each GPU | 31.41 GiB | 31.41 GiB |

The 612.28 GiB includes the host copy of the count tables. Budget about **1.4 TiB of
host RAM** for a cached run, including at least 613 GiB free on the local RAM disk.
Shared memory counts toward host RAM. Direct lookup needs room for the original index,
prefix directory, operating system and training buffers. Each launch checks that the
index is resident on all ranks. Loading it from storage adds time to the figures here.

### Optional cold start

To measure a cold launch without deleting any existing compiler artifacts, point
Inductor and Triton at a new directory. Do this once before the cold run. Keep these
variables and the same link directory for its warm repeats. Skip this step during
normal use to reuse your current compiler caches.

```bash
track2_compilers="$(mktemp -d)"
export TORCHINDUCTOR_CACHE_DIR="${track2_compilers:?}/inductor"
export TRITON_CACHE_DIR="$track2_compilers/triton"
```

### One run from cold

With `TRACK2_EAGER=1` and `INFGRAM_LINK_CACHE` unset, the CPU searches the suffix array
directly. The launch creates a temporary shared prefix directory and computes the static
statistics on the GPUs. It leaves no packed link cache.

```bash
env -u INFGRAM_LINK_CACHE TRACK2_EAGER=1 TRAIN_SEED=42 \
  python -m track_1_short.perf.precompile_triton
```

This optional [launcher](../track_1_short/perf/precompile_triton.py) shares a GCC
precompiled header across the eight ranks. It changes compilation of the C argument
wrappers only. With another compiler or an incompatible Triton layout, use the standard
launcher in place of the command above.

```bash
env -u INFGRAM_LINK_CACHE TRACK2_EAGER=1 TRAIN_SEED=42 bash run.sh
```

### Repeated runs with a cache

Create the private cache directory **once**. Keep the same path for subsequent launches.
The block prints the path so you can export it again in another shell.

```bash
INFGRAM_LINK_CACHE="$(mktemp -d /dev/shm/wolf-track2.XXXXXXXX)" && export INFGRAM_LINK_CACHE
printf '%s\n' "${INFGRAM_LINK_CACHE:?cache directory creation failed}"
```

On an empty directory, the first job builds the packed links and priors. Run one seed
below or go straight to the [six independent launches](#six-separate-launches).

```bash
TRACK2_EAGER=0 TRAIN_SEED=601 bash run.sh
```

The GPU builder uses eight peer-accessible Hopper GPUs before allocating the model.
`TRACK2_GPU_LINKS=0` selects CPU link construction. Subsequent jobs find the published
files by index identity and layout version. Keep both index files unchanged. To compare
the two modes on the same cache, run these commands in the same shell.

```bash
TRACK2_EAGER=0 TRAIN_SEED=602 bash run.sh
TRACK2_EAGER=1 TRAIN_SEED=602 bash run.sh
```

Compiled mode uses `torch.compile` before graph capture. Eager mode captures CUDA graphs
from PyTorch directly. Both modes use packed links when a cache directory is set.
With the directory **unset**, compiled mode still builds temporary packed links each time.
Only eager mode selects direct lookup in that case.

The cached path defaults to 10 CPU lookup workers per rank on this preset. Direct lookup
uses 16. `INFGRAM_THREADS` overrides both. After every job using the cache has exited,
remove only the private directory you created to reclaim its RAM.

### Several seeds in one launch

A comma-separated `TRAIN_SEED` list shares the process group, index, static priors,
allocated buffers and captured graphs. Each seed gets fresh weights, optimizer state,
tail averages and loaders. The trainer repeats the timed projection, lookups, training
and validation from the beginning of the same streams.

```bash
TRACK2_EAGER=1 TRAIN_SEED=601,602,603,604,605,606 bash run.sh
```

With the warm cache above, this took **40.91 s to the sixth loss** and **52.35 s to exit**.
Six separate warm launches took 286.00 s including exit.

### Six separate launches

To reproduce the compiled confirmation, set up the [environment](#environment), use
[empty compiler caches](#optional-cold-start) and create an empty
[link directory](#repeated-runs-with-a-cache). Run this loop as the first use of
those directories. Seed 601 builds the cache and seeds 602–606 reuse it. To measure the
warm eager comparison, change `TRACK2_EAGER=0` to `TRACK2_EAGER=1` inside the loop
and run it again with the same directories.

```bash
(
  set -e
  export INFGRAM_LINK_CACHE="${INFGRAM_LINK_CACHE:?set the private link directory}"
  for seed in 601 602 603 604 605 606
  do
    TRACK2_EAGER=0 TRAIN_SEED="$seed" bash run.sh
  done
)
```

### Lower loss at 60 steps

`NUM_SCHEDULED_ITERATIONS` counts main steps. Four full-vocabulary steps follow.
Leave it unset for 52 + 4. For 56 + 4 with the same cache, run

```bash
NUM_SCHEDULED_ITERATIONS=56 TRACK2_EAGER=0 TRAIN_SEED=701 bash run.sh
```

In the [32-seed comparison](TRACK2_EVOLUTION_HISTORY.md#why-56-steps), this reduced mean
loss from 2.91220 to 2.90431. The median timer increased by 8.5 ms in that comparison.
Timing varied more than this across cache builds.

## Read the timings

**Warm caches** mean the compiler artifacts and shared index tables already exist.
**Loading the cache** still takes work on every launch. The ranks map the tables,
verify index residency and copy slices of the priors to the GPUs, which exchange
them over NVLink.

**Warmup** prepares the kernels and captures CUDA graphs. For this 56-step schedule,
the trainer visits 23 representative steps with placeholder hints across five graph
configurations. It then restores the initial weights and optimizer state. Cache loading
and warmup overlap, so adding their individual durations would double-count time.

| Clock | Starts | Stops |
|---|---|---|
| Training timer | After setup and warmup | After finalization, validation lookup, transfers and synchronization across ranks |
| Through validation | Same start as training | After scoring all five validation batches and reducing the loss |
| Launch to result | Process launch | When rank 0 reports the loss |
| Launch to exit | Process launch | After shutdown, as measured by shell `time` |

The training timer includes the seed-specific embedding projection, construction of the
tokenizer mask and all training and validation lookups. The static index tables are
built or loaded during setup. Only the launch measurements include that cost.
Downloading the inputs and building the original suffix index are outside all four clocks.

For example, the warm compiled run on seed 602 printed these lines.

```text
step:56/56 train_time:409ms step_avg:7.31ms
step:56/56 val_loss:2.9150383 train_time:531ms step_avg:9.47ms
Elapsed from training start through validation loss: 0.8689s
```

Read **531 ms** from the line containing `val_loss`. The 409 ms progress message came
before finalization. Validation added about 338 ms. The same run took 77.751 s from
launch to the result and 89.739 s to exit.

To measure launch time separately, use this wrapper from the repository root with the
environment and cache above. It timestamps the first and any subsequent losses using a
monotonic clock. Rank 0 also prints the path of its log under `logs/`.

```bash
TRACK2_EAGER=0 TRAIN_SEED=602 python - <<'PY'
import subprocess
import time

start = time.perf_counter()
with subprocess.Popen(["bash", "run.sh"], stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True) as job:
    for line in job.stdout:
        elapsed = time.perf_counter() - start
        print(line, end="", flush=True)
        if "val_loss:" in line and "train_time:" in line:
            print(f"Launch to result {elapsed:.3f} s", flush=True)
print(f"Launch to exit {time.perf_counter() - start:.3f} s")
raise SystemExit(job.returncode)
PY
```

## How it works

The [model](../track_1_short/model/gpt.py) has a hidden width of 256
and two attention heads. It runs attention and 768-wide MLPs at positions 0, 3, 8
and 10 in an 11-position residual stream. It keeps the skip connection and the mid-network
hint injection. Value embeddings remain at 8 and 10. The learned hashed n-gram table is off.

### Three uses of the index

1. **Token initialization** uses the
   [prior builder](../track_1_short/perf/kernels/infgram_prior.py) to count token pairs
   at distances 1–4 before timing. On the clock, each GPU
   projects a slice of the association matrix onto the seed's random output weights.
   It blends 47.5% of the initial projection with 52.5% of one whitened power iteration,
   then pools the opposite-direction representations of neighboring tokens. Half of each
   vector describes common followers and half common predecessors. The result initializes
   both input and output embeddings.
2. **Retrieval** uses the [native reader](../track_1_short/infgram.cpp) to search with
   the input prefix alone. It keeps all 20 method-5 votes and scans up to 128
   auxiliary suffixes in training or 160 in validation. The
   [GPU counter](../track_1_short/perf/kernels/infgram_votes.py) aggregates the extra
   votes on the upload stream. Each output row includes up
   to 96 distinct suggestions and 32 recent tokens. Validation lookup runs alongside training.
3. **Candidate scoring** during training combines unigrams with bigram and trigram
   log-ratios weighted by 0.7 and 0.5. The 126,976 most frequent adjacent pairs have
   full-vocabulary continuation rows. Validation also uses eight compressed tables
   covering two context spacings and four prediction distances. Each stores four-bit
   scores for 2,097,152 contexts and 2,048 output buckets. The
   [vote adjustment](../track_1_short/perf/kernels/infgram_bias.py) accounts for
   overlap between primary and secondary evidence. A dedicated
   [Triton loss kernel](../track_1_short/perf/kernels/eval_ce.py) combines the adjusted
   logits with the priors, applies the softcap and canonical mask, and normalizes in FP32.

### Training schedule

Each update consumes 12,288 tokens per rank, **98,304 total**. The full run sees
**5,505,024 training tokens**. Steps below are numbered from 1. The
[stage table](../track_1_short/config.py) and
[candidate schedule](../track_1_short/sampled_softmax.py) determine the boundaries.

| Steps | Document cap | Segment cap | Short / long attention windows | Training softmax columns |
|---|---:|---:|---:|---:|
| 1–15 | 896 | 896 | 128 / 384 | 10,240 |
| 16–32 | 2,048 | 2,048 | 384 / 896 | 10,240 |
| 33–41 | 3,072 | 2,560 | 640 / 1,408 | 14,336 |
| 42–52 | 3,072 | 2,560 | 640 / 1,408 | 24,576 |
| 53–56 | 3,072 | 2,560 | 768 / 1,664 | 50,304 |

The [learning rate](../track_1_short/schedule.py) decays to 80% over the second half
of the main schedule. ANVIL starts its fast momentum at 0.58. The
[optimizer configuration](../track_1_short/training.py) squares Adam's decay factors
to shorten its memory, except for value embeddings on their own four-step cycle.
Auxiliary prediction weights start at 0.35 and 0.175. Only the next token contributes
from step 33. Final validation uses a 2,560-token long window and the full 50,304
padded columns for all **10,485,760 targets**.

## Measurements

Each single-seed run started eight new processes. Times are medians within each row.
Empty and reused refer to the compiler and derived index caches. Direct runs used seed
42 with separate empty compiler directories.

| Mode | Runs | Training | Through validation | Launch to result | Launch to exit |
|---|---:|---:|---:|---:|---:|
| Compiled, empty | 1 | 0.6680 s | 1.0066 s | 304.09 s | 316.54 s |
| Compiled, reused | 5 | 0.5180 s | 0.8557 s | 78.25 s | 90.03 s |
| Eager, reused | 6 | 0.5695 s | 0.9178 s | 37.06 s | 47.89 s |
| Direct, empty | 1 | 4.9500 s | 5.2889 s | 109.77 s | 117.90 s |
| Direct, empty with precompiled headers | 1 | 4.9970 s | 5.3362 s | 82.99 s | 91.20 s |

### Six independent launches per mode

Compiled seed 601 built the cache. Compiled seeds 602–606 and all six eager launches
reused it. The direct runs above scored 2.9112978 and 2.9112682 and are excluded here.

| Seed | Compiled loss | Training | Through validation | Eager loss | Training | Through validation |
|---:|---:|---:|---:|---:|---:|---:|
| 601 | 2.9133692 | 0.668 s | 1.0066 s | 2.9135418 | 0.551 s | 0.8888 s |
| 602 | 2.9150383 | 0.531 s | 0.8689 s | 2.9144044 | 0.578 s | 0.9163 s |
| 603 | 2.9181612 | 0.510 s | 0.8493 s | 2.9139161 | 0.561 s | 0.8994 s |
| 604 | 2.9109416 | 0.529 s | 0.8679 s | 2.9105830 | 0.581 s | 0.9192 s |
| 605 | 2.9156673 | 0.518 s | 0.8557 s | 2.9138966 | 0.560 s | 0.9365 s |
| 606 | 2.9106624 | 0.516 s | 0.8540 s | 2.9122822 | 0.589 s | 0.9275 s |

| Mode | ≤ 2.92 | Mean loss | Sample SD | 99% upper bound | One-sided p | Median training | Median through validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compiled | 6/6 | 2.913973 | 0.002900 | 2.917958 | 0.001901 | 0.5235 s | 0.8618 s |
| Eager | 6/6 | 2.913104 | 0.001428 | 2.915066 | 0.0000381 | 0.5695 s | 0.9178 s |

The one-sample t-test uses a lower alternative against a mean of 2.92. The upper bound
is one-sided. Both describe variation across seeds on these fixed data. Repeating the
six compiled launches on a rebuilt warm cache gave **0.4495 s** for training and
**0.7879 s** through validation. See [repeatability](TRACK2_EVOLUTION_HISTORY.md#repeatability)
for the spread across four cache builds and the [230-step baseline](BEST_RECIPE.md#track-2-results)
for the earlier comparison.
