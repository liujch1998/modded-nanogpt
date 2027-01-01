# How the Track 2 recipe evolved

*December 31, 2026 · `wolf` · eight H100 80 GB GPUs · FineWeb 100B GPT-2 index*

The goal was to minimize wall time to the
[2.92 validation loss target](../README.md#speedrun-track-2-gpt-2-medium).
Our first confirmed schedule for the [Track 1 hint model](EVOLUTION_HISTORY.md) used
230 steps. The [new recipe](TRACK2_BEST_RECIPE.md) takes **56 steps**.
It uses token counts from the index to initialize the embeddings and score predictions,
then trains a smaller transformer on 82% fewer tokens.

| Median on the same host | 230-step baseline | 56-step recipe | Speedup |
|---|---:|---:|---:|
| Training timer, six compiled launches each | 2.918 s | 0.5235 s | **5.57×** |
| Training start through validation, same launches | 6.42185 s | 0.8618 s | **7.45×** |
| Warm launch to result, compiled | 171.80 s | 78.25 s | **2.20×** |
| Warm launch to result, switching to eager capture | 171.80 s | 37.06 s | **4.64×** |

Mean loss rose from **2.90861 to 2.91397**. Both groups passed on all six seeds.
The speedups compare complete recipes. Model architecture, index statistics, data volume
and execution changed together. Warm launch medians use five compiled runs per recipe
and six eager runs. The six-run training comparisons each include one cold launch.

> [!IMPORTANT]
> The index contained **99.970% of sampled validation spans**. The aggregate statistics
> also draw on the overlapping text. The results describe this particular index and split.
> See [what the index overlap means](#what-the-index-overlap-means) before interpreting
> the losses as evidence of generalization.

## How to read the experiments

- The **training timer** is the final `train_time` printed with `val_loss`. It includes
  validation retrieval. **Through validation** adds the forward passes and loss reduction
  on all 10,485,760 targets. **Launch to result** also includes process startup, index
  preparation, compilation and warmup. [The timing guide](TRACK2_BEST_RECIPE.md#read-the-timings)
  shows where to find each measurement.
- A **fresh launch** starts eight processes. It can reuse warm caches. In **screening**,
  the same processes reused model storage and captured graphs across trials. Each seed
  started from a reset model and optimizer, read the token streams again and ran its own
  lookups. Screening times exclude startup.
- The [benchmark criterion](../README.md#rules) concerns mean loss across runs. We used
  a one-sided t-test against 2.92 with a lower alternative and a p < 0.01 threshold.
  We also counted individual losses at or below 2.92. Each schedule was scored at its
  end. Its length affects the stages and the learning rate.

## 1. Establish the baseline

The unmodified [Medium trainer](../train_gpt_medium.py) ran 4,740 steps twice, reaching
2.9166 and 2.9176 in 1,046.368 s and 1,046.236 s on the training timer. For the retrieval
baseline we used `INFGRAM_RECIPE=hints100b` at `2a6bffa`, including the 256-wide model,
20 method-5 votes and 131,072 tokens per update. The benchmark shared one read-only
prefix directory across ranks and locked the index in memory. We varied the schedule length.

| Seed 42 pilot | Training timer | Through validation | Loss |
|---|---:|---:|---:|
| 200 steps | 2.739 s | 6.4900 s | 2.93765 |
| 220 steps | 2.804 s | 6.7798 s | 2.92383 |
| 240 steps | 3.004 s | 6.5587 s | 2.90117 |

We picked 226 main steps plus four extension steps between the 220-step miss and the
240-step pass. [Seeds 201–206](BEST_RECIPE.md#confirmation-runs) confirmed the choice,
with a highest loss of 2.91442 and a one-sided p of 0.000202. This used **30,146,560
training tokens**. The median time spent after the training timer stopped was 3.529 s,
computed as the median of each run's own difference. Validation alone took longer than
training, so shortening the schedule could address only part of the wall time.

## 2. Make short runs learn more from the index

The earlier model used retrieved continuations to adjust both hidden states and output
logits. A short training run still had to learn basic token associations. We built
[index statistics](../track_1_short/perf/kernels/infgram_prior.py) that can be shared by
all seeds, including frequent two-token contexts, token pairs at four distances and
compressed counts for less frequent contexts. These supplied initial token vectors
and a prior for scoring the next token.

The first 66-step pilot cut the batch to 98,304 tokens, narrowed MLPs from 1,024 to
768 and removed the learned hashed n-gram table. It kept the seven attention blocks
and ten MLPs of the earlier model. The initial weights on the bigram and trigram
log-ratios were 0.6 and 0.4. We also avoided compiling a separate validation graph.
A [dedicated validation kernel](../track_1_short/perf/kernels/eval_ce.py) combines the
adjusted logits with the count tables, applies the canonical mask and normalizes over
all 50,304 padded columns.

The pilot was fast but missed the target. Across **six fresh launches** on seeds
401–406, the median timer fell to 0.575 s and time through validation fell to 0.9856 s.
Only **2/6** passed. Mean loss was **2.92323** and the worst was 2.92636.

We replayed the same six seeds in a screening process and varied the length. The
66-step row below is a separate measurement from the six launches above.

| Pilot architecture | ≤ 2.92 | Mean loss | Median timer | Through validation |
|---|---:|---:|---:|---:|
| 66 steps | 2/6 | 2.92351 | 0.5700 s | 0.9718 s |
| 68 steps | 5/6 | 2.91773 | 0.5765 s | 0.9773 s |
| 70 steps | 6/6 | 2.91322 | 0.6025 s | 1.0029 s |
| 72 steps | 6/6 | 2.90869 | 0.6050 s | 1.0060 s |

Seventy steps gave enough margin for this group. The next question was how much
computation each update needed.

## 3. Reduce the cost of each update

The search covered **6,038 scored trials across 1,370 configurations**. It varied
active blocks, batch size, attention windows, MLP width, sampled vocabulary, value
embeddings, retrieval, optimizer settings and the way the model used the counts.
Trials repeatedly scored the same validation split. We kept screening results
separate from fresh process timings.

| Component | 230-step baseline | Final 56-step recipe |
|---|---|---|
| Tokens per step across eight ranks | 131,072 | 98,304 |
| Total training tokens | 30,146,560 | 5,505,024 |
| Attention blocks | 7 | 4 |
| MLPs | 10 of width 1,024 | 4 of width 768 |
| Value embedding positions | 1, 2, 8, 10 | 8, 10 |
| Learned hashed n-gram table | Enabled | Disabled |
| Auxiliary suggestions / recent tokens | 128 / 64 | 96 / 32 |

Skipping a layer still left optimizer and transfer costs when its weights occupied a
slot. We packed only the active matrices. The final [transformer](../track_1_short/model/gpt.py)
runs attention and MLPs at positions 0, 3, 8 and 10. It retains all 11 residual positions
for skip connections and hint injection. The query/key, value/output and MLP banks
each contain eight matrices, which divide evenly among eight ranks.

We also raised the training weights on bigram and trigram scores to 0.7 and 0.5,
adjusted the relative learning rates of the attention and MLP matrices, lowered
ANVIL's starting momentum to 0.58 and let the learning rate decay to 80% of its
initial value. With the compact model and these settings, six compiled screening runs
at **68 steps** averaged **2.91499**, with a 0.519 s median timer and 0.8582 s
through validation. At 64 steps the mean was still 2.92149.

## 4. Improve initialization and vote scoring

The new [embedding initializer](../track_1_short/perf/kernels/infgram_prior.py) pools
token associations in both directions. A token's followers contribute their incoming
representations, and its predecessors contribute their outgoing ones. We blended the
raw projection with a whitened power iteration to keep a few common directions from
dominating the vectors. A 60-step trial group with this approach averaged 2.91323
over four seeds, with a 0.4635 s median timer. The fixed counts are reusable.
The projection depends on the seed's random weights and runs on the training clock.

Secondary votes can repeat evidence already supplied by the primary lookup. We fit
candidate adjustments on 262,144 examples from FineWeb training shards 3, 8, 13 and 19,
using up to 128 sampled alternatives per example. The
[final adjustment](../track_1_short/perf/kernels/infgram_bias.py) uses match length,
agreement with the primary votes and concentration of secondary votes. The benchmark
still normalizes the final scores over the full vocabulary.

We also shortened Adam's averaging windows by squaring the decay factors, with a separate
four-step cycle for value embeddings. Auxiliary prediction weights start at 0.35 and
0.175. The following comparisons used the same six screening seeds (401–406).

| Late screening variant | Steps | Mean loss | Worst loss | Median timer |
|---|---:|---:|---:|---:|
| Simpler vote adjustment | 56 | 2.91468 | 2.91710 | 0.4520 s |
| More detailed vote adjustment | 56 | 2.91330 | 2.91603 | 0.4440 s |
| Detailed adjustment and selected auxiliary weights | 54 | 2.91724 | 2.91834 | 0.4345 s |
| Detailed adjustment and selected auxiliary weights | 56 | 2.91176 | 2.91322 | 0.4475 s |

Adding two steps cost 13 ms on the median timer and lowered mean loss by about 0.0055.
We chose 56 steps for fresh launches. The first six, on seeds 501–506 with 12 lookup
workers per rank, all passed. Mean loss was **2.91147**, the median timer was **0.566 s**
and the median time through validation was **0.9076 s**.

## 5. Overlap retrieval with training and shorten validation

At 56 steps, validation needs nearly twice as many lookups as training. We queued all
five validation batches alongside training and changed how the existing
[worker pool](../track_1_short/infgram_pool.h) shares the work. Half the workers per
rank can serve validation while training work is waiting. All can help once it drains.

- **CPU search** retains all 20 primary votes. The auxiliary scan reads groups of
  eight nearby suffixes to share cache lines, with limits of 128 for training and 160
  for validation. A prefix of at most two tokens or a unanimous match of at least
  eight tokens caps the scan at 64. The [GPU counter](../track_1_short/perf/kernels/infgram_votes.py)
  merges the extra votes on the upload stream.
- **Worker count** fell from 24 per rank in the 230-step recipe to 10 for packed
  links. On this 128-thread host, 10 workers beat 12 in 13 of 16 paired trials with
  a median saving of 31.5 ms. Direct lookup uses 16 workers per rank.
- **Final scoring** uses a compact tokenizer mask and FP8 logits to reduce memory
  traffic. The validation kernel reads each logit once and normalizes in FP32.
  Across six compiled launches the median time **after** the training timer stopped
  fell from 3.529 s to **0.338 s**. That comparison includes changes to the model,
  scoring kernels and how validation is compiled.

We used the same fused Adam update for sharded weights in both execution modes. A
larger optimizer graph had replay and shutdown failures, so we left it out. A diagnostic
that swapped native libraries also failed at shutdown. We repeated the worker-count
test with one fixed library.

We moved weight initialization onto the GPU for faster resets between seeds. In two
instrumented jobs, constructing the next model took 1,021–1,053 ms across four CPU
resets and 6.0–7.0 ms across six GPU resets. These intervals cover model construction
alone. CPU and GPU initialization use different random streams, so matching seeds
across versions can give different starting weights.

We confirmed the final settings on
[seeds 601–606](TRACK2_BEST_RECIPE.md#six-independent-launches-per-mode).
Compiled mode averaged **2.913973** with a one-sided 99% upper
bound of **2.917958** and **p = 0.001901**. Eager mode averaged **2.913104** with
a bound of **2.915066** and **p = 0.0000381**. Each mode passed 6/6 in separate launches.

## 6. Reduce the wait from launch to result

Once training and validation together took less than a second, setup dominated the
time a user waited. The original 670.40 GiB suffix index stayed in host RAM. We
changed the work required to use it.

1. The [link builder](../track_1_short/infgram_links.py) distributes construction across
   eight GPUs, packs inverse positions into three bytes each and shares a prefix
   directory across ranks. A reusable cache for this index consists of 32 files totaling
   612.28 GiB, including 31.41 GiB of priors. On reuse, the ranks copy slices of the
   priors to the GPUs and exchange them over NVLink.
2. Eager capture skips Inductor compilation and still replays CUDA graphs. With warm
   caches, it reduced median launch time through validation from **78.25 to 37.06 s**
   relative to the compiled 56-step run. Its median training timer increased from
   0.5180 to 0.5695 s. A warm cache saves table construction. Every fresh launch still
   maps the tables, initializes the runtime and warms up the model.
3. Direct lookup avoids building packed links. It searches the suffix array with a
   3.06 GiB shared directory and computes the priors during setup. In two separate
   seed-42 trials with empty compiler caches,
   [precompiling the C wrapper headers](../track_1_short/perf/precompile_triton.py)
   reduced launch time to the result from 109.77 to **82.99 s**. Each variant ran once.

We added a [seed list](TRACK2_BEST_RECIPE.md#several-seeds-in-one-launch) to amortize setup.
The following jobs each ran seeds 601–606 with fresh parameters and optimizer state
per seed. The two cold jobs used separate empty compiler directories and precompiled
headers. Every seed in all four jobs passed.

| Six seeds in one job | First loss | Sixth loss | Exit | Mean loss |
|---|---:|---:|---:|---:|
| Cold, eager, direct lookup | 83.73 s | 110.99 s | 119.24 s | 2.912747 |
| Cold, eager, build links | 147.94 s | 152.30 s | 163.75 s | 2.913176 |
| Warm, compiled, reuse links | 79.64 s | 84.08 s | 97.44 s | 2.913027 |
| Warm, eager, reuse links | 36.30 s | 40.91 s | 52.35 s | 2.912767 |

From cold, direct lookup reached the sixth result **41.315 s sooner** than building
links. With packed links already available, a single eager launch cut total time
through exit from 286.00 s across six fresh launches to 52.35 s. The corresponding
compiled totals were 541.69 s and 97.44 s.

## Why 56 steps

We tested seven lengths on seeds 701–732. Each length got a new compiled launch and
one warmup for the 32 seeds. We ran 58, 52, 56, 60 and 54 steps first, then checked
53 and 55. The upper bound is the one-sided 99% limit on the mean loss for that row.

| Total steps | ≤ 2.92 | Mean loss | Worst loss | Upper bound | Median timer |
|---:|---:|---:|---:|---:|---:|
| 52 | 14/32 | 2.920267 | 2.923605 | 2.921095 | 0.5000 s |
| 53 | 25/32 | 2.918364 | 2.922891 | 2.919246 | 0.4820 s |
| 54 | 31/32 | 2.917472 | 2.921985 | 2.918192 | 0.5090 s |
| 55 | 30/32 | 2.915744 | 2.926029 | 2.916973 | 0.5320 s |
| **56** | **32/32** | **2.912202** | **2.917317** | **2.913031** | **0.5315 s** |
| 58 | 27/32 | 2.912767 | 2.929206 | 2.915493 | 0.5375 s |
| 60 | 32/32 | 2.904314 | 2.908899 | 2.905307 | 0.5400 s |

**53 steps** gave the lowest median timer among schedules passing the mean-loss test.
We checked it again with two new sets of seeds.

- Eight fresh launches on seeds 801–808 passed 6/8 individually. Mean loss was
  2.918665, the upper bound was 2.920019 and **p = 0.01062**, just above 0.01.
  The median timer of 0.5325 s also lost the apparent advantage.
- One launch for seeds 901–932 reproduced the lower timer of 0.4830 s. The mean
  of 2.918542 passed the test (p = 0.0000949), though 6 of 32 seeds missed 2.92.

We kept **56 steps** as the shortest tested schedule that passed every seed in the
original comparison. **60 steps** improved the paired mean loss by 0.00789
(99% confidence interval 0.00718–0.00859). Its median timer was 8.5 ms higher in
that sweep. Use the [60-step override](TRACK2_BEST_RECIPE.md#lower-loss-at-60-steps)
when loss margin matters more than a small difference in time.

## Repeatability

Timing varied across cache builds. When we repeated the six compiled launches on
seeds 601–606 after rebuilding the cache, the median timer fell from 0.5235 to
**0.4495 s**. Median time through validation fell from 0.8618 to **0.7879 s**.
All six repeats passed, with mean loss 2.914821 and p = 0.00499. The executable
code was unchanged. All six repeats used a warm cache, while the
first group included one cold launch. Its five warm launches had a 0.5180 s median timer.

To check the effect of host memory placement, we compared four cache builds on the same
host with two NUMA nodes. Each row used seeds 701–732 with a shared warmup and the
same compiled 56-step command. The first cache was released before we sampled page
placement. The page percentages are estimates from samples of the 32 cache files.

| Cache build | Link pages on NUMA node 0 | ≤ 2.92 | Mean loss | Median timer | Through validation |
|---|---:|---:|---:|---:|---:|
| Original | Unknown | 32/32 | 2.912202 | 0.5315 s | 0.8707 s |
| Rebuilt | 27.0% | 32/32 | 2.912308 | 0.4365 s | 0.7763 s |
| Interleaved across sockets | 50.0% | 32/32 | 2.912155 | 0.4565 s | 0.7954 s |
| Default policy again | 49.4% | 32/32 | 2.912131 | 0.4680 s | 0.8070 s |

Interleaving took 109.38 s to build the links, versus 68.29 s for the next default
build. Its training time fell between the two recent default builds. We kept the
default memory policy. With one launch per build, the cause of the timing variation
remains uncertain. The four rows reuse the same 32 seeds.

## What the index overlap means

The audit divided the validation inputs into disjoint 64-token spans and excluded spans
containing a document boundary. The index contained **148,816 of 148,860** remaining
spans, including 23,743 with multiple occurrences. Method 5 applies the same exclusion
rule during training and validation. After exclusion, 1,516,738 of the 10,485,760
validation positions still had a match of at least 64 tokens. Discounting a count by
one in the aggregate tables cannot exclude a specific document.

With the recipe fixed, we trained on the same prefix using seed 601 and eager capture.
Four extra runs each scored 10,485,760 targets from a different FineWeb training shard
outside the training prefix and the shards used to fit the vote adjustment. The overlap
percentages below count input spans present before applying the retrieval exclusion.

| Scoring slice | Spans checked | Found in index | Found at least twice | Loss |
|---|---:|---:|---:|---:|
| Standard validation | 148,860 | 99.970% | 15.950% | 2.9135418 |
| Training shard 10 | 148,581 | 99.974% | 14.461% | 3.0060279 |
| Training shard 12 | 148,948 | 99.948% | 13.759% | 3.0015595 |
| Training shard 14 | 148,409 | 99.967% | 12.633% | 3.0641711 |
| Training shard 17 | 149,094 | 99.941% | 14.271% | 2.9378216 |

The four extra slices averaged **3.00240**. All four exceeded 2.92 despite similar
overall coverage. They also overlap the index and serve only as a sensitivity check.
The repeated use of the benchmark split during selection adds a second limitation.
A held-out test would require excluding the scoring documents from the index and
all derived tables before fitting or choosing the recipe.

## Verification and evidence

The optimized and reference loaders agreed on input IDs, target IDs and attention
boundaries for the entire 56-step run and all five validation batches. Direct suffix
search, packed links, the compressed inverse and GPU vote counting agreed on
**2,494,562,304 output fields**. The checks also covered repeated inputs and whether a
later token could affect an earlier lookup. All 503 prior checksums matched across
builds. The GPU copies matched the shared tables on all eight devices.

The suite, including [Track 2 tests](../tests/test_track2.py), passed all 71 tests in
both compiled and eager configurations. The default and `hints100b` configurations
each passed 68 tests with three skips.

The session archive `Track-2-optimized-evidence.zip` contains the following evidence.
The large index and runtime caches are external to the archive.

| Question | Files inside the archive |
|---|---|
| Which experiments led to the recipe? | `baseline/runs.csv`, `pilot66/runs.csv`, `screening/README.txt`, `screening/trials.csv`, `screening/settings.json`, `reference56/runs.csv` |
| Which runs support the timing claims? | `runs.csv`, `series.csv`, `cold.csv`, `console/` and `logs/` |
| How did step count and cache placement affect the results? | `sweep.csv`, `fast.csv`, `repeat.csv` and `checks/cleaned/` |
| How can I check the results? | `diagnostics/`, `checks/`, `repro/`, `README.txt` and `SHA256SUMS` |

For the commands, resource budget and exact schedule, see the
[Track 2 recipe](TRACK2_BEST_RECIPE.md#run-the-recipe).
