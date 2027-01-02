# How the Track L2p50 recipe evolved

*January 2, 2027 · eight H100 80 GB GPUs · FineWeb 100B GPT-2 index*

We set a new local target of **2.50 nats per token** on the same 10,485,760
validation targets as [Track 2](TRACK2_BEST_RECIPE.md). With 4.895 seconds to train,
an extended Track 2 run reached 2.71072. The
[selected recipe](L2P50_BEST_RECIPE.md) had a **median training time of
4.8495 seconds**. All six seeds passed, with **mean loss 2.49226**.

Saving continuations from *earlier* lookups helped us cut the schedule
from 482 to 286 steps. A phrase could stop matching, pick up again several
words later and still tell us something about the next token.
[The blog post](L2P50_BLOG.md) follows one example through the scorer.

## Four versions we measured

Each row used one compiled launch. Each seed started again with fresh model
and optimizer state, ran its own retrieval and fit a new correction network.
The seeds in a row shared the same index, compiled kernels, captured graphs
and training data order. We used new seeds for each confirmation group.

| Recipe | Seeds | Transformer steps | Mean loss | Below 2.50 | Median training (s) | Median through validation (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `s1` | 610–612 | 528 | 2.49905 | 3/3 | 8.3470 | 10.10970 |
| `s2` | 620–625 | 482 | 2.49857 | 6/6 | 7.8905 | 10.62400 |
| `s3` | 631–636 | 286 | 2.49895 | 5/6 | 5.3740 | 9.63455 |
| **`s4`** | **641–646** | **236** | **2.49226** | **6/6** | **4.8495** | **9.44780** |

From `s2` to `s4`, the two recipes that passed on all six seeds, the number
of transformer steps fell **51%** and median training time fell **38.5%**.
Time through validation fell **11.1%**. The more expensive scorer accounts
for much of the difference. This comparison covers complete recipes. The
model inputs, retrieval, training stream and scoring code changed together.

### What the clocks measure

The [training clock](../train_gpt.py#L582-L686) starts after index preparation,
compilation and warmup. It covers the seed-specific embedding projection, data
loading, transformer updates, late weight averaging, fitting the correction
model and finishing validation retrieval. The ranks synchronize before the
clock stops. **Through validation** adds model scoring, including the GPU
comparisons of the retrieved passages, the frozen correction network and the
final loss reduction. Neither measure includes startup.

For seed 641 the two step-236 log lines show why the distinction matters.

```text
step:236/236 train_time:4380ms step_avg:18.56ms
step:236/236 val_loss:2.4910126 train_time:5055ms step_avg:21.42ms
```

We use **5,055 ms**, the value on the line with the loss. Across all six
seeds the gap between the last progress line and that line was 644–675 ms.
That interval also includes finalizing the transformer and waiting for
any remaining retrieval work.
The median extra time from stopping the training clock to reporting the
validation result rose from 2.73515 s in `s2` to 4.59850 s in `s4`.

### How to read the trial numbers

The tables below distinguish confirmation launches from **screening**.
A label such as `q32/3` means trial 3 of sweep `q32`. These trials reused
workers and reset model state between configurations. The first call to a
new kernel sometimes compiled it during a trial. We use those trials to
compare losses and use the compiled confirmation launches for headline times.

All losses in this history are final evaluations on the full split. Changing
the number of steps moves stage boundaries, decay and weight averaging.
A 236-step run doesn't tell us the loss at step 236 of a longer schedule.

## Extending Track 2

We kept the Track 2 architecture and its batch of 98,304 tokens.
The 56-step control on seed 601 reproduced the original target. The next
three runs changed only the scheduled length. All four include four final
full-vocabulary updates.

| Launch or trial | Steps | Validation loss | Training (s) |
| --- | ---: | ---: | ---: |
| `base56`, seed 601 | 56 | 2.9132452 | 0.486 |
| `std256` | 256 | 2.7837133 | 1.381 |
| `std1024` | 1,024 | 2.7107193 | 4.895 |
| `std4096` | 4,096 | 2.9603994 | 18.846 |
| `q1/10`, retuned | 4,096 | 2.5981123 | 18.805 |

The 4,096-step result got worse with the short-run settings. Retuning
learning rates, momentum, decay, auxiliary prediction weights and the
averaging window recovered 0.3623 nats at that length. Even then we were
almost a tenth of a nat above the target.

We doubled model width from 256 to 512, used eight attention layers and
eight MLPs of width 1,536, and kept the index priors and suggestion paths.
An eager run of this model reached 2.4815023 at 3,072 steps in 40.347 s
(`q2/4`). This established that we could reach the loss. We next looked for
ways to get more out of each update.

## Fitting a correction after training

The transformer and the index often favor the same token. A fixed sum of
their scores can count the same evidence twice. We froze the averaged
transformer, ran it on separate training examples, and fit a shared MLP
to predict a logit adjustment from the model scores and the retrieval
evidence. Fitting finishes before the timer stops.

| Trial | Seed | Steps | Loss | Training (s) | What we tried |
| --- | ---: | ---: | ---: | ---: | --- |
| `q6/26` | 601 | 1,664 | 2.4943447 | 16.208 | Compiled transformer and a correction fit on 262,144 examples |
| `q6/58` | 601 | 1,536 | 2.4990582 | 14.874 | Fused candidate features, graph replay and revised optimizer settings |
| `q10/22` | 601 | 656 | 2.4993031 | 10.589 | 196,608 tokens per step and 1,048,576 correction examples |
| `q16/17` | 604 | 576 | 2.4997346 | 9.461 | Counts at multiple suffix lengths and context overlap |
| `q20/21` | 601 | 520 | 2.4987254 | 8.232 | Smaller lookup budgets and earlier scheduling of correction data |

These runs changed several settings at once. In particular, increasing
batch size can save updates without saving as many training tokens.
By `s1`, all eight ranks together processed 196,608 transformer positions
per step. We kept that batch size through `s4`.

### From 528 to 482 steps

**`s1`** used 128 features and two hidden layers of width 64. We counted
followers at up to four suffix lengths and compared the words preceding
individual matches with the recent input. We fit on 128 candidates per
position for seven epochs. Three new seeds passed at 528 steps.

**`s2`** reached farther back in the text preceding each match, from 64 to
96 tokens. It also widened the correction MLP to 192 units per hidden
layer. To limit fit time we grouped a 256-candidate shortlist into 16
groups, chose a representative from each and retained each group's entire
base probability mass in the loss. We could now run ten epochs on 16
feature vectors per position. At validation both versions corrected
1,024 candidates.

The changes cut the median training timer by 456.5 ms, but took an extra
514.3 ms through validation. The larger MLP still had to run on all
shortlisted candidates during evaluation.

## Reducing the transformer cost

Three more changes made it into `s3` and stayed in `s4`.

- **Split the sampled softmax.** During early updates each GPU splits
  24,576 positions into three groups of 8,192. Each group includes all its
  target classes and fills the remaining slots with negatives up to 4,096
  classes. The [backward pass](../track_1_short/l2p50/segmented.py)
  sums the contributions of repeated classes in FP32. At 468 steps, seeds 601–603
  averaged 2.49983 with three groups (`q26/37–39`). Four groups of
  6,144 positions with 3,072 classes each gave 2.50087 on the same
  seeds (`q30/1–3`). We kept three.
- **Project a vector for common token pairs.** The
  [trigram table](../track_1_short/perf/kernels/infgram_prior.py#L483-L496)
  describes the continuations of a pair. Projecting it into the residual
  stream gave 2.4977992 at 448 steps (`q27/27`). Setting the projection
  scale to zero gave 2.5005684 with the same seed (`q27/29`).
- **Change the training prefix.** We rotated the training shard list by
  three so the timed run starts on shard 4. Shards 20, 22, 24 and 26
  supply separate examples for the correction. This change matters when
  comparing to the earlier runs, which started on shard 1.

The final [schedule](../track_1_short/sampled_softmax.py#L54-L77) uses
three candidate sets for updates 1–180, one 8,192-class set for updates
181–232 and full softmax for updates 233–236. The [optimizer](../track_1_short/training.py#L126-L141)
keeps separate learning-rate multipliers for the head, suggestion biases,
other suggestion parameters, ANVIL matrices and remaining parameters.

## Learning from earlier positions

The original lookup kept just the first token of each retrieved
continuation. We started keeping the next eight tokens too. Suppose we
looked up `ordered a` and saw `cup of coffee`. If the
input then says `large cup of`, we can align `cup of` and use the indexed
`coffee` as a suggestion. The [worked example](L2P50_BLOG.md#one-adjective-changes-all-20-votes)
shows the actual index rows and the checks against a shifted self-match.

We first added features for short edits and skips. Then we let the
input and the reference advance by different distances before testing
whether they agreed again. The second feature family can find evidence
after a much larger gap. In the following comparisons we switched one
family off and on while keeping the rest of that trial's settings fixed.

| Input to the correction network | Steps | Disabled | Enabled | Loss reduction | Trials, off / on |
| --- | ---: | ---: | ---: | ---: | --- |
| Short edits and skips | 428 | 2.5038183 | 2.4888320 | 0.0149863 | `q32/2` and `q32/3` |
| Flexible gaps, with short edits already present | 362 | 2.5062215 | 2.4882841 | 0.0179374 | `q34/2` and `q34/1` |

Both comparisons use seed 601. The two rows use different models and
schedules, so the reductions don't add. The first flexible-gap trial spent
3.30 s in the fitting stage, including compilation. We repeated the
enabled configuration on seeds 602 and 603. They reached
2.4899445 and 2.4894679 in 6.365 and 6.400 s (`q34/3–4`).

We changed how we moved between suffix lengths, too. Dropping one token
can leave exactly the same set of matches. The new reader steps straight
to the longest shorter suffix that admits another occurrence. It keeps
the same excluded position outside every interval. This puts a fixed
budget of four histograms to better use.

### The 286-step miss

**`s3`** saved up to 128 references per anchor, eight extra tokens per
reference, and examined the previous 36 positions. The correction MLP
now read 192 features through two hidden layers of width 128. We formed
a shortlist of 2,048 candidates during fitting, summarized it before
sampling and built the expensive features for just 16 representatives.
The [optimizer](../track_1_short/l2p50/fit.py) packs gradients together
for a single all-reduce per minibatch.

Five of six seeds passed. **Seed 635 reached 2.5007701**. The other
five ranged from 2.4973381 to 2.4995575. We kept the new features and
looked for more margin before settling on a schedule.

## Spending the retrieval budget

Doubling the continuation length from eight extra tokens to sixteen
would have taken the original layout from 1,772 to **2,284 32-bit
fields per position**. The first attempt put enough pressure on host
memory that part of the index fell out of RAM. We stopped that trial
and cut the size of the buffers.

The [reader](../track_1_short/l2p50/contexts.h) now packs the three
sets of preceding-context comparisons into 128, 88 and 48 slots. Each
uses two fields. That saves 240 fields per position and brings the total
to **2,044**. With 262,144 validation positions per rank per batch,
one buffer fits just under 2 GiB.

| Fields in a validation row | Count |
| --- | ---: |
| Standard hint IDs, metadata and local information | 156 |
| Four continuation histograms, 52 fields each | 208 |
| Packed context comparisons | 528 |
| 128 references, each with a header and eight pairs of token IDs | 1,152 |
| **Total** | **2,044** |

We also changed the work done on each side of the transfer.

- **CPU.** Plan reads for all suffix lengths first, prefetch offsets and
  then fetch token spans. For histograms we read up to 96 continuations
  at the longest order and 48 at each shorter order. The more expensive
  comparisons use at most 128, 56 and 32 examples, capped at five if
  the interval has more than 704 eligible occurrences. We compare up to
  64 preceding tokens. Transformer training needs just the 156 hint
  fields and scans up to 16 extra neighbors.
- **Transfers.** The [uploader](../track_1_short/perf/infgram_prefetch.py)
  splits large copies into 2,048-row chunks. Small training batches can
  get ahead of them on a high-priority stream. Calibration examples enter
  the queue before validation so the fit can start as soon as the averaged
  model is ready.
- **GPU.** For each earlier anchor we record which tokens appear at which
  offsets in the indexed continuations. A [bitset filter](../track_1_short/l2p50/alignment.py#L185-L240)
  builds a compact list of comparisons. Hash collisions can schedule
  extra work. The scoring kernel checks the actual token IDs.

### How far back to look

We varied the maximum distance to an earlier anchor and widened the
allowed difference in gap lengths with it. These were 243-step screening
runs on seed 601, with 16 extra tokens per reference. The trials were
`q37/51` and `q37/55–60`.

![At a lookback of 48 the loss is 2.50238. At 192 it falls to 2.49666 and elapsed time through validation is 9.2635 seconds. At 768 the loss is 2.49488 and elapsed time rises to 10.5394 seconds.](figures/l2p50-lookback.svg)

*Figure 1. Lookback is measured in input tokens. Lower is better on both
axes. The shaded row marks the setting we kept. The right panel includes
validation so the cost of the additional comparisons is visible.*

Going from 48 to 192 lowered loss by 0.00573 for an extra 0.3322 s
through validation. Going from 192 to 768 gained another 0.00177 and
cost 1.2759 s more. We chose **192**. The training timers for these three
runs were 4.721, 4.683 and 4.916 s.

### Which tokens deserve a correction?

The base distribution covers the full vocabulary. Only a subset gets
the MLP adjustment. We tried spending more compute on this subset.
With the same 448-step pilot and seed, changing the shortlist from
2,048 to 4,096 barely moved the training timer.

| Trial | Candidates at validation | Loss | Training (s) | Through validation (s) |
| --- | ---: | ---: | ---: | ---: |
| `q27/39` | 2,048 | 2.4957085 | 7.439 | 12.4787 |
| `q27/43` | 4,096 | 2.4949548 | 7.460 | 17.0888 |

That was a 4.6101 s increase through validation for 0.00075 nats.
We instead kept 1,024 candidates in the final recipe and improved which
ones made the cut. In a 268-step pilot, recently seen tokens already
had priority within each bucket. Giving them the same three-point bonus
in the second selection round lowered loss from 2.4930379 to 2.4902620
(`q37/34` and `q37/20`). The bonus changes selection only.

The MLP's maximum allowed positive adjustment also mattered. We varied
the upper limit during fitting and evaluation. These 243-step trials
used seed 601, the 192-token lookback and the same lower limit of −5.

| Maximum logit adjustment | Loss | Trial |
| ---: | ---: | --- |
| +5 | 2.4935675 | `q37/68` |
| +6 | 2.4909868 | `q37/82` |
| +7 | 2.4897206 | `q37/83` |
| +8 | 2.4891853 | `q37/84` |
| **+10** | **2.4886932** | `q37/85` |
| +12 | 2.4885457 | `q37/86` |

Raising the limit from 5 to 10 gained 0.00487 nats. Another two points
gained 0.00015 in this trial. We chose +10 and shortened the schedule
to 236 steps for confirmation.

## Why we kept 236 steps

**`s4`** passed on seeds 641–646. Loss ranged from **2.4910126 to
2.4930377**, and the training timer from **4.711 to 5.055 s**.
The [per-seed results and command](L2P50_BEST_RECIPE.md) describe this
version. It uses 46,399,488 transformer training positions plus 1,048,576
positions for the correction fit. Ten passes over the cached correction
features reuse those same examples.

We also screened a different layout with 64 references and 32 extra
tokens per reference, and gave suggestions from aligned passages
priority during shortlisting. These trials are useful context for the
faster times in the sweep.

| Trial | Seed | Steps | Loss | Training (s) | Through validation (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `q38/51` | 601 | 197 | 2.4983885 | 3.942 | 9.0444 |
| `q38/52` | 602 | 197 | 2.5014293 | 4.136 | 9.2397 |
| `q38/53` | 603 | 197 | 2.5005922 | 4.078 | 9.1719 |

Only the 3.942 s run passed. The mean was 2.50014.
A longer search at 197 steps reached 2.4966450 on seed 601 in 4.194 s
(`q38/59`). That setting had no multi-seed confirmation. We kept the 236-step
recipe when we stopped the search.

## Limits and verification

The [earlier index audit](TRACK2_EVOLUTION_HISTORY.md#what-the-index-overlap-means)
found that the 100B index overlaps the validation text extensively. We
exclude the unique longer occurrence where the prefix identifies it.
The alignment checks reject a reference when its proposed token could
be the very occurrence being scored. Other copies may still contribute. The
aggregate tables include the overlapping corpus, and we selected settings
using this validation split. The six confirmation seeds measure variation
across initializations on that split.

All **81 tests passed** with the final preset. The
[L2p50 tests](../tests/test_l2p50.py) compare native retrieval with a
scalar implementation, perturb later inputs, check shifted self-matches,
compare segmented gradients and check the sparse correction against a
full-vocabulary calculation. The recorded launch preceded a small guard
for one-dimensional mock transfers. The real transfer buffers are
two-dimensional. We reran the suite after adding the guard.

### Finding a measurement

The session archive `Track-L2p50-evidence.zip` contains 26 trainer results
and 1,052 screening results. The index and runtime caches are external.

| Evidence | Archive files |
| --- | --- |
| Track 2 controls and the four confirmation groups | `runs.csv`, `console/` |
| Screening settings and outcomes | `sweep.csv`, `tuning/q*.log` |
| Exact trainer sources embedded in rank-zero logs | `s1/logs/` through `s4/logs/` |
| Final test output and file checksums | `tests/s4gpu2.log`, `SHA256SUMS` |

To find `q32/3`, filter `sweep.csv` to `launch=q32` and `run=3`.
The `options` column records the experimental settings. The sweeps also
contain diagnostic runs and rejected configurations. The table at the
top of this page uses only `runs.csv`.
