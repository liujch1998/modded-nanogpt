# How the Track L2p20 recipe evolved

*January 2, 2027 · eight H100 80 GB GPUs · FineWeb 100B GPT-2 index*

We set a local target of **2.20 nats per token** on the same 10,485,760
FineWeb validation targets as [Track L2p50](L2P50_BEST_RECIPE.md).
Extending that recipe to 4,096 steps took 58.965 seconds of training and
gave us **2.3051882**. The [recipe we kept](L2P20_BEST_RECIPE.md) took
**48.951 seconds** at the median. All three seeds were below 2.20 in
under 50 seconds, with a mean loss of **2.1981893**.

We got the first repeatable pass with a wider transformer. To bring the
time down, we spent more work on each prediction after training. We read
farther into retrieved passages and learned to compare the support for
competing next tokens. The [blog post](L2P20_BLOG.md) follows one of
those predictions from a CPU lookup to the full-vocabulary loss.

## Five versions we measured

Each row is one compiled launch. Within a row we varied the initialization
and kept the training stream fixed. Every seed started with fresh model
and optimizer state, performed its own retrieval and fit its own correction.
The index, tables, compiled kernels and captured CUDA graphs were shared.

| Recipe | Seeds | GPT steps | Mean loss | Below 2.20 | Median training (s) | Median through validation (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ref1` | 701, 715 | 2,584 | 2.1986138 | 2/2 | 83.6925 | 120.22925 |
| `ref2` | 731, 732 | 2,312 | 2.1986329 | 2/2 | 76.6435 | 139.83205 |
| `ref3b` | 736, 737 | 1,952 | 2.1992068 | 2/2 | 65.9675 | 132.22200 |
| `ref4` | 740, 741 | 1,728 | 2.2024882 | 0/2 | 53.3785 | 131.03010 |
| **`ref5`** | **742–744** | **1,584** | **2.1981893** | **3/3** | **48.9510** | **133.15690** |

From `ref1` to `ref5` we saved **34.742 seconds of training (41.5%)**.
The median time through validation **increased by 12.928 seconds (10.8%)**.
Of the five recipes, `ref1` returned a passing validation result soonest.
We selected `ref5` for its training time.

![The five recipes reduce the median training timer from 83.693 to 48.951 seconds. The median time to the printed loss rises from 120.229 to 133.157 seconds. Both ref4 seeds missed.](figures/l2p20-timers.svg)

*Figure 1. Both markers measure elapsed time from the same start. The
fraction beside each recipe counts the seeds that finished below 2.20.
We measured the final loss once per run. These data cannot tell us when
a particular run first crossed the target.*

### What the clocks measure

The [timer starts](../train_gpt.py#L619-L659) after index preparation,
compilation and warmup. It includes the seed-specific projections, data
loading, GPT updates, late weight averaging, fitting the correction on
training data, and completing the validation lookups and transfers.
We [wait for every rank](../train_gpt.py#L689-L725) before stopping it.

**Through validation** adds [scoring the prepared batches](../train_gpt.py#L726-L755)
and reducing the loss. This includes reading indexed passages on the GPUs,
comparing them with the prefix and applying the frozen correction.
Neither duration includes launching the job.

| Seed 743 | Elapsed (s) | What finished |
| --- | ---: | --- |
| Last progress line | 44.481 | GPT update 1,584 |
| `train_time` on the `val_loss` line | 48.951 | Averaging, correction fit and validation preparation |
| Elapsed time through loss | 133.1569 | Full validation and reduction |

The last progress line is an estimate printed before the final
synchronization. Its gap of about 4.47 s to the training timer covers
several operations, some of which overlap. The next 84.206 s are the
additional wait for the loss on this seed.

## How to read the experiments

We used three kinds of measurements during the search.

- **Full runs** score all 10,485,760 validation positions. A name such
  as `q12/2` means the second trial in exploratory launch `q12`. The
  table above uses separate trainer launches for confirmation. Seed
  701 also appeared in the search.
- **Training-shard screens** compare settings on 1,048,576 positions
  from training shard 18. The data and scoring path differ from those
  in full validation. We used these results to choose what to try next.
- **Scorer comparisons** keep one trained transformer fixed, refit the
  correction on training data and rescore a small part of validation.
  We report differences within the same comparison. The absolute loss
  on that part can be far from the full-split loss.

We tried multiple settings on the same validation split. The confirmation
runs tell us about variation across initializations on this split. The
smallest margins below 2.20 warrant reporting individual seeds.

## How much could a larger transformer buy?

We began with two separate extensions of the
[236-step L2p50 recipe](L2P50_EVOLUTION_HISTORY.md). Both used seed 701.
We then tried larger models, first at the same 4,096-step budget.

| Run | Width | Attention layers | Steps | Validation loss | Training (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `b1024` | 512 | 8 | 1,024 | 2.3728702 | 17.431 |
| `b4096` | 512 | 8 | 4,096 | 2.3051882 | 58.965 |
| `q1/2` | 1,024 | 8 | 4,096 | 2.2177818 | 172.381 |
| `q2/2` | 1,024 | 16 | 4,096 | 2.1817541 | 213.151 |
| `q3b/2` | 1,280 | 24 | 4,096 | 2.1492991 | 428.130 |

The deeper models gave us room to cut steps. They were expensive enough
that we also wanted to try shallower ones again as the scorer improved.
These pilots changed the optimizer settings along with the model size.

| Run | Attention layers | Steps | Validation loss | Training (s) |
| --- | ---: | ---: | ---: | ---: |
| `q4/9` | 16 | 2,688 | 2.1935797 | 140.651 |
| `q5/5` | 16 | 2,304 | 2.1982455 | 123.385 |
| `q9b/2` | 12 | 2,000 | 2.1992390 | 91.669 |
| `q12/1` | 8 | 2,400 | 2.2046995 | 78.484 |
| `q12/2` | 8 | 2,584 | 2.1982470 | 84.482 |

All five used width 1,024. The eight-layer model in `q12/2` took 584
more steps than `q9b/2` and still finished 7.187 seconds sooner. At
2,584 steps the first two-seed version, `ref1`, reached **2.1984963**
and **2.1987312**. It had eight MLPs of width 4,096, and used 196,608
training positions per update.

The correction could now compare up to 96 words before a shared suffix
and keep detailed evidence for 64 candidate words. It also used
[longer-distance associations](../track_1_short/l2p20/associations.py)
between words and [earlier hidden states](../track_1_short/l2p20/history.py)
from the same document. We kept both kinds of evidence in later versions.

## Trading more scoring work for fewer updates

At each input position we keep a set of references to indexed passages.
An earlier position with useful references is an *anchor*. We can follow
a passage forward, skip a word or phrase, and see whether the two texts
agree again. The *horizon* below counts extra tokens available after the
passage's first suggestion. The *lookback* limits how far we return in
the input to find an anchor.

| Version | GPT width | Targets per step | Passages per anchor | Horizon | Lookback | Words scored by MLP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L2p50 | 512 | 196,608 | 128 | 16 | 192 | 1,024 |
| `ref1` | 1,024 | 196,608 | 64 | 64 | 704 | 4,096 |
| `ref2` | 1,024 | 196,608 | 64 | 96 | 768 | 8,192 |
| `ref3b` | 1,024 | 196,608 | 16 | 384 | 768 | 8,192 |
| `ref4` and `ref5` | 768 | 262,144 | 32 | 768 | 704 | 8,192 |

The last column counts individual logit corrections at validation.
All the other words retain their base logits in the full softmax.

### A larger shortlist moved one pilot across the line

We got a relatively clean comparison on seed 701. The two `v96` runs
used the same 2,312-step schedule and retrieval settings. The only
change to the main measurement in the recorded options was how many
words we scored during validation.

| Pilot | Shortlist | Full loss | Training (s) | Through validation (s) |
| --- | ---: | ---: | ---: | ---: |
| `v96/1` | 4,096 | 2.2001698 | 77.271 | 123.4347 |
| `v96/2` | 8,192 | 2.1989908 | 76.454 | 140.0972 |

Doubling the shortlist improved loss by **0.0011790**. The second run
took **16.6625 s longer** to return its loss. This change affects the
validation forward pass, so we wouldn't credit it for the small difference
in training time. We kept 8,192 words. The two `ref2` seeds finished
at 2.1986203 and 2.1986454.

### Follow fewer passages farther

The `ref2` layout had room for $64 \times 96 = 6{,}144$ extra tokens per
anchor. We could fit $32 \times 192$ or $16 \times 384$ in the same space.
With the latter layout, a passage can diverge for a sentence and still
provide evidence when the texts line up again.

| Pilot | Passages × horizon | Steps | Full loss | Training (s) |
| --- | ---: | ---: | ---: | ---: |
| `v96/2` | 64 × 96 | 2,312 | 2.1989908 | 76.454 |
| `v192/2` | 32 × 192 | 2,192 | 2.1986909 | 72.527 |
| `v384/1` | 16 × 384 | 2,024 | 2.2005527 | 70.582 |
| `v384/2` | 16 × 384 | 1,952 | 2.1990891 | 65.772 |

The last two rows illustrate why we tracked more than the step count.
We added a way to establish that the anchor is a different occurrence.
If the word just before the shared suffix differs, the passage can still
contribute when its first continuation token agrees with the input.
This let us keep some useful passages that the early filter threw away.

By `ref3b` we also [fit 27 coefficients](../track_1_short/l2p20/calibration.py)
to adjust the full vocabulary before choosing the shortlist. They use
the first 8,192 examples on each rank from the correction training set.
The gains across these versions include changes to the scorer, retrieval
and optimizer together.

We also had to fit the index tables in GPU memory. We split eight extra
evaluation tables across the GPUs and gather only the rows needed for
scoring. `ref3` got through one seed at 2.1988668 in 67.587 s,
then failed the CUDA graph address check on reset. We had swapped out the temporary
buffers without restoring their original addresses. We
[restore the original buffers](../track_1_short/l2p20/priors.py#L39-L56)
after use and [test the reset](../tests/test_l2p20.py#L16-L35).
Both seeds of `ref3b` completed. The first `ref3` result stays in the
exploratory log.

## Going back to width 768

A width-1,024 pilot with 32 passages and 512 extra tokens per passage
reached 2.1982765 in 62.180 seconds (`db32r/1`). A width-768 pilot at
the same passage dimensions reached 2.1971681 in 62.436 seconds
(`rich32b/1`). It took 2,376 steps instead of 1,824. We could now run
about 30% more updates in almost the same time.

We tried a larger batch again. The important comparison is how many
positions the transformer actually trained on.

| Recipe | Targets per update | Updates | Transformer training positions |
| --- | ---: | ---: | ---: |
| `ref1` | 196,608 | 2,584 | 508,035,072 |
| `ref3b` | 196,608 | 1,952 | 383,778,816 |
| `ref4` | 262,144 | 1,728 | 452,984,832 |
| `ref5` | 262,144 | 1,584 | 415,236,096 |

The final model trained on **8.2% more positions** than `ref3b`, even
though it ran 368 fewer steps. It used eight attention layers and eight
MLPs of width 3,072. Each of the eight GPUs got 32,768 positions per step.

### Tuning the training loss

One training-shard screen varied the cap applied to a logit $z$ inside
the transformer training loss. We held the rest of the recorded options
fixed for these three 1,832-step trials on seed 701.

| Screen | Training logit | Loss on training shard 18 |
| --- | --- | ---: |
| `cap/1` | $23\,\mathrm{sigmoid}((z+5)/7.5)$ | 2.3829291 |
| `cap/3` | $27\,\mathrm{sigmoid}((z+5)/8)$ | 2.3814464 |
| `cap/28` | $28\,\mathrm{sigmoid}((z+5)/8.5)$ | 2.3809140 |

We kept the [third setting](../track_1_short/perf/kernels/cross_entropy.py#L12-L33)
for transformer training. The difference of 0.0020151 between the first
and last rows is specific to this screen.

### Making room for 32 longer passages

At 32 passages of horizon 768, a fully expanded row would use 52,224 bytes.
We [split the read-only corpus](../track_1_short/l2p20/corpus.py) across
the eight GPUs and sent the addresses from the CPU. The whole row,
including prefix features, now takes 3,328 bytes in transit. We expand
blocks on the GPU and retain enough earlier rows for the 704-token
lookback. [The blog](L2P20_BLOG.md#send-the-address-then-read-the-text)
breaks down the byte counts.

We also raised the number of vocabulary buckets from 32,768 to 65,536.
There is room for every one of the 50,304 output classes to have its own
bucket before we prune the list. We keep eight candidates per group,
using the base score and priority for recent or retrieved words.

## The 1,728-step pilot didn’t repeat

The pilot `us16r/2` reached **2.1986985 in 55.410 s** on seed 701.
Both `ref4` runs missed the target by about 0.0025.

| Run | Seed | Steps | Validation loss | Training (s) |
| --- | ---: | ---: | ---: | ---: |
| `us16r/1` | 701 | 1,664 | 2.2008939 | 52.451 |
| `us16r/2` | 701 | 1,728 | 2.1986985 | 55.410 |
| `us16r/3` | 701 | 1,680 | 2.2001543 | 52.123 |
| `ref4/1` | 740 | 1,728 | 2.2025051 | 53.521 |
| `ref4/2` | 741 | 1,728 | 2.2024713 | 53.236 |

The pilot and the trainer used different implementations of the scorer.
Before blaming the seeds we compared the actual inputs to the two
correction networks on the same frozen transformer.

### Sixteen bad features

We inspected the first 512 fitting positions on rank zero. For each of
the 16 sampled words at each position we compared all 256 features in
blocks of 16. The probability masses and target indicators agreed. So
did 240 features. The entire discrepancy was in **columns 192 through
207**, which describe the model's scores for a candidate at earlier
positions. The maximum absolute difference was 18.09.

The fitting code stored 16 sampled words and 48 competitors in a single
row. It then took the first 16 IDs for the loss. Here's the difference
between the logical shape and the layout the kernel read.

```python
import torch

ids = torch.arange(2 * 64).reshape(2, 64)
sample = ids[:, :16]
print(sample.shape, sample.stride())   # torch.Size([2, 16]) (64, 1)
print(sample[1, 0].item())             # 64
print(ids.flatten()[16].item())        # 16
```

The kernel assumed that the next row began 16 IDs later. The slice
still had 64 IDs between rows. The kernel could therefore look up an
earlier score for an entirely different word. The
[fix](../track_1_short/l2p20/trajectory.py#L98-L107) makes the IDs
contiguous before passing them to the kernel. A
[regression test](../tests/test_l2p20.py#L494-L534) exercises a strided
view. In the final scorer we also compute these features for the
competitors before slicing off the training sample.

To measure the effect we used a **single frozen 1,632-step transformer**
from `st16/1` and refit the old scorer twice. In this comparison we
changed just the memory layout passed to that kernel.

| Diagnostic | Fitting IDs | Loss on first 524,288 validation positions |
| --- | --- | ---: |
| `st16 1.12` | Strided view | 2.0805161 |
| `st16 1.22` | Contiguous copy | 2.0772350 |

The fix recovered **0.0032811** on this sample. That was large enough to
matter for a target we missed by about 0.0025. The diagnostic used a
different transformer and a smaller slice of validation, so we can't
assign the entire `ref4` miss to this bug.

## What the competitors added

The earlier scorer computed summary statistics over 48 likely words.
We added a [learned summary](../track_1_short/l2p20/pooling.py) over
the strongest alternatives. A shared linear layer processes each word.
After SiLU we concatenate the maximum and mean over words, project the
result, and add it to the correction MLP's first hidden layer.

The next comparisons also used the first 524,288 validation positions.
Within each group we kept the transformer frozen and refit the scorer.
The default diagnostic shortlist was 2,048 words. Each change below is
relative to the first row of its own group.

| `st16/1` · 1,632 steps | Loss | Change |
| --- | ---: | ---: |
| `1.0` · 16 competitors, projection width 64 | 2.0784695 | — |
| `1.1` · Remove the learned summary, keep the fixed statistics | 2.0805666 | +0.0020971 |
| `1.7` · Score 8,192 words | 2.0746133 | −0.0038562 |
| `1.8` · Score 16,384 words | 2.0741601 | −0.0043094 |

Going from 8,192 to 16,384 saved another 0.0004532 here. We stayed at
8,192 for full evaluation. Doubling the shortlist in the earlier `v96` comparison had
already added nearly 17 seconds to the wait for a loss.

| `st16/2` · 1,584 steps | Loss | Change |
| --- | ---: | ---: |
| `2.0` · 16 competitors, projection width 64 | 2.0795174 | — |
| `2.2` · 8 competitors, width 64 | 2.0803533 | +0.0008359 |
| `2.3` · 16 competitors, width 96 | 2.0790040 | −0.0005134 |
| `2.4` · 32 competitors, width 64 | 2.0788131 | −0.0007043 |
| `2.5` · 32 competitors, width 96 | 2.0793571 | −0.0001603 |
| `2.23` · 10 epochs, learning rate 0.0038, average over 4 | 2.0789723 | −0.0005451 |

The 32-word, width-64 version had the lowest loss in this table.
Using 16 words at width 96 was within 0.0002 and let us store half as
many competitor vectors. We chose the latter. These small differences
guided the choice of a complete recipe. Adding them up would overstate
what we know about their combined effect.

### From the pilot to the final run

The two full pilots gave us **2.1983690 in 54.014 s** at 1,632 steps
and **2.1992815 in 50.982 s** at 1,584. The second pilot took a striking
**670.6315 s through validation**. The process reported 5,076 allocation
retries, and a later trial in that launch ran out of GPU memory.

For the final implementation we [reuse hidden activations](../track_1_short/l2p20/pooling.py#L62-L72)
during frozen inference, [select eight words per group](../track_1_short/l2p20/shortlist.py)
and bound the [scoring workspace](../track_1_short/l2p50/scorer.py#L231-L279)
to 256 positions per block. We gather the training rows for the extra
tables first, fit the correction while validation retrieval finishes,
and then gather the validation rows. The final launch reported 67,207
MiB peak allocated and 75,954 MiB reserved.

We also extended the [occurrence check](L2P20_BLOG.md#when-is-it-safe-to-follow-a-passage).
When the words before a shared phrase don't distinguish the two
occurrences, we can use a disagreement in the first 64 tokens after
the anchor. The disagreement has to precede both prediction positions.
A separate check handles the shift between the two passages.

The resulting `ref5` ran 1,570 scheduled transformer updates plus 14
extension updates. After averaging and freezing GPT, we fit the
correction network for 11 epochs on 1,048,576 positions from training
shards 20, 22, 24 and 26. The learning rate was 0.0038, dropping to
16% of that for the last epoch. We averaged weights every 64 updates
over the last six epochs.

| Seed | Validation loss | Training (s) | Through validation (s) |
| ---: | ---: | ---: | ---: |
| 742 | 2.1972911 | 49.438 | 133.6214 |
| 743 | 2.1989386 | 48.951 | 133.1569 |
| 744 | 2.1983383 | 48.950 | 133.1464 |

The slowest training run finished **0.562 s** under 50 seconds. The
highest loss was **0.0010614** under 2.20. See the
[reproduction instructions](L2P20_BEST_RECIPE.md#reproduce-the-measurement)
for the launch command, cache requirements and rank-zero log ID.

## Limits and verification

The [FineWeb overlap audit](TRACK2_EVOLUTION_HISTORY.md#what-the-index-overlap-means)
still applies. We exclude the unique longer occurrence where the prefix
identifies it and check passage alignments against the visible input.
Copies of a passage can still vote. The corpus tables also contain
overlapping text. Establishing generalization to unseen documents would
require separating them before building the index and tuning elsewhere.

The final suite discovered **102 tests** under each configuration. It
finished with 100 passed and 2 skipped for L2p20, 83 passed and 19
skipped for L2p50, and 76 passed and 26 skipped for Track 2.
The [L2p20 tests](../tests/test_l2p20.py) cover cross-GPU passage
boundaries, shifted self-matches, dependence on future tokens, strided
IDs, label-independent competitor selection and full-vocabulary scoring.

### Finding a measurement

The session archive `Track-L2p20-evidence.zip` contains the following
records. It omits the index, runtime caches and exploratory trainer.

| File in the archive | Contents |
| --- | --- |
| `runs.csv` | Two extended L2p50 controls and 11 runs from the five completed confirmation launches |
| `sweep.csv` | 69 full exploratory endpoints, including three non-finite `q14` losses |
| `screening.csv` | 130 measurements on the separate training-shard screen |
| `console/` and `ref5/logs/` | Trainer output and the source embedded in the final rank-zero log |
| `recipe.tgz`, `tests/`, `SHA256SUMS` | Selected source, test logs and checksums |

To find `v96/2`, look for `launch=v96` and `run=2` in `sweep.csv`.
The `options` column gives the search settings. `launch_state` refers to
the entire launch. A completed trial can appear in a launch that stopped
during a later trial. Some exploratory measurements included extra
compilation or profiling.

The separate session file `Track-L2p20-diagnostics.txt` preserves the
`PROXY` and `TWIN` lines used above. For example, `st16 1.12` means
comparison 12 after trial 1 in `st16`. These refits and any checkpoint
replays are excluded from the full-run counts.
