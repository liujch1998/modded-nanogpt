# NanoGPT Track 2 in just over half a second

**0.5235 seconds on the training timer.** That's the median of six separate
runs on eight H100s. In 56 updates, our model reached a mean FineWeb
validation loss of **2.91397**. All six runs finished below the
[NanoGPT Track 2 target](../README.md#speedrun-track-2-gpt-2-medium) of 2.92.

The transformer saw **5.5 million training tokens**. Before its first update,
it already had a useful clue about what follows `cup of`. In a separate
**100-billion-token index**, `coffee` is 700 times as likely after `cup of`
as it is after `of` alone.

We build the index and its count tables before the timer starts. We use both
during training and evaluation. The index overlaps the validation set, so
these results describe the model with access to that corpus. They don't
establish a held-out speedrun record.

In [Track 1](BLOG.md), we looked up phrases in the index and fed their
continuations to GPT. For Track 2 we gave the same corpus two more jobs.
It **adjusts the score of every candidate in the softmax**, even a token
the lookup missed, and **initializes the token embeddings**.

Let's follow `coffee` and `milk` through a single prediction.

## Twenty votes for coffee

```text
I sat at the counter and ordered a cup of | coffee
```

I ran the prefix to the left of the bar through our
[lookup](../track_1_short/infgram.cpp). The 100B index contains the whole
prefix exactly once. That occurrence continues with `coffee`. If we trained
on that example, retrieving it would give GPT its own label.

To exclude that occurrence, we look for the longest ending of the input
that occurs at least twice. We then discard any occurrence that matches
one more token to the left. At most one can do so, or we could have used
a longer ending.

We can find those occurrences quickly because the index stores the tokens
in reverse order. A shared ending becomes a shared beginning. We sort corpus
positions by the sequence of tokens starting at each position. In this
sorted list, called a *suffix array*, all the matches sit together.

![Three index entries end in “at the counter and ordered a cup of”. The entry preceded by “sat” is excluded. Both entries preceded by “down” continue with “coffee” and supply ten votes each.](figures/track2-votes.svg)

*Figure 1. These are actual matches in the reversed FineWeb 100B index,
shown in reading order. We hide the leading spaces on GPT-2 tokens.
The two rows that look identical here are separate positions in the index.*

The longest repeated ending is eight tokens long. Of the three occurrences,
only one also matches `sat`. The other two split the 20 available slots
evenly. **All 20 votes go to `coffee`, from just two observations.** We
give GPT both numbers so it can distinguish this case from 20 distinct
occurrences.

There is a limit to what the lookup can infer from the prefix. If the
visible input starts at `at the counter`, all three rows match everything
we can see. We have no document ID to break the tie. The source occurrence
can then vote too.

### How GPT reads the votes

The first path is an idea I called *early fusion* in
[my earlier post on pretraining data](https://liujch1998.github.io/2025/08/02/llm-data.html).
We average the current embeddings of the 20 suggested tokens. Here the
average is exactly the embedding of `coffee`. Learned gates inject that
vector into the residual stream at the input, partway through the network,
and before final normalization.

The second path uses the token ID directly. A learned bias raises or lowers
its logit once per distinct suggestion. We group the lookups into 200
confidence classes by match length, eligible occurrence count, and how
many votes went to the most popular token. Each class gets its own biases.

We kept [these two paths](../track_1_short/model/infgram_hints.py)
from Track 1. The three injection sites and confidence classes build on
[Herman Brunborg's experiments](https://github.com/KellerJordan/modded-nanogpt/pull/367).

What about alternatives? We also sample nearby entries in the suffix
array, including ones that match fewer tokens. We normally inspect up to
128 extra entries during training and 160 at validation. With a unanimous
eight-token match like this one, we cap both searches at 64.

I checked the wider search in both modes. It found `tea` in each case.
**Neither search returned `milk`.** How much probability should we leave
for it?

## Giving a score to a token with no votes

An *n-gram* is a sequence of $n$ consecutive tokens. A bigram model
counts pairs like `of milk`. A trigram model counts triples like
`cup of milk`. To estimate the probability of `milk` after `cup of`,
divide the count of `cup of milk` by the count of `cup of`.

In our index, `cup of` occurs **1,326,274** times. Of those occurrences,
**17,255** continue with `milk`. That's 1.30%. For `coffee`, the count is
294,507, or 22.21%.

![Raw token frequencies on a log scale. Coffee rises from 0.0317% after “of” to 22.21% after “cup of”. Milk rises from 0.0145% to 1.30%, while “the” falls from 22.49% to 4.34%.](figures/track2-context.svg)

*Figure 2. Each column uses a different denominator. From left to right we
count all 102,833,259,466 token positions, the 1,906,176,337 occurrences of
`of`, and the 1,326,274 occurrences of `cup of`. These are raw corpus
frequencies, before smoothing or any neural prediction.*

After `of`, `the` is about 709 times as common as `coffee`. Add one
token of context and the ordering flips. After `cup of`, `coffee` is about
five times as common as `the`.

We want each bit of context to tell us **how much the estimate changed**.
If we add the full log probabilities for all three columns, we count the
overall popularity of the word three times. Instead, we start from its
frequency and add two log ratios.

For candidate $v$, let $p_0$ be its overall frequency, $p_1$ its estimate
after `of`, and $p_2$ its estimate after `cup of`. With natural logs,

$$
\log p_0 + \log(p_1/p_0) + \log(p_2/p_1) = \log p_2.
$$

With unit weights the intermediate estimates cancel out. In the
[training loss](../track_1_short/perf/kernels/cross_entropy.py) we give
the two log ratios smaller weights because GPT and the retrieved votes
already use some of the same evidence. For each candidate, the calculation
before the softcap looks like this.

```python
score = gpt_logit + retrieval_bias
score += unigram_bias + 0.7 * bigram_log_ratio + 0.5 * trigram_log_ratio
```

We apply the softcap and softmax after these additions. The unigram bias
starts from a clipped log frequency. When we train on a sampled vocabulary,
we also correct for how likely each candidate was to be included.

For `milk`, the two stored log ratios decode to **1.375** and **4.5**.
Together they add $0.7 \times 1.375 + 0.5 \times 4.5 = 3.2125$ to the raw
score. The corresponding change for `coffee` is **4.50625**. These are
just the two context terms. The final probabilities also depend on GPT's
logits, the unigram bias, the votes, and the scores of every other candidate.

Adding the counts during training changes what GPT learns. Suppose the
next token is `milk` on a full-vocabulary step. For next-token cross-entropy,
the gradient on the *softcapped* logit for `coffee` is its predicted
probability. If the votes make GPT overconfident about `coffee`, the
gradient pushing its score down gets larger. We update the transformer and the learned hint
biases. The counts stay fixed.

<details>
<summary>Reproduce the two score changes in plain Python</summary>

The [table builder](../track_1_short/perf/kernels/infgram_prior.py) subtracts
one from each positive count. It redistributes that mass and 25 additional
pseudocounts according to the shorter-context estimate. This gives unseen
continuations some probability. We store the log ratio as a signed byte in
units of 1/16. The trigram calculation uses the decoded bigram estimate.

```python
from math import exp, log

def log_ratio(hits, total, distinct, base):
    mass = distinct + 25
    estimate = (max(hits - 1, 0) + mass * base) / (total + 25)
    code = round(16 * log(estimate / base))
    return max(-127, min(127, code)) / 16

def context_terms(token, of_token, cup_of_token, d1, d2):
    base = token / 102_833_259_466
    pair = log_ratio(of_token, 1_906_176_337, d1, base)
    triple = log_ratio(cup_of_token, 1_326_274, d2, base * exp(pair))
    return pair, triple, round(0.7 * pair + 0.5 * triple, 5)

# The two rows can each have 1 to 50,257 distinct followers.
# In these examples both extremes round to the same stored values.
for d1 in (1, 50_257):
    for d2 in (1, 50_257):
        assert context_terms(3_841_761, 276_882, 17_255, d1, d2) == (1.375, 4.5, 3.2125)
        assert context_terms(5_739_902, 604_648, 294_507, d1, d2) == (1.75, 6.5625, 4.50625)
```

For a fixed base, the estimate increases with the number of distinct
followers. Checking the two endpoints therefore covers every possible
count in between. This shortcut works for these examples. The trainer
counts distinct followers for every row.

</details>

We keep a full row of next-token scores for the **126,976 most frequent
adjacent pairs**. For a rarer pair, training skips the trigram term and
uses the bigram and unigram terms. We discount each positive count by
one to smooth the estimates. This can't remove a particular document
from the aggregate statistics.

## What should the embedding of coffee look like at step zero?

There's a second use for the same counts. Suppose we want `coffee` and
`tea` to start with something in common. Looking up how often one follows
the other would miss much of the relationship. Both can follow `hot`.
Both can precede `cup`. They also have distinctive neighbors. The index
contains 92,678 instances of `coffee beans` and just 13 of `tea beans`.

![Two tables of adjacent token counts for coffee, tea, and milk. Coffee and tea both follow hot about 33,000 times, but beans usually follows coffee and bags usually follows tea among these three choices.](figures/track2-embeddings.svg)

*Figure 3. Read across a row for one token. The blue half shows selected
followers, the green half selected predecessors. The largest count in each
column is highlighted. The initializer uses the whole vocabulary and
distances one through four.*

Imagine assigning a random vector to every token in the vocabulary. Add
up the vectors of all the tokens that follow `coffee`, weighted by how
strongly they're associated with it. Now do the same for `tea`, using
the same random vectors. Wherever their followers overlap, the two sums
pick up some of the same directions.

This is a matrix multiply. Let $A$ be a token-by-token matrix whose row
$i$ describes what tends to follow token $i$. Let $R$ be the initial
random output weights, arranged as one 256-dimensional row per token.
Then $AR$ summarizes followers, and $A^\top R$ summarizes predecessors.

The [initializer](../track_1_short/perf/kernels/infgram_prior.py) builds
$A$ from pairwise log ratios at four distances. In `a cup of coffee`,
`coffee` is one token after `of`, two after `cup`, and three after `a`.
We count each distance separately. Strong positive associations get extra
weight. In the stored integer units, we raise positive scores to the
power 1.5, keep negative scores linear, and sum over distances.

### One more pass through the neighbors

We refine the random projection in two ways.

1. **Find shared patterns.** Starting from the follower projection, multiply
   by $A^\top$ and then by $A$. Tokens with similar followers exchange
   information. We center and normalize between multiplies, then whiten
   the result so that a few high-variance directions don't dominate.
   We blend 47.5% of the original projection with 52.5% of this refinement.
   We repeat the calculation in the other direction for predecessors.
2. **Look at each neighbor from the other side.** For `coffee`, one follower
   is `beans`. We want to know what else can *precede* `beans`. So each
   follower contributes its predecessor vector. Conversely, `hot` contributes
   a vector describing what can *follow* it.

Here's the structure of the calculation in PyTorch-style pseudocode.
`center` subtracts the mean across tokens and normalizes each row.
`whiten` decorrelates the 256 channels and normalizes the rows again.

```python
def project(A, R):
    raw = normalize(A @ R)
    x = center(A.T @ center(raw))
    x = center(A @ x)
    return normalize(0.475 * raw + 0.525 * whiten(x))

followers = project(A, R)
predecessors = project(A.T, R)
left = whiten(center(A @ predecessors))
right = whiten(center(A.T @ followers))
E = center(cat([left[:, :128], right[:, 128:]], dim=1))
E = E * (0.065 * 256**0.5)
```

We [copy the result](../track_1_short/model/gpt.py#L987-L991) into both
the input embedding table and the output projection. That means even
the very first retrieval hint uses an embedding informed by the corpus.
The count tables are fixed across seeds. The projection uses each seed's
random weights and runs **on the training timer**.

We tried repeating the neighbor pooling. In a 60-step experiment with
seeds 401–404, one round gave mean loss **2.91323**. Two, three, and four
rounds gave 2.91907, 2.92044, and 2.91992. One round gave the lowest
loss on each of the four seeds, so we kept it.

## Combining the evidence at validation

We train with a sampled vocabulary for the first 52 steps. At validation
we score all 10,485,760 targets with the full vocabulary.
We also use more of the counts we computed for initialization.

Take the same prediction again.

```text
       ordered    a    cup    of  |  coffee
          4       3     2      1  |  distance to the prediction
```

During training, the two context terms in the loss look at `of` and
`cup of`. At validation the [scoring kernel](../track_1_short/perf/kernels/eval_ce.py)
can also ask what tends to appear two positions after `cup`, three after
`a`, or four after `ordered`. These are averages over all the intervening
tokens.

For two-token contexts we allow a gap as well. For example, `a … of`
groups `a cup of` with `a bag of` and `a pair of`. We use two spacings
between the input tokens and four distances from the later token to the
prediction. All eight combinations use only the visible prefix.

Storing a separate score for every output token would be expensive.
Each of the eight tables covers 2,097,152 common contexts. We group
output tokens into 2,048 buckets using `token_id % 2048` and store a
four-bit adjustment per bucket. That costs **2 GiB per table**. Two tokens
in the same bucket share this one adjustment. They still have separate
neural logits and separate scores in the full-resolution tables.

Several sources can favor the same token. In our example, `coffee` gets
all 20 primary votes, appears in the wider search, and has a high score
after `cup of`. Treating these as independent observations would be a
poor way to combine them.

We [adjust the wider search's contribution](../track_1_short/perf/kernels/infgram_bias.py)
using the match length, how concentrated its votes are, and whether the
token already got a primary vote. Before the timed runs, we fit that adjustment on
262,144 examples from four FineWeb training shards. As the match gets longer,
the final scorer generally gives more weight to the neural logit with
its retrieval bias and less to the short-context counts. It applies the
softcap, masks noncanonical token continuations, and normalizes in FP32.

## From 230 updates to 56

Going from 3.28 to 2.92 nats per token means the geometric mean
probability assigned to the correct tokens has to increase by **43%**,
since $\exp(3.28 - 2.92) \approx 1.43$.

Our first experiment was to give the [Track 1 model](BLOG.md) more steps.
At 220 steps we got 2.92383. At 240 we got 2.90117. We picked 230 and
ran six new seeds. All six cleared the target. That gave us a baseline
with the same index for testing the new recipe.

We built both recipes on
[Track 1 record #92](../records/track_1_short/2026-08-30_ANVIL2/README.md).
We kept its ANVIL and Adam optimizers, sampled softmax, multi-token
prediction, late weight averaging, FP8 kernels, and CUDA graph capture.
[Track 2 record #18](../train_gpt_medium.py) is the Medium model we
compare against in Figure 4.

| Component | Extended Track 1 model | Our Track 2 model |
|---|---:|---:|
| Updates | 230 | 56 |
| Tokens per update across eight GPUs | 131,072 | 98,304 |
| Total training tokens | 30,146,560 | 5,505,024 |
| Attention blocks | 7 | 4 |
| MLPs | 10 of width 1,024 | 4 of width 768 |
| Learned hashed n-gram table | Enabled | Removed |
| Mean validation loss | 2.90861 | 2.91397 |
| Median training timer | 2.918 s | 0.5235 s |

We ran [six launches per recipe](TRACK2_EVOLUTION_HISTORY.md) on the same
host. The new recipe was **5.57× faster** on the training timer with
**82% fewer training tokens**. The mean loss went up by 0.00536. The comparison
includes all the changes to the model, schedule, and use of the index.

### What fits in four blocks

Our [transformer](../track_1_short/model/gpt.py) is still 256 channels
wide with two attention heads. We kept the original eleven positions in
the residual stream to preserve the skip connection and the middle hint
injection. Only positions 0, 3, 8, and 10 run attention and an MLP.

When we first skipped the other blocks, the optimizer still did work on
the slots reserved for their matrices, and the GPUs still exchanged them.
We packed just the active matrices into three banks, one each for queries
and keys, values and outputs, and MLPs. Each bank has eight matrices,
one per GPU for the sharded update.

Each GPU gets 12,288 tokens per step. We start with short sequences and
a sampled vocabulary, then expand both.

| Steps | Maximum segment length | Short / long attention windows | Softmax columns |
|---|---:|---:|---:|
| 1–15 | 896 | 128 / 384 | 10,240 |
| 16–32 | 2,048 | 384 / 896 | 10,240 |
| 33–41 | 2,560 | 640 / 1,408 | 14,336 |
| 42–52 | 2,560 | 640 / 1,408 | 24,576 |
| 53–56 | 2,560 | 768 / 1,664 | 50,304 |

The [sampled softmax](../track_1_short/sampled_softmax.py) includes every
target in the microbatch and fills the remaining slots with negatives.
The 20 retrieved IDs are a separate sample for each position. A suggestion
outside the sampled vocabulary still contributes to the embedding mean.

The [auxiliary losses](../track_1_short/config.py) for predicting two and
three tokens ahead start with weights 0.35 and 0.175. From step 33 we train
only on the next token. The last four updates use all 50,304 padded columns.

We also [shorten Adam's memory](../track_1_short/training.py#L104-L124).
Squaring a decay factor halves the number of updates it takes for an
old gradient's weight to fall by half. For example, the token embeddings
go from $(0.5, 0.95)$ to $(0.25, 0.9025)$. We leave the value embeddings
on their own four-step cycle.

![Training curves on eight H100s. Track 2 record 18 ends at 2.9165 after 1,041 seconds. Our six instrumented runs end at mean loss 2.9128 and median training time 0.504 seconds.](TRACK2_LOSS.png)

*Figure 4. Orange shows the [published log for record #18](../records/track_2_medium/2025-12-31_BulkSmallTrackTransfer/354be270-7d41-44b7-8064-f040923f024f.txt).
For the blue curve we saved weights after every update in six trials that
shared one warmup, then scored the snapshots. Each blue point shows
median training time and mean loss. Our model also uses the 100B index.*

We also saved a checkpoint **before the first update**, just after
initializing the embeddings. Its mean loss was already **4.28110**.
That measures the whole predictor, including retrieval and the validation
scorer. The curve starts at the first update.

The mean first went below the Track 1 target of **3.28 at step 13**.
At step 55 it was 2.92348, still above the Track 2 target. The last
point reached 2.91279. That drop includes both the final update and
weight averaging.

## How many steps would you budget?

We tried seven schedules on the same 32 seeds. Each dot below represents
a complete run. Changing the schedule length moves the stage boundaries
and learning rate decay, so a 53-step run gives a different model from
checkpoint 53 of a 56-step run.

![Final losses for 32 seeds at each of seven schedule lengths. At 53 steps seven seeds miss 2.92. At 56 and 60 steps every seed finishes below 2.92.](figures/track2-steps.svg)

*Figure 5. Each row used one launch with fresh weights and optimizer state
per seed. The diamonds mark mean loss. The horizontal position of a dot
shows its loss. We spread the dots vertically to make overlapping runs
visible.*

**53 steps** looked tempting. The median timer was 482 ms, and the mean
loss was 2.91836. But seven of the 32 seeds missed the target. In eight
fresh launches, two more missed and the median timer rose to 532.5 ms.

The **56-step schedule** was the shortest one to clear the target on all
32 seeds. We kept it. Going to **60 steps** lowered mean loss from
2.91220 to 2.90431 for an extra 8.5 ms on the median timer in this sweep.
The [repeat runs](TRACK2_EVOLUTION_HISTORY.md#repeatability)
show larger timing variation across cache builds.

## What the timer covers

The headline number comes from
[six independent compiled launches](TRACK2_BEST_RECIPE.md#six-independent-launches-per-mode)
on seeds 601–606. Each started eight new processes. The first built the
shared tables and the others reused them. The original index was already
in host memory. These runs scored only the final model. We report their
**0.5235 s** median separately from the **0.504 s** in Figure 4.

The [training clock](../train_gpt.py#L553-L654) starts after index setup,
initialization of frequency biases, compilation, and warmup. It includes
the seed-specific embedding projection, data loading, training, weight
averaging, and the lookups and transfers for both splits. All eight ranks
finish retrieval before the clock stops. Validation forward passes and
the final loss reduction happen afterward.

Read `train_time` from the line containing `val_loss`. For example, seed
602 printed the following two lines.

```text
step:56/56 train_time:409ms step_avg:7.31ms
step:56/56 val_loss:2.9150383 train_time:531ms step_avg:9.47ms
```

The first line reports progress before finalization. **531 ms** is the
training time for that run.

## Trying it yourself

For the [cached recipe](TRACK2_BEST_RECIPE.md#repeated-runs-with-a-cache),
budget about **1.4 TiB of host RAM**. The reversed index takes 670.40 GiB,
and the shared lookup and count tables take another 612.28 GiB. Each GPU
holds 31.41 GiB of static scores. The [setup guide](TRACK2_BEST_RECIPE.md#environment)
also describes a direct lookup option that needs less host memory.

After setting the environment variables and creating the cache directory
in the guide, run the 56-step recipe with seed 602 from the repository root.

```bash
TRACK2_EAGER=0 TRAIN_SEED=602 bash run.sh
```

## What would change with a different evaluation set?

We also [checked four other FineWeb slices](TRACK2_EVOLUTION_HISTORY.md#what-the-index-overlap-means)
in a separate experiment using seed 601. We kept the training prefix and
recipe fixed and scored 10,485,760 targets from each slice. The standard
validation loss was 2.91354. The other four averaged 3.00240, and all four
missed 2.92. Those slices also overlap the index.

A clean test would set aside the evaluation documents **before** building
the index and its tables, then choose the recipe on a different split.
The coffee example shows why both steps matter. We could point to the
exact occurrence we excluded from the vote. Its tokens still contributed
to the counts that initialized the embeddings and scored every candidate.
