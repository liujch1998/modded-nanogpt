# Training NanoGPT to 2.50 loss in under 5 seconds

**4.85 seconds on the training timer.** That's the median for six seeds on
eight H100s. All six finished below 2.50 nats per token on the 10,485,760
FineWeb validation targets. The mean was **2.49226**.

We called this experiment **Track L2p50**. We started with
[our Track 2 recipe](TRACK2_BLOG.md) and moved the target from 2.92 to 2.50.
That means the geometric mean probability assigned to the correct
token has to grow by **52%**, since
$\exp(2.92-2.50) \approx 1.52$. With about five seconds to train, the
old model reached 2.71072 after 1,024 updates.

It took two fits to reach 2.50. We trained a larger transformer for
**236 updates**, froze it, then trained a second model with just
**41,345 parameters**. It learns how much to trust a retrieved passage
when it disagrees with GPT or with another passage.

Both models use a 100-billion-token index that overlaps the validation set.
We build the index and its count tables before the clock starts. The timer
includes index lookups and both fits. The result measures a model with
access to that corpus. We haven't established a held-out speedrun record.

## One adjective changes all 20 votes

In [the Track 2 post](TRACK2_BLOG.md#twenty-votes-for-coffee) we asked the
index to finish a sentence. I ran the same lookup again, then added one word.

```text
I sat at the counter and ordered a cup of | 20 votes for coffee
I sat at the counter and ordered a large cup of | 20 votes for warm
```

Where did `coffee` go?

An n-gram lookup asks what followed the last few tokens of the input
elsewhere in the corpus. To avoid retrieving a training example's own
continuation, we look for the **longest ending that occurs at least twice**.
If one occurrence matches an extra token to the left, we exclude it. There
can be at most one such occurrence, or we'd have picked the longer ending.

For the second sentence the shared ending is `and ordered a large cup of`.
It occurs twice. One passage has `counter` immediately before it, just as
our input does. We remove that occurrence. The other has `trees` there
and continues with `warm`. Our lookup always fills 20 slots, so this one
passage fills all 20.

![The two passages matching “and ordered a large cup of” continue with “coffee” and “warm”. The one preceded by “counter” is excluded. At the earlier word “a”, a different passage continues with “cup of coffee”.](figures/l2p50-coffee.svg)

*Figure 1. Actual lookups in the reversed FineWeb 100B index, shown in
reading order. The dash marks a gap in the alignment. We omit the leading
spaces on GPT-2 tokens.*

So a unanimous vote can come from **one observation**. We can get more
evidence by reusing a query we ran three tokens ago.

## What did we retrieve at “ordered a”?

Stop the input just after `I sat at the counter and ordered a`. The index
contains that entire prefix twice. One of the passages goes on to say
`cup of coffee`. The other starts its continuation with `single`.

Neither primary match suggested `large`. Once we've read
`large cup of`, we can ask a different question. **If we skip the extra
word, where does the passage pick up again?**

Here `cup of` lines up exactly. The next word in the indexed passage,
`coffee`, gives us another candidate. We can read forward in the index
without reading the token after `of` in the input.

We call the earlier position an *anchor*. We keep up to 128 indexed
continuations per anchor. For each one we store the first suggested token
and up to 16 more. We can reuse an anchor for predictions as far as
192 input tokens later in the same document. That asymmetry is useful.
A paragraph in the input might cover what the indexed passage says
in just a few words.

The [alignment code](../track_1_short/l2p50/alignment.py) counts several
kinds of agreement separately. A single inserted word, a substitution,
and a shared ending after a larger gap give the scorer different signals.
For the wider search we compare up to four tokens immediately before
the proposed continuation. A match on `cup of` carries more information
than a match on `of` alone.

### Could a shifted passage point back to our own token?

There's a subtle problem with allowing gaps. Even if a passage starts
somewhere else, shifting the alignment could bring its proposed token
right back to the position we're trying to predict.

Consider the lower half of Figure 1. If the proposed `coffee` were at the
very position we're scoring, the two `cup of` sequences would occupy the
same positions. The indexed `a` would then have to occupy the position of
`large` in our input. We can rule that out using only the prefix.

Here's the general check. Call the input tokens `x`. We've read through
position `i` and want to predict `x[i+1]`. Our earlier anchor is at position
`a`, so we've read `u = i - a` tokens since then. Number the continuation
after the indexed anchor `y[0], y[1], …` and suppose it proposes `y[v]`.

| Alignment | What would have to be true for a self-match? |
| --- | --- |
| `u = v` | The first tokens after the two anchors would agree, so `y[0] = x[a+1]`. |
| `u > v` | The indexed anchor would land later in the input, so `x[i-v] = x[a]`. |
| `v > u` | The input anchor would land inside the indexed continuation, so `y[v-u-1] = x[a]`. |

We always reject a match on the first token after the anchor. For unequal
gaps we also reject the corresponding equality in the table. These
conservative checks can discard useful evidence. They let us rule out
the same position without knowing its token. In our example `u = 3`,
`v = 2`, and the two checks compare `cup` with `large` and `large` with `a`.

## How many independent clues do we have?

We can also drop words from the left of the current query. Each time
the set of matching positions grows, we get a new estimate. The same
excluded occurrence stays out at every length.

| Ending at the current position | Eligible occurrences | Examined for counts | Continued with `coffee` |
| --- | ---: | ---: | ---: |
| `and ordered a large cup of` | 1 | 1 | 0 |
| `ordered a large cup of` | 6 | 6 | 1 |
| `a large cup of` | 1,654 | 48 | 15 |
| `large cup of` | 2,339 | 48 | 18 |

Look at what happens when we drop `ordered`. We go from six eligible
occurrences to 1,654. The lookup samples 48 of them, and 15 continue
with `coffee`. We have a larger sample now, but we've lost a useful
clue. Someone was placing an order.

We keep some of that context by looking at up to 64 tokens **before**
each matching phrase. How many words occur in both passages? Are those
words unusual? Did they occur next to one another? A nearby `counter`
is more informative here than another `the`.

There's a trap in adding up all these counts. At the earlier `a`, we
found `cup of coffee` once with the full prefix, once after dropping `I`,
and three times after dropping `I sat`. I checked the positions in the
index. Those five hits come from **three places**. The first occurrence
appears in all three searches.

We keep the counts at each suffix length separate. The model can learn
how much agreement between these overlapping searches is worth.

<details>
<summary>Reproduce the two lookups and the table on CPU</summary>

Run this from the repository root with `INFGRAM_RECIPE=l2p50` and
`INFGRAM_INDEX` set as in the [recipe](L2P50_BEST_RECIPE.md#reproduce-the-run).
The direct lookup memory-maps the index. It doesn't need the shared cache
or a trained model.

```python
from collections import Counter
import os
import tiktoken
from track_1_short.config import HINT_COLUMNS, REFERENCE_BASE, REFERENCE_COUNT
from track_1_short.infgram import Infgram

enc = tiktoken.get_encoding("gpt2")
index = Infgram(os.environ["INFGRAM_INDEX"], match_info=True)
stem = "I sat at the counter and ordered a"

for middle in ("", " large"):
    ids = enc.encode(stem + middle + " cup of")
    data = index(ids, [0, len(ids)], training=False).numpy()
    print(Counter(enc.decode([int(w)]) for w in data[-1, :20]))

# The second prefix is still in scope. Each histogram has four
# summary fields followed by 48 packed (count, token ID) entries.
coffee, = enc.encode(" coffee")
for level in range(4):
    start = HINT_COLUMNS + 52 * level
    row = data[-1, start:start + 52]
    votes = sum(int(v) >> 16 for v in row[4:] if int(v) & 65535 == coffee)
    print(int(row[0]), int(row[1]) & 65535, votes)

# Recover the first three indexed tokens after the earlier "a".
a = len(enc.encode(stem)) - 1
refs = data[a, REFERENCE_BASE:].reshape(-1, REFERENCE_COUNT)
cup, of, coffee = enc.encode(" cup of coffee")
matched = ((refs[0] & 65535) == cup) & ((refs[1] & 65535) == of)
matched &= ((refs[1] >> 16) & 65535) == coffee
print(Counter(int(level) for level in refs[0, matched] >> 26))
```

The four rows print the eligible count, sample size and number of `coffee`
tokens. The last line counts `cup of coffee` by suffix level at `a`.
Level zero is the longest. Levels zero, one and two have 1, 1 and 3 hits.

</details>

## Learning when to trust a match

Our [Track 2 model](TRACK2_BLOG.md#combining-the-evidence-at-validation)
already combines GPT's output with several signals from the index. It can
raise a token's score because the token got votes, because it's common
after the last word, or because it's common after the last two words.
`coffee` often gets credit from all three. How much more credit should
it get for the match across `large`?

We let a small network learn that from examples. After the transformer
finishes training, we average its late weights and freeze it. Then we give
it fresh examples from four FineWeb **training** shards. We run the same
lookup and scoring code we'll use at validation.

The input to the small network is a vector of **192 numbers per candidate**.

| Features | What they tell us about a candidate such as `coffee` |
| ---: | --- |
| [64](../track_1_short/l2p50/features.py) | How much does GPT like it? How much did the index priors move its score? Has it appeared in this document? |
| [64](../track_1_short/l2p50/context.py) | How often did it follow each ending? Did the surrounding words resemble ours? |
| [32](../track_1_short/l2p50/alignment.py#L20-L174) | Did a short edit or skipped span expose it as a continuation? |
| [32](../track_1_short/l2p50/alignment.py#L177-L386) | How much support came from earlier anchors across different gaps? How well did the endings line up? |

We feed those numbers through the same [two-hidden-layer MLP](../track_1_short/l2p50/scorer.py#L71-L82)
for every candidate. Each hidden layer has 128 units and a SiLU activation.
Its only output is a number to add to that candidate's logit. We clip the
adjustment to the interval from −5 to +10.

Why train this little network after GPT? We want it to learn the errors
of the **particular model we just trained**. A unanimous lookup backed by
one observation is easy to recognize from the counts. Whether GPT has
already given that observation too much weight depends on its logits.

### Adjust 1,024 tokens and still score the full vocabulary

Running the MLP on every vocabulary entry would be expensive. We start
with the Track 2 distribution over the full vocabulary, including the
index priors, the learned vote biases and the tokenizer mask. We then
choose **1,024 candidates** for a closer look.

The [selection kernel](../track_1_short/perf/kernels/eval_ce.py#L72-L103)
partitions tokens into 4,096 buckets by token ID modulo 4,096. It keeps
one winner per bucket. We arrange those winners into 128 groups and
keep the best eight in each group. This gives us a fixed budget without
sorting the vocabulary. A token seen in the last 1,024 input positions
of this document gets a three-point bonus in both rounds of selection.
This makes recent tokens more likely to be rescored while preserving
their base probabilities.

Suppose, just for illustration, the base model puts 10% on `coffee`,
20% on `warm` and 70% on everything else. Give `coffee` a logit increase
of $\log 4$ and `warm` a decrease of $\log 2$. Their weights become
0.40 and 0.10. The other weights still sum to 0.70. We're left with a
total of 1.20, so we divide **every** weight by 1.20.

![Illustrative probability calculation. Coffee rises from 0.10 to one third, warm falls from 0.20 to one twelfth, and the rest of the vocabulary goes from 0.70 to seven twelfths.](figures/l2p50-mass.svg)

*Figure 2. A made-up distribution to show the arithmetic. Even a token
with no logit adjustment gets a new probability.*

If the next token turns out to be `tea` and we left its logit alone,
our loss on that example **increases** by $\log 1.20$, about 0.182 nats.
That penalty teaches the MLP to be careful about promoting `coffee`.

We can compute that change without a second vocabulary-wide softmax.
Write $p_j$ for the original probability, $d_j$ for the change in logit,
$S$ for the shortlist and $t$ for the target. Set $d_t=0$ if the target
is outside the shortlist. The [change in cross entropy](../track_1_short/l2p50/scorer.py#L60-L68)
is exactly

$$
\Delta L = \log\left(1 + \sum_{j \in S} p_j \left(e^{d_j} - 1\right)\right) - d_t.
$$

The 1 is the mass of the original distribution. Each term in the sum
removes a candidate's old weight and puts back its new one. We use the
target only to read out the loss at validation. The shortlist, features
and corrections are already determined by the input.

### How we fit the MLP in time

We take 32,768 positions on each of eight GPUs from each of four
training shards. That's **1,048,576 positions**. During fitting we start
with a wider shortlist of 2,048 candidates per position. Storing all
192 features in BF16 would take 768 GiB across the eight GPUs.

Instead, we split the candidates into 16 groups of 128. We draw one
representative per group in proportion to its base probability. If the
correct training token is on the shortlist, we keep it as the representative
of its group. The representative gets its own features, but we weight its
correction by the **whole group's probability mass** in the loss.

This approximation cuts feature storage to **6 GiB total**. We cache
those features once and make ten shuffled passes. At a global batch size
of 8,192 that's **1,280 AdamW updates** to the tiny network, all on the
training timer. The transformer stays frozen throughout.

At validation we freeze the MLP too. We evaluate all 1,024 shortlisted
tokens individually, and the formula above uses each token's own
probability.

## What fits in 236 transformer updates

Our starting point was the [Track 2 model](TRACK2_BLOG.md), which in turn
builds on [Track 1 record #92](../records/track_1_short/2026-08-30_ANVIL2/README.md).
We kept the ANVIL and Adam optimizers, multi-token prediction, FP8 kernels,
CUDA graphs and late weight averaging. We also kept Track 2's count-based
initialization and its two paths for suggestions. GPT reads the suggested
tokens as embeddings and can adjust their output logits directly.

| Model or training budget | Track 2 | Track L2p50 |
| --- | ---: | ---: |
| Transformer width | 256 | 512 |
| Attention layers | 4 | 8 |
| MLPs | 4 of width 768 | 8 of width 1,536 |
| Tokens per step across eight GPUs | 98,304 | 196,608 |
| Transformer updates | 56 | 236 |
| Transformer training positions | 5,505,024 | 46,399,488 |
| Extra positions for the final MLP fit | 0 | 1,048,576 |

One new input comes from counts of three-token sequences. For a common
pair like `cup of`, the index already tells us which tokens tend to come
next. We [pool vectors for those continuations](../track_1_short/perf/kernels/infgram_prior.py#L483-L496)
to build a vector for the pair. GPT sees that vector as soon as it reads
`of`. As with the token embeddings, we compute the projection for each
new seed on the training clock.

We also changed the training softmax. Each GPU gets 24,576 positions
per step. For the first 180 steps, we [split the output computation](../track_1_short/l2p50/segmented.py)
into three groups of 8,192 positions. Each group uses 4,096 output
classes, including all its distinct training targets. A common word can
appear in several groups, so we sum its gradients before updating its
embedding. Attention still sees the same documents.

For the next 52 steps, each GPU uses one set of 8,192 classes. The last
four updates use the full vocabulary. This training shortcut is separate
from the shortlist for the correction model.

## How much did the extra retrieval buy us?

In one [matched experiment](L2P50_EVOLUTION_HISTORY.md#learning-from-earlier-positions)
we trained for 428 steps with the same seed and changed which features
the correction model could see. With the short edits turned off we got
**2.50382**. Turning them on brought the loss to **2.48883**.
At 362 steps we ran a similar test for the more flexible gaps. Loss fell
from **2.50622 to 2.48828**. Those are two different experiments. We
can't add the gains together.

We tried shortening the run again. The 286-step recipe averaged
2.49895, but one seed finished at 2.50077. Extending the anchor search
and giving the MLP more room to raise a logit helped us get below 2.50
more consistently, even after cutting another 50 steps.

![Each point is a final loss. The 528- and 482-step recipes passed on every seed, the 286-step recipe missed once, and the 236-step recipe passed six times with a median training time of 4.8495 seconds.](figures/l2p50-runs.svg)

*Figure 3. Each row is a different recipe. Each dot is a fresh initialization.
The dashed line is the target. Times are medians on the training clock.
These are final evaluations, so the plot doesn't tell us when any single
run first crossed 2.50.*

## Where the timer stops

The six runs in the last row shared one compiled launch. Each seed reset
the model and optimizer, read the same training streams, ran its own
lookups and fit its own correction model. We measured losses from
**2.49101 to 2.49304**. Training took **4.711 to 5.055 seconds**, with
five of the six seeds under five seconds.

The [timer](../train_gpt.py#L582-L686) starts after setup, compilation and
warmup. It includes the seed-specific projections, transformer training,
weight averaging, the second fit and the index lookups and transfers for
validation. It waits for the last rank. After the clock stops, the validation
forward pass compares the retrieved passages with each input, applies the
frozen correction and computes the loss. We then reduce it across GPUs.
The [history](L2P50_EVOLUTION_HISTORY.md#what-the-clocks-measure)
reports the cost of that work separately.

To try it, follow the [setup instructions](L2P50_BEST_RECIPE.md#reproduce-the-run).
The benchmark used 670.40 GiB for the resident index and another 612.28 GiB
for shared tables on a 1.5 TiB host. With the environment and cache set up,
we can run a single seed from the repository root.

```bash
INFGRAM_RECIPE=l2p50 TRACK2_EAGER=0 TRAIN_SEED=641 bash run.sh
```

Read `train_time` on the line that also prints `val_loss`. The earlier
progress line at step 236 precedes the second fit.

## What the coffee example can't tell us

We can point to the exact occurrence removed from the lookup at `of`.
We can also explain why the `coffee` found across the gap cannot be at
the position we're scoring. Neither check removes a document from the
corpus. If several occurrences match the entire visible prefix, we can't
distinguish them from that prefix alone. Copies can still vote, and the
aggregate counts still include overlapping text.

We also used the same validation split repeatedly to choose the recipe.
To measure generalization to unseen documents we'd set those documents
aside before building the index or any of its tables, tune on a separate
split, and evaluate the frozen recipe once on the held-out documents.
