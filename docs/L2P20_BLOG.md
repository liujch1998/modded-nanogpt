# Training NanoGPT to 2.20 loss in under 50 seconds

We trained NanoGPT to **2.19819 nats per token** in **48.951 seconds**
on eight H100s. That's the mean loss and median training time over three
seeds. All three finished below 2.20 in under 50 seconds. Including the
time to score all 10,485,760 FineWeb validation targets, the median wait
for the loss was **133.157 seconds**.

We called this experiment **Track L2p20**. Our
[previous recipe](L2P50_BLOG.md) reached 2.50 in just under five seconds.
Going from 2.50 to 2.20 means the geometric mean probability of the
correct token has to grow by **35%**, since $\exp(2.50-2.20) \approx 1.35$.
We tried giving the old model a minute. After 4,096 updates and 58.965
seconds of training it reached **2.30519**. That left another 11% to
find in the geometric mean probability of the right word.

We got there in 1,584 updates by widening the transformer and changing
what we did after freezing it. We followed retrieved passages much
farther and taught a small network to compare the evidence for competing
next tokens. That last change matters even when the index looks unanimous.

The index contains 100 billion GPT-2 tokens from FineWeb and
[overlaps the validation text](TRACK2_EVOLUTION_HISTORY.md#what-the-index-overlap-means).
Both the training setup and the interpretation of the loss depend on
that fact. We also used this split to choose the recipe. These are local
measurements with access to that corpus.

## Where did the coffee go?

Here's the sentence from [our last post](L2P50_BLOG.md#one-adjective-changes-all-20-votes).
I ran it through the new lookup code.

```text
I sat at the counter and ordered a large cup of ____
```

The 20 suggestions at `of` are still **20 copies of `warm`**.

An *n-gram* is a sequence of $n$ tokens. A lookup asks what followed the last few tokens of the input
elsewhere in the corpus. Start with `of`, extend to `cup of`, then
`large cup of`, and keep going. We have to allow for the possibility
that the input itself is in the index. To leave room for another example,
we use the longest ending that occurs at least twice.

Here that ending is `and ordered a large cup of`. Two passages match.
One also matches `counter` immediately to the left. We exclude that
occurrence because we might be reading its very next token. The other
passage has `trees` on the left and `warm` on the right. One observation
fills all 20 slots.

The last time we looked at this example, we recovered `coffee` by going
back to the lookup at `a`. This time let's go all the way back to
`counter`. One of the passages we found there goes on to say
`and ordered a cup of coffee`. It has almost the whole sentence.
Why didn't we use it from there last time?

## When is it safe to follow a passage?

Call the earlier word `counter` our *anchor*. Our previous
[alignment code](../track_1_short/l2p50/alignment.py#L263-L277)
discarded a passage if the first word after the anchor matched the input.
If the input said `and` and the index said `and` too, we couldn't yet
rule out retrieving our own continuation.

But by the time we predict the word after `of`, we've seen six more
tokens. We have two ways to line up the text and **we need to check both**.

![Aligned at counter, the input has large where the indexed text has cup. Aligned at the prediction, the input has and where the indexed text has counter.](figures/l2p20-coffee.svg)

*Figure 1. Two ways the retrieved passage could point back to our input.
The orange words rule out each possibility. We omit the leading spaces
on GPT-2 tokens.*

1. **Could the two anchors be the same occurrence?** Line them up.
   The first three words agree. Then the input says `large` where the
   index says `cup`. We can see that disagreement before either prediction.
2. **Could the proposed `coffee` be the very position we're scoring?**
   Line up `coffee` with the blank. The indexed `counter` would have to
   sit at the input's `and`. Those are different tokens. Now we can safely
   use the match on `cup of`.

The second check matters because we allow gaps. Showing that the anchors
are at different positions still leaves open the possibility that the
two continuations meet at the prediction.

Here's the general rule in the [kernel](../track_1_short/l2p50/alignment.py#L215-L259).
Let $u$ count the visible input tokens after the anchor and $v$ count the
indexed tokens before the proposed word. In this example $u=6$ and $v=5$.
We look for a mismatch at a zero-based offset $j$ in the first 64 tokens
after the anchor. It counts only if

$$
j < \min(u, v).
$$

Our first mismatch has $j=3$. The strict inequality keeps the unknown
input token and the proposed word out of this check. A different token
immediately *before* the matched phrase can also establish that the
anchors differ. For unequal offsets we separately look for a contradiction
under the shifted alignment, as in the second alignment in Figure 1. We drop
a suggestion if we can't establish the required differences.

### Six references to three places

I checked the addresses of the `coffee` tokens in the index. Four
lookups reached **the same position**. Two more reached other positions.

| Earlier lookup | Indexed continuation we followed | Matching references |
| --- | --- | ---: |
| `counter` | `and ordered a cup of coffee` | 1 |
| `and` | `ordered a cup of coffee` | 1 |
| `ordered` | `a cup of coffee` | 1 |
| `a` | `cup of coffee` | 3 |

So `warm` has 20 suggestion slots from one place. These six references to
`coffee` come from three places. Neither count tells us how much to change
the logits. We give the scorer features about the agreement, where it
happened, and how the match picked up again after `large`. The example
shows how `coffee` gets considered. We haven't measured which word the
trained model ranks first for this sentence.

<details>
<summary>Reproduce the six references on CPU</summary>

Run this from the repository root with `INFGRAM_RECIPE=l2p20` and
`INFGRAM_INDEX` set as in the [recipe](L2P20_BEST_RECIPE.md#reproduce-the-measurement).
The lookup memory-maps the index and needs neither a trained model nor
the shared lookup cache. We search the returned references for one
particular continuation to illustrate the two checks above.

```python
import os
from collections import Counter

import tiktoken
from track_1_short.config import REFERENCE_BASE, REFERENCE_COUNT, STORED_PREFIX_BASE
from track_1_short.infgram import Infgram

enc = tiktoken.get_encoding("gpt2")
index = Infgram(os.environ["INFGRAM_INDEX"], match_info=True)
stem = enc.encode("I sat at the counter and ordered a")
x = stem + enc.encode(" large cup of")
rows = index(x, [0, len(x)], training=False).numpy()
print(Counter(enc.decode([int(t)]) for t in rows[-1, :20]))

locations = []
for a in range(4, len(stem)):  # counter, and, ordered, a
    row = rows[a, REFERENCE_BASE:STORED_PREFIX_BASE]
    wanted = stem[a + 1:] + enc.encode(" cup of coffee")
    u = len(x) - 1 - a
    v = len(wanted) - 1
    for header, lo, hi in row.reshape(3, REFERENCE_COUNT).T:
        if header < 0:
            continue
        p = (int(hi) << 32) | (int(lo) & 0xFFFFFFFF)
        # Reversed storage. The next token after the anchor is at p - 1.
        y = [int(index.tokens[p - 1 - k]) for k in range(v + 1)]
        if y != wanted:
            continue
        assert any(y[k] != x[a + 1 + k] for k in range(min(u, v)))
        assert x[-1 - v] != x[a]  # shifted anchor, since u > v
        locations.append(p - 1 - v)
print(len(locations), sorted(Counter(locations).values()))
```

The output is `Counter({' warm': 20})` and `6 [1, 1, 4]`. We count the
positions of the proposed word, since the four anchors themselves have
four different addresses.

</details>

## How far can we follow a match?

L2p50 kept up to 128 passages at each earlier position. For each passage
it kept the first suggestion and 16 more tokens. We traded breadth for
length. We now keep up to **32 passages**, each with the first suggestion
and **768 more tokens**. We can return to an anchor as far as **704
tokens back** in the same document, up from 192.

We look in both directions around the matching phrase.

- **Before the phrase**, we try up to four suffix lengths that give us
  different sets of occurrences. At each length we compare up to 96
  preceding tokens. Finding `counter` somewhere nearby is useful even if
  the two passages put it at different distances from `ordered`. We
  [record](../track_1_short/l2p20/prefix.h) how rare the shared words
  are and how closely their positions agree. We save 32 bytes of features
  for each of up to 64 proposed words.
- **After an earlier match**, we look for places where the passages
  agree again. A match on `of` alone is weak. A match on `cup of` is
  stronger. We also [compare the sets of words](../track_1_short/l2p20/passages.py)
  between the anchor and the prediction. That helps distinguish a passage
  about ordering a drink from one that happens to end with the same word.

For common words, searching hundreds of positions on both sides can
produce a lot of accidental matches. In the broad search, when both
offsets exceed 64 and they differ by at least six, we require two consecutive
matches for those common words. We use bit masks to find comparisons
worth making. The kernel [checks the actual token IDs](../track_1_short/l2p50/alignment.py#L434-L470)
before it promotes a word.

### Send the address, then read the text

Moving the results of all those lookups would be expensive. With two
bytes per token, just the extra text for one position takes
$32 \times 768 \times 2 = 49{,}152$ bytes. Across the validation set
that's **480 GiB** before we include any other features.

![A fully expanded row costs 52,224 bytes. Sending offsets reduces the row to 3,328 bytes, including 384 bytes of passage headers and addresses.](figures/l2p20-offsets.svg)

*Figure 2. Two ways to represent one [lookup row](../track_1_short/config.py#L40-L57).
Multiplying the row sizes by the number of validation targets gives
510 GiB and 32.5 GiB respectively. These are layout calculations. The
GPU expands only a small part of the validation set at a time.*

We split one read-only copy of the indexed tokens across the eight GPUs,
about 24 GiB each. For every passage the CPU sends a four-byte header
and an eight-byte address. The GPU that needs the text can
[read it from the GPU that owns it](../track_1_short/l2p20/corpus.py).
We expand 8,192 new positions at a time, keeping up to 704 earlier
positions available for anchors across the boundary.

That decision also explains part of the timing. The training clock
includes finding the passages and sending their addresses. Reading
the text for validation and comparing it with the input happen during
the validation forward pass.

## What GPT learns in 1,584 steps

We started from [Track L2p50](L2P50_BEST_RECIPE.md). The ANVIL and
Adam optimizers, multi-token prediction, FP8 kernels, CUDA graphs and
late weight averaging came through [Track 1 record #92](../records/track_1_short/2026-08-30_ANVIL2/README.md).
From [Track 2](TRACK2_BLOG.md) we kept the count-based initialization
and two ways for GPT to use retrieved tokens. It reads their embeddings
and can adjust their output logits directly. L2p50 added a second fit
after freezing GPT. We kept that separation.

| Transformer | L2p50 | L2p20 |
| --- | ---: | ---: |
| Attention layers | 8 | 8 |
| Model width | 512 | 768 |
| MLPs | 8 of width 1,536 | 8 of width 3,072 |
| Targets per update across eight GPUs | 196,608 | 262,144 |
| Updates | 236 | 1,584 |
| Training positions | 46,399,488 | 415,236,096 |

The output projection is a large fraction of the work. For the first
**1,145 updates**, each GPU splits its 32,768 positions into four groups
of 8,192. Each group uses 4,096 output classes, including every distinct
target in that group. We combine the gradients for any class that
appears in more than one group. This split leaves attention unchanged.

For the next **425 updates** we use one set of 10,240 classes per GPU.
The last **14** use the full vocabulary. This
[training shortcut](../track_1_short/sampled_softmax.py#L54-L81)
ends when we freeze the averaged transformer.

The expensive passage comparisons enter at this point. We can afford
to collect them for a million training examples. Collecting them for
all 415 million positions would be a very different training budget.

## How strong is the best alternative?

Suppose GPT likes `coffee` and a passage lines up on `cup of`. How
much should we raise the logit for `coffee`? It matters whether
`warm` has one weak match or whether another passage matches the whole
order and strongly supports `tea`.

The [L2p50 scorer](L2P50_BLOG.md#learning-when-to-trust-a-match)
already knew a few things about the rest of the distribution, such as
the probability of the leading token. We wanted it to see **what
evidence the other likely words had**.

We freeze GPT and take 32,768 positions per GPU from each of training
shards 20, 22, 24 and 26. We kept those shards out of transformer
training. That's **1,048,576 positions** for the second fit.

First we use 65,536 of those positions to
[fit 27 coefficients](../track_1_short/l2p20/calibration.py). These
combine GPT's logits, corpus counts and interactions between them.
Five damped Newton steps suffice for this small fit. We apply the
result to every vocabulary entry. Call the resulting distribution
the *base probabilities*.

Next we train a small MLP to predict a logit change for each candidate.
A candidate has 256 features. Along with the retrieval evidence, it
gets to see what happened at [similar earlier positions](../track_1_short/l2p20/history.py)
in this document. For example, when GPT was in a similar state earlier,
what word actually came next? Did the model
[underestimate it](../track_1_short/l2p20/residuals.py)?
We can use those outcomes once the words are visible in the prefix.

Two summaries tell the MLP about the competition.

- For the **48 most probable words on the shortlist**, we take 16
  features, including passage alignment and word overlap. We compute
  the maximum and a [weighted mean](../track_1_short/l2p20/competition.py)
  of each feature. Weights are proportional to $p^{0.7}$, so a strong
  alternative still gets some say when one word dominates.
- For the **top 16** of those 48, we [learn a summary](../track_1_short/l2p20/pooling.py#L21-L72).
  We include the rank and probability of each word in its feature
  vector, project it from 256 to 96 dimensions and apply SiLU. We take
  the maximum and mean across words, then use the resulting 192 numbers
  to shift the first hidden layer for every candidate.

The candidate MLP has two hidden layers of width 192. Including the
learned summary, the network has **148,129 parameters**. We compute the
summary once per position and reuse it across all the candidates.

### Two different groups of 16

There's a subtle way to give the MLP the answer during training. We
want the true word to appear in the training sample whenever possible.
If we add it to the sample and *then* choose the strongest competitors
from that sample, the competitors tell us something about the label.
We can't do that at inference.

We start with a shortlist of 2,048 words and select the competitors
by base probability **before** we use the training label. Separately,
we [divide the shortlist into 16 groups](../track_1_short/l2p50/features.py#L324-L349)
of 128. We draw one word per group in proportion to its base probability.
If the target is on the shortlist, we keep it as its group's representative.

![During fitting the top 48 and top 16 words supply shared features. A separate sample of 16 representatives supplies the training objective. Only that sample can depend on the target.](figures/l2p20-competitors.svg)

*Figure 3. One group of 16 describes the competition. The other group of
16 saves work during training. A word can belong to both.*

During the fit, each representative stands in for its group's entire
probability mass. We cache these examples and train for 11 epochs with a
global batch of 4,096 positions. That's 2,816 AdamW updates. We average
weights every 64 updates over the last six epochs, then freeze the MLP.

Did learning about the other candidates help? On one frozen transformer
we refit the scorer with and without the learned summary, keeping the
32 fixed statistics. Adding the learned summary reduced loss by **0.00210**
on the first 524,288 validation positions. That's about the size of the
margin we were chasing. The [experiment history](L2P20_EVOLUTION_HISTORY.md#what-the-competitors-added)
separates that diagnostic from the full validation runs.

### What happens to a word outside the shortlist?

At validation we score **8,192 candidates** individually. To choose
them efficiently, we [divide the vocabulary into groups](../track_1_short/l2p20/shortlist.py)
and keep eight words from each of 1,024 groups. Recent words and
retrieved suggestions get priority for inclusion. We retain the original
base probabilities for computing the loss.

Suppose `coffee` starts with probability 0.10. If we raise its logit by
$\log 2$ and leave every other logit alone, the new total mass is
$0.90 + 0.20 = 1.10$. The new probability of `coffee` is
$0.20/1.10 \approx 0.182$. A word outside the shortlist that started
at 0.01 now has probability $0.01/1.10 \approx 0.0091$.

We use the same calculation for all 8,192 changes at once. Let $p_i$
be the base probability of word $i$, $d_i$ its logit change, $S$ the
shortlist and $y$ the correct word. Set $d_i=0$ outside $S$. The
[change in cross entropy](../track_1_short/l2p50/scorer.py#L69-L77) is

$$
\Delta L = \log\left(1 + \sum_{i \in S} p_i \left(e^{d_i}-1\right)\right) - d_y.
$$

The first term charges us for the probability mass we added. The second
rewards us for increasing the logit of the correct word. Even when $y$
is absent from the shortlist, the first term still counts. This gives
the exact full-vocabulary loss for the logits we changed.

## What took 49 seconds?

Here are the three lines to look for in the log for seed 743.

```text
step:1584/1584 train_time:44481ms step_avg:28.08ms
step:1584/1584 val_loss:2.1989386 train_time:48951ms step_avg:30.90ms
Elapsed from training start through validation loss: 133.1569s
```

At **44.481 seconds** GPT had finished its updates. We still had to
finish averaging, fit the correction, and wait for every GPU to have
its validation lookups and transfers ready. That brought the
[training timer](../train_gpt.py#L619-L725) to **48.951 seconds**.
Setup, compilation and warmup precede this timer.

Then we ran the frozen model on the validation set. Scoring 8,192 words
at each of 10,485,760 positions means **85.9 billion candidate scores**.
The validation forward pass, passage comparisons and loss reduction
took another **84.206 seconds** on this run.

If the goal were to get a validation result back as soon as possible,
we'd make a different choice. Our first confirmed recipe took 83.693
seconds to train, yet returned its loss about 13 seconds sooner than
the version we kept. The [history](L2P20_EVOLUTION_HISTORY.md#what-the-clocks-measure)
compares both times for all five versions.

To reproduce the result, follow the [setup instructions](L2P20_BEST_RECIPE.md#reproduce-the-measurement).
The machine had 1.5 TiB of host RAM. The resident index occupied
670.40 GiB and the shared tables another 612.28 GiB. With that environment
set up, run the three seeds together from the repository root.

```bash
INFGRAM_RECIPE=l2p20 TRACK2_EAGER=0 TRAIN_SEED=742,743,744 bash run.sh
```

Read `train_time` on the line containing `val_loss`. We measured loss at
the end of each run, so we don't know the first update that crossed 2.20.

## What the two checks establish

At `counter` we can prove that the proposed `coffee` comes from a different
position. We can make that decision using only words we've already seen.
We [test](../tests/test_l2p20.py#L575-L662) that changing the target
leaves the validation candidates and the inputs to the frozen MLP unchanged.

Those are local checks. Multiple copies of a document can still support
the same word. Some prefixes don't identify a unique occurrence to
exclude, and the count tables include overlapping text. The three seeds
tell us how much the result varied with initialization on this split.
To measure performance on unseen documents, we'd set those documents
aside before building the index and its tables, tune on a separate split
and run the frozen recipe once on the held-out text.
