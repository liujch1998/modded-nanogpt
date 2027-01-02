# NanoGPT speedrun in under 1 second

**0.721 seconds on the training timer.** That was the median of five warm runs
on eight H100s. In 50 steps, our model trained on 6,553,600 tokens and reached
a median FineWeb validation loss of **3.27582**, just under the
[NanoGPT Track 1 target](../README.md#rules) of 3.28.

At every token position, our model can query a **100B-token index** for
suggestions about what comes next. We use the index during both training and
evaluation. It overlaps the FineWeb validation set, so these timings describe
the model paired with this corpus. They don't establish a held-out speedrun
record.

Here's a miniature version of what happens inside one training step.

```text
I ordered a cup of | coffee
```

GPT sees the tokens to the left of the bar. The lookup finds other occurrences
of the last few tokens and collects the words that followed them.
In the toy corpus below, even after we remove the row we're training on,
**15 votes go to `coffee` and 5 go to `tea`**. How do we turn those votes into
a better prediction?

## An n-gram model you can run by hand

An *n-gram* is a sequence of $n$ consecutive tokens. A trigram model uses two
tokens of context to predict a third. To predict what follows `cup of`, find
each occurrence, count the tokens that follow it, and divide by the number of
occurrences.

![Eight synthetic sentences aligned at the prediction boundary. Six rows contain “cup of” and four of those continue with “coffee”.](figures/track1-counts.svg)

*Figure 1. Blue marks the part of each row that matches the end of our input.
We made up these eight examples. Each word occupies one GPT-2 token, with
leading spaces hidden for readability.*

Rows A through F match `cup of`. Four continue with `coffee`, one with `tea`,
and one with `milk`. So the trigram estimate for `coffee` is $4/6$. Including
`a` leaves the estimate unchanged. Including `ordered` rules out row F and
raises it to $4/5$.

Add `I` and the estimate reaches $1/1$.
That looks like a perfect prediction until you notice which row is left.

### Avoid overfitting: Exclude the occurrence we're training on from the retrieval

Row A is the training example itself. If we always use the longest match,
an indexed training example can hand GPT its own label. The query contains
only past tokens, but the index knows what came next.

We want the most specific context that still gives us evidence **after**
removing that occurrence. That's where the minimum count of two comes from.
One match could be the training example itself. We need at least one other
occurrence to contribute a continuation.

Let $M_k$ be the set of indexed positions matching the last $k$ input tokens.
Choose the largest $k$ for which $|M_k| \geq 2$. Then use the positions in

$$
M_k \setminus M_{k+1}.
$$

In words, remove any occurrence that also matches one more token to the left.
There can be at most one such occurrence. If there were two, we would have
chosen a longer context. If we've already used the whole input, there is no
extra token to check and we take $M_{k+1}$ to be empty.

In Figure 1, the longest suffix that occurs at least twice is `ordered a cup of`.
Rows A through E match those four tokens. Only A also matches the preceding
`I`, so we exclude A. Rows B, C, and D supply `coffee`. Row E supplies `tea`.
We fill 20 slots by sampling evenly from these four occurrences. Each supplies
five votes, so **three quarters go to the correct token**.

![Row A drops out because it matches the extra word “I”. Each remaining row casts five votes, giving coffee 15 and tea 5.](figures/track1-votes.svg)

*Figure 2. Four eligible occurrences fill 20 slots. We ran this toy index through
the [Track 1 lookup](../track_1_short/infgram.cpp). Even changing row A's
continuation in the index from `coffee` to `milk` left the 15–5 split unchanged.*

We exclude an **occurrence**. Other rows can still vote for the same **token**.
The rule identifies the training occurrence whenever it matches strictly more
visible history than any other row. If we drop the first token, `I`, all five
rows tie on the full visible input. The lookup has no document ID to break
that tie, so the source can vote too. We observed this case on validation data.

<details>
<summary>Try the exclusion rule in plain Python</summary>

For this small corpus, we can count matching tokens from right to left in each
row. The second-largest count, including ties, gives us $k$. Keeping rows
with exactly that count implements the set difference above.

```python
from collections import Counter

corpus = """I ordered a cup of coffee
She ordered a cup of coffee
He ordered a cup of coffee
We ordered a cup of coffee
They ordered a cup of tea
She drank a cup of milk
He finished a bowl of soup
They split a loaf of bread""".splitlines()

def lookup(prefix, corpus):
    query = prefix.split()  # One word per token in this toy example
    matches = []
    for row in corpus:
        *history, token = row.split()
        length = 0
        for a, b in zip(reversed(query), reversed(history)):
            if a != b:
                break
            length += 1
        matches.append((length, token))
    k = sorted(length for length, _ in matches)[-2]
    return k, Counter(token for length, token in matches if length == k)

prefix = "I ordered a cup of"
length, counts = lookup(prefix, corpus)
assert length == 4 and counts == {"coffee": 3, "tea": 1}
# Four rows divide the 20 slots evenly in this example.
votes = {token: 5 * n for token, n in counts.items()}
assert votes == {"coffee": 15, "tea": 5}
changed = ["I ordered a cup of milk", *corpus[1:]]
assert lookup(prefix, changed) == lookup(prefix, corpus)
```

</details>

## Finding those rows in 100 billion tokens

The Python example scans every row for a single prediction. At training scale
we need a lookup for every position in a batch. We use a **suffix array**,
a sorted list of offsets into the corpus. Imagine writing down the rest of
the corpus starting at each offset, then sorting those strings by their bytes.
All strings with the same beginning end up next to one another. We only need
to store the offsets in that order.

The trick is that we're searching for a shared *ending*. We reverse the token
sequence in the index and read the query from newest token to oldest.
Our shared ending becomes a shared beginning.

```text
        continuation    start of the indexed sequence
A             coffee  | of cup a ordered I     …
B             coffee  | of cup a ordered She   …
C             coffee  | of cup a ordered He    …
D             coffee  | of cup a ordered We    …
E                tea  | of cup a ordered They  …
                        └─── shared ───┘
```

The five rows form a single range in the index, shown here in row-label order.
Extending the search by `I` identifies the row to exclude. For each remaining
offset, the token just **before** it in the reversed data is the token we
want **after** the match in reading order.

The [search code](../track_1_short/infgram.cpp) uses neighboring suffixes to
find the match length without scanning the corpus. It samples 20 evenly spaced
positions among the eligible occurrences. Even when the range contains
thousands of rows, we still read only twenty primary continuations.

That fixed shape is convenient for batching, but it hides how much evidence
we found. Even a single eligible occurrence fills all twenty slots. We pass
the eligible count to GPT so it can distinguish twenty agreeing examples
from twenty copies of one example.

## Giving GPT two ways to use a hint

Our approach builds in part on an idea I explored in my earlier post,
[Navigating the Ocean of LLM (Pre-)Training Data](https://liujch1998.github.io/2025/08/02/llm-data.html).
I called it *early fusion*. We turn the n-gram model's next-token distribution
into a vector and feed it to the transformer while it is still forming its
prediction. For this speedrun, we also give the retrieved IDs a direct path
to the output logits.

The lookup returns 20 token IDs at each position. To tell GPT how much evidence
lies behind those IDs, we compute three statistics.

| Statistic | In the coffee example | What it tells GPT |
|---|---:|---|
| Length of the matching context | 4 tokens | How specific was the match? |
| Eligible occurrences | 4 rows | How many examples were left after exclusion? |
| Votes for the most popular token | 15 of 20 | How strongly did the sample agree? |

We bucket these values into [200 confidence classes](../track_1_short/perf/kernels/infgram_bins.py)
using eight bins for length, five for occurrence count, and five for agreement.
Each class has its own learned parameters. Our choice of confidence classes and
three injection sites builds on
[Herman Brunborg's NanoGPT experiments](https://github.com/KellerJordan/modded-nanogpt/pull/367).

![The candidate mean enters GPT through gates at the input, before layer 7 and before final normalization. A second path adds sparse shifts to raw output logits.](figures/track1-hints.svg)

*Figure 3. Both paths use the same retrieved IDs. The blue path changes the hidden
state. The green path adjusts individual token scores before the softcap.*

### 1. Read the suggestions as embeddings

Let `E` be GPT's current token embedding table. Gather the 20 rows for our
suggestions and average them. With GPT-2 token IDs for the two continuations,
the result is

```python
coffee, tea = 6891, 8887  # GPT-2 IDs for " coffee" and " tea"
mean = 0.75 * E[coffee] + 0.25 * E[tea]
```

The result is a single 256-dimensional vector. It can affect the scores of
tokens that received no votes. For example, the model could use the evidence
for `coffee` and `tea` to raise the score of another drink such as `milk`.

A [fused kernel](../track_1_short/perf/kernels/infgram_mean.py) computes the
mean without materializing a `[tokens, 20, 256]` tensor. We detach this read so
the hint path contributes no extra gradient to the token table. The usual
embedding and output gradients still update it.

Here is the [residual addition](../track_1_short/model/infgram_hints.py) for one
position, written as PyTorch-style pseudocode. We compute `mean` and `cls` once
and reuse them at three depths.

```python
mean = E.detach()[votes].mean(dim=0)       # [256]
cls = confidence_bin(length, eligible_count, top_votes)

def inject(h, site):
    hint = gain[cls, site] * mean + offset[cls]
    if site == 0:
        hint = hint + local_match_embedding
    gate = 1 + tanh(dot(rms_norm(h), gate_weight[site]))
    return h + scale[site] * gate * hint
```

The confidence class summarizes the evidence in the index. The gate lets GPT
adjust how much of that evidence to use given its current hidden state. Every
gate starts at one and can move toward zero or two. We learn a separate gate
at the input embedding, before layer 7 (counting from zero), and just before
final normalization.

### 2. Give the suggested token a direct path to the logits

Suppose the index turns up a rare token in a surname. We already have its
vocabulary ID. We can raise its score directly, even while the output projection
is still learning to distinguish it from thousands of other tokens.

For a primary candidate $v$ with $m_v$ votes, we add two learned values to its raw
logit. The confidence class and vote count select one value. The token ID selects
the other.

$$
z'_v = z_v + B[\mathrm{class}, m_v] + b[v].
$$

We apply the shift **once per distinct ID**. The 15 votes for `coffee` select
the 15-vote entry. The five votes for `tea` select the 5-vote entry.

With only 25 Adam updates in the run, the starting values matter. We initialize
the table to favor more specific matches, stronger agreement, and rarer tokens.
The vote-dependent term starts at $1.12 \log(m_v/20)$. For our two candidates,
the difference in this term is

$$
1.12 \log(15/5) \approx 1.23.
$$

The votes alone give `coffee` a head start of 1.23 raw logit units over
`tea`. GPT's own scores, the token-specific biases, and the softcap also
affect the final probabilities. The model can assign `coffee` a probability
above or below 75%.

Three more sources can adjust scores. Each answers a question the primary sample
leaves open.

| Question | Evidence available to the model |
|---|---|
| What followed this phrase earlier in the current segment? | Up to four local continuations, plus match length, repeat count, and distance. These statistics also supply the input-only embedding in `inject`. |
| What if the best match missed a plausible alternative? | A wider search over up to 192 index entries, including shorter contexts, keeps up to 128 distinct IDs. It skips the occurrence excluded above. |
| Which names or technical terms has this document been using? | Up to 64 distinct uncommon tokens from the visible segment, with frequency, repetition, and age. |

Several sources can reinforce the same ID. The [sparse shift kernels](../track_1_short/perf/kernels/infgram_bias.py)
apply them before the usual logit softcap. GPT can still put probability on a token
that received no votes.

The same cross-entropy loss trains both paths. On row A, the next-token
loss pushes the `coffee` logit up. If `tea` is in the training softmax, the
loss pushes its logit down. Each additive shift gets the same gradient as its
raw logit. Over many examples, GPT learns when to trust the votes while the
search index stays fixed.

## What we kept from record #92

We started from [record #92, ANVIL2](../records/track_1_short/2026-08-30_ANVIL2/README.md).
It already uses n-grams. At `I ordered a cup of`, the record hashes `cup of`
and `a cup of` into a [learned embedding table](../track_1_short/ngram_table.py).
Those rows represent the **input**. Our model keeps them and also consults a
fixed index for possible **next tokens** such as `coffee` and `tea`.

We also kept the record's training loop and most of its layer layout. Here
are the main changes relative to #92.

| Component | Inherited from #92 | What we changed |
|---|---|---|
| Transformer | 11-layer layout, mixed-width attention heads, short and long windows | Reduced width from 768 to 256, heads from 6 to 2, and MLP width from 2,816 to 1,024 |
| N-grams | 84.6 million hashed bigram and trigram rows with sparse updates | Narrowed each row to 256 values and added the 100B-token lookup, gated hints, and sparse logit shifts |
| Training loss | Sampled softmax, multi-token prediction, logit softcap | Changed when the vocabulary expands, halved the auxiliary prediction weights, and turned off prefix prediction |
| Optimization | ANVIL for the main matrices, Adam for embeddings, averaging near the end of training | Kept the learning-rate schedule flat, tuned the embedding and hint learning rates, and shortened the averaging windows |
| GPU execution | FP8 kernels and CUDA graph capture of the training step | Added fused kernels for the candidate mean and sparse logit adjustments |

## Fitting pretraining into 50 steps

Record #92 trains for 1,194 steps and varies the batch size. Our model
processes 16,384 tokens per GPU at every step. On eight H100s, that's 131,072
tokens per step, or **6,553,600 tokens** over 50 steps.

We keep the record's progression from short to long attention windows. As
training proceeds, we also increase the number of columns computed by the
output projection.

| Steps | Maximum training segment | Short / long attention windows | Training softmax columns |
|---|---:|---:|---:|
| 1–13 | 896 | 128 / 384 | 10,240 |
| 14–28 | 2,048 | 384 / 896 | 10,240 |
| 29–36 | 2,560 | 640 / 1,408 | 14,336 |
| 37–46 | 2,560 | 640 / 1,408 | 24,576 |
| 47–50 | 2,560 | 768 / 1,664 | 50,304 |

One subtlety when implementing this in a packed trainer is **which history the
lookup may see**. The loader can take 3,072 tokens from a document and split them
into segments of 2,560 and 512. The lookup starts over at that split. Within a
segment it can use the whole visible prefix, even if a particular attention head
has a shorter window.

Another is the difference between the two kinds of sampling in this recipe.
The 20 retrieved IDs are evidence for one position. The
[sampled softmax](../track_1_short/sampled_softmax.py) chooses columns for an
entire rank's microbatch. It includes every target ID and fills the remaining
slots with negatives. A suggested ID outside those columns still contributes to
the embedding mean, but gets no direct logit shift on that step. We use the full
padded vocabulary for the last four steps and for validation.

The [optimizer](../track_1_short/training.py) retains the record's base
learning rates of 0.023 for ANVIL and 0.008 for Adam. Adam updates every
other step. We scale its base rate by $1.22 \times 2.15$ for the token
embeddings and output projection, and by $40\times$ for the hint biases.
The auxiliary losses for predicting two and three tokens ahead start at
weights 0.25 and 0.125. From step 29 onward only next-token prediction
remains.

In the last few steps, we [average weights](../track_1_short/tail_average.py)
over windows of 20 and 16 steps. The corresponding windows in record #92
span 298 and 250 steps, several times the length of our entire run.

## What the training timer measures

We report `train_time` from the final `val_loss` line printed by the
[trainer](../train_gpt.py). The timer starts after setup, compilation,
and warmup. It includes data loading, model updates, retrieval and transfers
for both splits, and final weight averaging. It stops before the validation
forward passes. The log reports rank 0's timer.

Our local reproduction of record #92 took **40.718 seconds** and reached
3.2761 validation loss. Our model has extra information at prediction time.
The table below compares three groups of [warm runs](EVOLUTION_HISTORY.md)
that use the same 100B index.

| Model | Steps | Runs with final loss ≤ 3.28 | Median training timer |
|---|---:|---:|---:|
| Width 512 | 92 | 10/10 | 3.605 s |
| Width 512 | 44 | 5/5 | 0.739 s |
| **Width 256** | **50** | **5/5** | **0.721 s** |

The 50-step model finished 18 ms ahead of the 44-step model on the median
training timer. The narrower network made room for six more updates.
The sampling budget and optimizer settings also varied, so these timings
compare complete recipes.

![Training timer and final loss for seven 50-step runs. All five warm pilots finished in under one second. The two fresh processes finished just over one second.](figures/track1-runs.svg)

*Figure 4. Each row represents one 50-step run. The dashed lines mark one
second on the training timer and the Track 1 target of 3.28. We measured loss
only at the end of training.*

The [five warm pilots](BEST_RECIPE.md#measured-results) shared a resident
index, compiled kernels, and CUDA graphs. Each seed started with fresh model
and optimizer state and recomputed its lookups. We used these pilots to choose
the recipe. All five finished below 3.28, with a median training timer of
**0.721 s** and a median loss of **3.27582**.

The subsecond result was specific to those warm runs. We repeated seeds 42 and
43 in fresh processes, sharing a single read-only prefix directory across the
eight ranks to reduce memory use. Their training timers were **1.135 s** and
**1.046 s**, respectively. Seed 42 finished just above target at 3.28029.
Seed 43 finished below it at 3.27344.

## Trying it yourself

The largest resource requirement is host memory. The reversed token file and
suffix array occupy **670.40 GiB** for 102,833,259,466 tokens. The accelerated
search uses another **673.59 GiB** of shared tables in `/dev/shm`. These cache
continuation IDs, shared prefix lengths, and the mapping between corpus
positions and the sorted offsets.

With a 3.06 GiB search directory per rank, budget roughly **1.34 TiB of host
RAM** for the index and its tables, plus headroom for the OS and buffers.
The [Track 1 instructions](BEST_RECIPE.md) cover the dependencies, index
layout, and launch command for our model.

A useful first test fits in a few lines of Python. Change the answer in row A
of the toy index to `milk` and leave everything else alone. If the lookup still
returns 15 votes for `coffee` and 5 for `tea`, you have verified something that
a correct prediction alone can't tell you. The other rows supplied the answer.
