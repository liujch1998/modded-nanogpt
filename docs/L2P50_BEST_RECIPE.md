# Track L2p50

**All six seeds reached validation loss below 2.50 in 236 steps.** Median training time was
**4.8495 s** on eight H100s. Mean loss was **2.49226** over the full 10,485,760 FineWeb
validation targets. Each seed started from a fresh initialization in one shared launch.

The training timer starts after index setup, compilation and warmup. It includes the
seed-specific projections, training, weight averaging, fitting the logit correction,
validation lookups and transfers, and synchronization. The last column also includes
the validation forward pass and loss reduction. Neither clock includes process startup.

| Seed | Validation loss | Training (s) | Through validation (s) |
| ---: | ---: | ---: | ---: |
| 641 | 2.4910126 | 5.055 | 9.6521 |
| 642 | 2.4920151 | 4.922 | 9.5219 |
| 643 | 2.4925184 | 4.802 | 9.3971 |
| 644 | 2.4930377 | 4.833 | 9.4277 |
| 645 | 2.4919469 | 4.711 | 9.3133 |
| 646 | 2.4930031 | 4.866 | 9.4679 |
| **Median** | **2.49226675** | **4.8495** | **9.4478** |

The six runs used the same training streams. We measured loss at the endpoint only.
The rank-zero log is `cf0a0f4c-11ea-4844-aa72-0e9ac53a990e.txt` in the archived
`s4/logs/` directory.

## Reproduce the run

Use the [Track 2 environment](TRACK2_BEST_RECIPE.md#environment) and its local
FineWeb shards. The run used the reversed GPT-2 100B index with 670.40 GiB resident
and a private 612.28 GiB shared-memory cache of index tables on a 1.5 TiB host.
Allow space for both, plus pinned buffers and the rest of the process. Reuse an
existing compatible `INFGRAM_LINK_CACHE` or create one on the first launch.
The trainer builds missing tables during setup.

```bash
cd /data/jiacheng/modded-nanogpt
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export DATA_PATH="$PWD" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
export INFGRAM_EMB=1 INFGRAM_RECIPE=l2p50
export INFGRAM_INDEX=/data/jiacheng/v5_fineweb_100b_gpt2
export INFGRAM_METHOD_TRAIN=5 INFGRAM_METHOD_EVAL=5 INFGRAM_PREFETCH=1
unset INFGRAM_THREADS NUM_SCHEDULED_ITERATIONS TRACK2_GPU_LINKS
if [[ -z "${INFGRAM_LINK_CACHE:-}" ]]; then
    INFGRAM_LINK_CACHE="$(mktemp -d /dev/shm/nanogpt-l2p50.XXXXXXXX)" || exit 1
    export INFGRAM_LINK_CACHE
fi
printf 'Index cache %s\n' "$INFGRAM_LINK_CACHE"
TRACK2_EAGER=0 TRAIN_SEED=641,642,643,644,645,646 bash run.sh
```

For one run, use `TRACK2_EAGER=0 TRAIN_SEED=641 bash run.sh`. Compare the
`train_time` on the **final line containing `val_loss`**. The earlier step-236
progress line precedes finalization and scorer fitting. The recorded launch reused
cached tables. The cache occupies shared memory until its owner removes it.

## What changed from Track 2

Extending the [Track 2 recipe](TRACK2_BEST_RECIPE.md) to 1,024 steps took 4.895 s
and reached 2.71072 on seed 601. The new recipe spends a similar training budget
on a larger model and a learned correction to its predictions.

1. **Train a wider transformer.** Use eight attention layers and eight MLPs at
   width 512 with MLP width 1,536. Initialize extra token features from the index
   statistics, including trigrams. Start on training shard 4 and run 232 scheduled
   steps plus four extension steps at 196,608 tokens each, for 46,399,488 targets.
   Early sampled softmax splits each rank's batch into three groups of 8,192
   tokens, each with 4,096 candidates.
2. **Collect more evidence per prefix.** Keep Track 2's index priors, local
   history and exclusion of the current occurrence. Gather continuation counts
   at up to four distinct suffix orders. Compare the text preceding each match
   with the recent input. Also revisit anchors up to 192 positions back in the
   document and compare up to 16 subsequent indexed tokens with the observed
   prefix. The [alignment kernels](../track_1_short/l2p50/alignment.py) reject
   shifted matches that could vote for the occurrence being scored.
3. **Fit a shared correction.** Freeze the averaged transformer. Use 32,768
   additional examples per rank from each of training shards 20, 22, 24 and 26,
   totaling 1,048,576 targets. A [small MLP](../track_1_short/l2p50/scorer.py)
   maps 192 features to a logit adjustment. For efficiency, fit on 16 sampled
   candidates per example for 10 epochs. This work runs on the training clock.
4. **Score the whole vocabulary.** At validation the MLP is frozen. Select 1,024
   candidates per prefix using the model scores and recent tokens, without the
   target. Apply the corrections to these candidates and retain the original
   probability mass of every other class in the normalizer.

The 100B index overlaps FineWeb validation. Excluding the occurrence being scored
still allows other copies of a passage to contribute. These measurements describe
this retrieval setting. They do not measure performance on a disjoint index.

## Recipe checkpoints

The [experiment history](L2P50_EVOLUTION_HISTORY.md) compares the runs below.
The [blog post](L2P50_BLOG.md) explains the lookup and correction with a worked example.

| Run | Steps | Seeds below 2.50 | Median training (s) | Change |
| --- | ---: | ---: | ---: | --- |
| s1 | 528 | 3/3 | 8.3470 | Context overlap and a learned logit correction |
| s2 | 482 | 6/6 | 7.8905 | Wider correction MLP and 16 sampled candidates per training example |
| s3 | 286 | 5/6 | 5.3740 | Segmented sampled softmax and indexed continuations across edits and gaps |
| s4 | 236 | 6/6 | 4.8495 | Longer anchor search, compact references and recent-token priority |

These are successive recipes with several changes at each step. The 286-step
version missed on seed 635 at 2.5007701. The selected 236-step version cleared
the target by at least 0.00696 on every confirmation seed.
