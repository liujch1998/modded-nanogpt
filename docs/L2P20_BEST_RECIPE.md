# Track L2p20

**3 of 3 runs reached a validation loss of 2.20 or less in 1,584 steps.** The median training time was
**48.951 s** on eight H100s. Mean loss was **2.1981893** over all 10,485,760 FineWeb validation
targets. Each seed used a fresh initialization and the same sequence of training batches.

| Seed | Validation loss | Training (s) | Through validation (s) |
| ---: | ---: | ---: | ---: |
| 742 | 2.1972911 | 49.438 | 133.6214 |
| 743 | 2.1989386 | 48.951 | 133.1569 |
| 744 | 2.1983383 | 48.950 | 133.1464 |
| **Median** | **2.1983383** | **48.951** | **133.1569** |

We measured validation loss only at the end of training. The timer follows
[Track L2p50](L2P50_BEST_RECIPE.md). It starts after setup, compilation and warmup and includes
seed-specific projections, transformer training, weight averaging, validation lookups and transfers,
and fitting the logit correction on training data. The last column also includes scoring the
validation set and reducing the loss. All seeds share one launch. The rank-zero log is `logs/caa32d54-b6e3-453b-9f78-8bd55eb745e3.txt`.

## Reproduce the measurement

Use the [Track 2 environment](TRACK2_BEST_RECIPE.md#environment). The local `data/fineweb10B/` directory
contained training shards 1 through 26 and validation shard 0. The host had 1.5 TiB of RAM, with 670.40 GiB of
resident index files and a 612.28 GiB shared-memory cache of index tables. The measured launch
reused that cache. The first launch builds it if needed.
The GPUs share a read-only copy of the indexed tokens, about 24 GiB per GPU. This uses PyTorch
symmetric memory and requires peer access between the eight local GPUs.

```bash
cd /data/jiacheng/modded-nanogpt
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export DATA_PATH="$PWD" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
export INFGRAM_EMB=1 INFGRAM_RECIPE=l2p20
export INFGRAM_INDEX=/data/jiacheng/v5_fineweb_100b_gpt2
export INFGRAM_METHOD_TRAIN=5 INFGRAM_METHOD_EVAL=5 INFGRAM_PREFETCH=1
unset INFGRAM_THREADS NUM_SCHEDULED_ITERATIONS TRACK2_GPU_LINKS
if [[ -z "${INFGRAM_LINK_CACHE:-}" ]]; then
    INFGRAM_LINK_CACHE="$(mktemp -d /dev/shm/nanogpt-l2p20.XXXXXXXX)" || exit 1
    export INFGRAM_LINK_CACHE
fi
printf 'Index cache %s\n' "$INFGRAM_LINK_CACHE"
TRACK2_EAGER=0 TRAIN_SEED=742,743,744 bash run.sh
```

To run one initialization, use `TRACK2_EAGER=0 TRAIN_SEED=742 bash run.sh`. Read `train_time` on
the final line containing `val_loss`. The last progress line before it omits the final averaging
and scoring-model fit. The shared cache remains allocated until its owner removes it.

## What changed from L2p50

An extended run of the [L2p50 recipe](L2P50_BEST_RECIPE.md) reached 2.3728702 at 1,024 steps
and 2.3051882 at 4,096 steps in separate launches with seed 701. Those runs took 17.431 s and
58.965 s of training respectively. We changed both the transformer and its retrieval features.

1. **Train a larger transformer.** The model has 8 attention layers and 8 MLPs at width 768, with
   MLP width 3,072. Starting on training shard 4, run 1,570 scheduled steps and 14 extension steps.
   Each step uses 262,144 targets across eight GPUs, for 415,236,096 transformer training targets.
   The training loss caps logits using `28 * sigmoid((logit + 5) / 8.5)`.
2. **Compare the text around each suffix.** For up to four suffix lengths, compare as many as
   96 tokens before the suffix with the observed prefix. Keep [sparse features](../track_1_short/l2p20/prefix.h)
   for 64 candidate words. Add evidence from longer-distance word associations and from similar
   hidden states at earlier positions in the document.
3. **Follow earlier matches across gaps.** Search up to 704 positions back. Each anchor supplies up
   to 32 passages. Compare the observed text with as many as 768 tokens in each passage using
   [alignment and word overlap](../track_1_short/l2p50/alignment.py). To rule out the current occurrence,
   look for a different word before the matched suffix or a disagreement within the first 64
   continuation tokens. A disagreement counts only if it precedes both prediction positions.
   For a shifted alignment, also check that the proposed word cannot be the original occurrence
   at the shifted location.
4. **Fit the correction on separate training shards.** Freeze the averaged transformer. Use
   32,768 positions per rank from each of shards 20, 22, 24 and 26, held out from transformer
   training. Fit [27 logit coefficients](../track_1_short/l2p20/calibration.py) on the first 8,192
   positions per rank and a [correction MLP](../track_1_short/l2p50/scorer.py) on all 1,048,576 positions.
   Train it for 11 epochs on 16 sampled candidates per position, with learning rate 0.0038
   and parameter averaging over the last 6 epochs. The learning rate drops to 16% for the last epoch.
5. **Compare each prediction with its competitors.** Select the 48 highest-scoring words on the
   shortlist before sampling. The correction sees both [summary statistics](../track_1_short/l2p20/competition.py)
   and a [learned summary](../track_1_short/l2p20/pooling.py) of the top 16. Each of those words contributes
   a 256-dimensional vector. Project it to 96 dimensions and pool by maximum and mean.
   Changing the training label can change the sample. It cannot change the comparison set.
6. **Score all validation tokens.** Use the frozen model and the visible prefix to choose 8,192
   candidates for the MLP. Keep every other class in the full-vocabulary softmax with its base logit.

The 100B index overlaps FineWeb validation. Excluding the occurrence being scored allows other
copies of the same text to contribute. These results describe the overlapping-index setting.
