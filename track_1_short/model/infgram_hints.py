"""Turn prefix-only infgram candidates into a residual at three depths.

The three locations and the use of confidence classes follow the idea in
https://github.com/KellerJordan/modded-nanogpt/pull/367. Here the classes
describe method-5 samples. At each site a learned gate also sees the current
hidden state.
"""
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from track_1_short.model.layers import norm
from track_1_short.perf.kernels.infgram_bias import (
    BIAS_ROWS, BIAS_SIZE, LOCAL, LOCAL_BASE, LOCAL_TOK, NEIGHBOR, NEIGHBOR_SCALE, NEIGHBOR_TOK,
    RECENT, RECENT_SCORE,
)
from track_1_short.perf.kernels.infgram_bins import NUM_CLASSES, infgram_class
from track_1_short.perf.kernels.infgram_mean import InfgramMean


class Hints(NamedTuple):
    local: Tensor     # [tokens, width] evidence from earlier in the same segment
    cells: Tensor     # [tokens] confidence class
    mean: Tensor      # [tokens, width] mean candidate embedding
    offset: Tensor    # [tokens, width] embedding of the confidence class
    gain: Tensor      # [tokens, 3] per-site multiplier of the candidate mean


def _initial_bias(frequencies: np.ndarray) -> Tensor:
    """Initialize the short run from the confidence bins and the index.

    Stronger matches and larger vote fractions should start with a larger
    logit correction. Give uncommon tokens more weight for the same
    evidence. All terms remain trainable.
    """
    bias = np.zeros(BIAS_SIZE, dtype=np.float32)
    votes = np.arange(1, 21)
    length = np.arange(NUM_CLASSES)[:, None] // 25
    primary = 7 + 0.85 * length + 1.6 * np.log(votes / 20)
    bias[:BIAS_ROWS] = primary.ravel()
    token = 0.75 * np.clip(-np.log(np.maximum(frequencies, 1e-10) * 1e4), -6.5, 5)
    bias[BIAS_ROWS:LOCAL] = token
    bias[NEIGHBOR_TOK:RECENT] = token

    # Decode the compact codes written by Neighbors::write. Represent a
    # range of sample sizes by one count, and invert the log-spaced vote
    # bins above 16. A primary vote already has its own correction.
    g = np.arange(NEIGHBOR_TOK - NEIGHBOR)
    size = np.array([2, 6, 16, 34, 68, 136, 272, 470])[g // 64 % 8]
    bucket = g // 512
    gap = np.where(bucket >= 24, 0, 1 + bucket % 3)
    length = np.where(bucket >= 24, bucket - 24, bucket // 3)
    v = g // 2 % 32
    votes = np.where(v < 16, v + 1, 17 * np.exp2((v - 16) / 3))
    shift = 8 + 0.55 * (length - gap) + 1.45 * np.log(np.minimum(1, votes / size))
    bias[NEIGHBOR:NEIGHBOR_TOK] = np.where(g % 2, 1, np.maximum(0, shift)) / NEIGHBOR_SCALE

    # Within-document repeats. Shorter distances, more occurrences and
    # rarer recent tokens get more weight.
    g = np.arange(LOCAL_TOK - LOCAL)
    local = 1.25 + np.minimum(g // 128, 5) * 0.85 - (g // 8 % 4) * 0.25 + 0.45 * (g // 32 % 4)
    bias[LOCAL:LOCAL_TOK] = 1.5 * np.where(g % 2, local * 0.45, local)
    g = np.arange(RECENT_SCORE - RECENT)
    recent = 2 - 0.25 * (g // 8 % 8) + 0.45 * (g // 64 % 6) + 0.21 * (7 - g // 384) - 0.1 * (g % 8)
    bias[RECENT:RECENT_SCORE] = np.maximum(recent, 0)
    return torch.from_numpy(bias * 0.7)


class InfgramHints(nn.Module):
    def __init__(self, width: int, vocab_size: int):
        super().__init__()
        assert vocab_size == 50304
        self.bias = nn.Parameter(torch.zeros(BIAS_SIZE))
        self.local_offset = nn.Parameter(torch.zeros(128, width))
        self.gain = nn.Parameter(torch.full((NUM_CLASSES, 3), 4.0))
        self.offset = nn.Parameter(torch.zeros(NUM_CLASSES, width))
        self.scale = nn.Parameter(torch.tensor([0.1, 8.0, 8.0]))
        self.gate = nn.Parameter(torch.zeros(3, width))

    @torch.no_grad()
    def initialize_bias(self, frequencies: np.ndarray):
        # Publish in place after warmup so captured graphs retain their pointers.
        self.bias.copy_(_initial_bias(frequencies))

    def eval_bias(self):
        """Correct the relative strengths of the four sources for the dense validation prior."""
        # The frequency term on a primary or neighboring continuation
        # duplicates evidence from the static conditional probabilities.
        bias = self.bias.clone()
        bias[BIAS_ROWS:LOCAL].mul_(0.65)
        bias[LOCAL:LOCAL_TOK].mul_(1.05)
        bias[LOCAL_TOK:NEIGHBOR].mul_(1.15)
        bias[NEIGHBOR:NEIGHBOR_TOK].mul_(0.94)
        bias[NEIGHBOR_TOK:RECENT].mul_(0.75)
        bias[RECENT:].mul_(1.20)
        return bias

    def forward(self, weight: Tensor, ids: Tensor) -> Hints:
        cells = infgram_class(ids)
        # The candidates read the current token table without adding another
        # gradient path into the tied input / output weights.
        mean = InfgramMean.apply(weight.detach(), ids).float()
        # A repeat in this segment is evidence about how to use a corpus
        # match. Encode its strength at the input only.
        length, count, distance = ids[:, LOCAL_BASE + 4:LOCAL_BASE + 7].unbind(1)
        age = (distance > 4).int() + (distance > 16).int() + (distance > 128).int()
        bucket = (length.clamp_max(7) * 4 + (count - 1).clamp(0, 3)) * 4 + age
        local = F.embedding(bucket, self.local_offset) * (length > 0)[:, None]
        return Hints(local, cells, mean, F.embedding(cells, self.offset), F.embedding(cells, self.gain))

    def inject(self, x: Tensor, hints: Hints, site: int) -> Tensor:
        # One gate per position. The input has shape [T, D] at site 0 and
        # [1, T, D] in the residual stream. No mixing across packed documents.
        state = norm(x.view_as(hints.mean)).float()
        gate = (state * self.gate[site]).sum(-1, keepdim=True)
        signal = hints.mean * hints.gain[:, site, None] + hints.offset
        if site == 0:
            signal = signal + hints.local
        addition = self.scale[site] * (1 + gate.tanh()) * signal
        return x + addition.to(x.dtype).view_as(x)
