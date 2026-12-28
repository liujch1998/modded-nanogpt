"""Turn prefix-only infgram candidates into a residual at three depths.

The three locations and the use of confidence classes follow the idea in
https://github.com/KellerJordan/modded-nanogpt/pull/367. Here the classes
describe method-5 samples. At each site a learned gate also sees the current
hidden state.
"""
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from track_1_short.model.layers import norm
from track_1_short.perf.kernels.infgram_bias import BIAS_SIZE, LOCAL_BASE
from track_1_short.perf.kernels.infgram_bins import NUM_CLASSES, infgram_class
from track_1_short.perf.kernels.infgram_mean import InfgramMean


class Hints(NamedTuple):
    local: Tensor     # [tokens, width] evidence from earlier in the same segment
    cells: Tensor     # [tokens] confidence class
    mean: Tensor      # [tokens, width] mean candidate embedding
    offset: Tensor    # [tokens, width] embedding of the confidence class
    gain: Tensor      # [tokens, 3] per-site multiplier of the candidate mean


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
