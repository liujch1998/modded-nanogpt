"""Calibrate each candidate using a learned summary of its competitors.

Competitors come from the base distribution before any label is sampled.
The same small set serves the whole row. Its retrieval features and scores
are projected once, then pooled across words and added to the first
hidden layer of the logit correction.
"""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

COUNT = 16
CHANNELS = 256
WIDTH = 96


@triton.jit
def _extract(X, SCORE, IX, OUT, K: tl.constexpr, L: tl.constexpr, P: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, L)
    d = tl.arange(0, C)
    sel = tl.load(IX + row * P + j)
    data = tl.load(X + (row * K + sel[:, None]) * C + (d[None, :] + C - 8) % C).to(tl.float32)
    lp = tl.maximum(-35.0, tl.load(SCORE + row * P + j).to(tl.float32))
    high = tl.max(lp, 0)
    other = tl.max(tl.where(j > 0, lp, -35.0), 0)
    # The last eight columns describe each competitor's base probability,
    # rank, and gap to the best alternative. The other columns describe
    # the evidence for that word in the prefix and earlier passages.
    a = tl.where(d[None, :] == 0, lp[:, None] * 0.24, data)
    a = tl.where(d[None, :] == 1, (lp - high)[:, None] * 0.4, a)
    a = tl.where(d[None, :] == 2, tl.exp(lp[:, None]) * 4.0, a)
    a = tl.where(d[None, :] == 3, (j[:, None] == 0) * 1.5, a)
    a = tl.where(d[None, :] == 4, tl.log(1.0 + j[:, None]) * 0.6, a)
    a = tl.where(d[None, :] == 5, (high - other) * 0.5, a)
    a = tl.where(d[None, :] == 6, high * 0.35, a)
    a = tl.where(d[None, :] == 7, tl.exp(lp[:, None] - high) * 2.0, a)
    tl.store(OUT + (row * L + j[:, None]) * C + (d[None, :] + C - 8) % C, a)


def extract(x, peers):
    _, scores, index = peers
    n, k, f = x.shape
    assert f == CHANNELS and x.is_contiguous()
    assert index.is_contiguous() and scores.is_contiguous() and scores.size(1) >= COUNT
    out = x.new_empty((n, COUNT, CHANNELS))
    _extract[(n,)](x, scores, index, out, k, COUNT, scores.size(1), CHANNELS, num_warps=4)
    return out


class Correction(nn.Module):
    def __init__(self, main, device):
        super().__init__()
        self.main = main
        self.project = nn.Linear(CHANNELS, WIDTH, device=device)
        self.join = nn.Linear(2 * WIDTH, main[0].out_features, bias=False, device=device)

    def forward(self, inputs, peers):
        # A validation slab contains up to 2**21 candidate words.
        # Reuse hidden activations once their gradients are unnecessary.
        reuse = not torch.is_grad_enabled()
        z = F.silu(self.project(peers), inplace=reuse)
        pooled = torch.cat((z.amax(dim=1), z.mean(dim=1)), dim=-1)
        hidden = self.main[0](inputs)
        shift = self.join(pooled)[:, None, :]
        hidden = hidden.add_(shift) if reuse else hidden + shift
        hidden = self.main[2](F.silu(hidden, inplace=reuse))
        return self.main[4](F.silu(hidden, inplace=reuse))


class Optimizer:
    """One FP32 parameter buffer and one gradient reduction per CUDA graph replay."""

    def __init__(self, net, lr):
        self.net = net
        self.param = nn.Parameter(torch.cat([p.detach().view(-1) for p in net.parameters()]))
        self.param.grad = torch.empty_like(self.param)
        self.adam = torch.optim.AdamW(
            [self.param],
            lr=lr,
            betas=(0.9, 0.98),
            weight_decay=0.025,
            capturable=True,
            fused=True,
        )
        # The network and optimizer use views of the same memory. A reset
        # can replace every value without moving any captured addresses.
        sizes = [p.numel() for p in net.parameters()]
        with torch.no_grad():
            for parameter, view in zip(net.parameters(), self.param.split(sizes)):
                parameter.set_(view.view_as(parameter))

    @torch.no_grad()
    def reset(self):
        for state in self.adam.state[self.param].values():
            state.zero_()

    @torch.enable_grad()
    def step(self, features, logp, hit, rows, peers):
        self.net.zero_grad(set_to_none=True)
        x = features.index_select(0, rows)
        context = peers.index_select(0, rows)
        mass = logp.index_select(0, rows).exp()
        y = hit.index_select(0, rows)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
            raw = self.net(x, context)
        delta = raw.squeeze(-1).float().clamp(-5.0, 10.0)
        loss = torch.log1p((mass * torch.expm1(delta)).sum(1)) - (delta * y).sum(1)
        loss.mean().backward()
        torch.cat([p.grad.view(-1) for p in self.net.parameters()], out=self.param.grad)
        dist.all_reduce(self.param.grad, op=dist.ReduceOp.AVG)
        self.adam.step()
