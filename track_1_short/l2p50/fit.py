"""Exact gradients for the two-layer residual scorer at sampled candidates."""

import torch
import torch.nn.functional as F
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _head(
    X,
    LOGP,
    HIT,
    LAYER,
    BIAS,
    ROWS,
    DX,
    OUT,
    SCALE,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
):
    # Reuse the hidden activations for the output and the derivative.
    # Each example has K groups with unadjusted masses p. The gradient
    # of the change in loss is p exp(delta) / new_normalizer - hit.
    t = tl.program_id(0)
    row = t * R + tl.arange(0, R)
    col = tl.arange(0, BLOCK)
    j = tl.arange(0, K)
    example = tl.load(ROWS + row)
    offset = row[:, None, None] * K * D + j[None, :, None] * D + col[None, None, :]
    x = tl.load(X + offset, col[None, None, :] < D, other=0.0).to(tl.float32)
    w = tl.load(LAYER + col, col < D, other=0.0).to(tl.float32)
    sig = tl.sigmoid(x)
    act = x * sig
    raw = tl.sum(act * w[None, None, :], 2) + tl.load(BIAS).to(tl.float32)
    z = tl.maximum(-5.0, tl.minimum(10.0, raw))
    address = example[:, None] * K + j[None, :]
    p = tl.exp(tl.load(LOGP + address))
    hit = tl.load(HIT + address).to(tl.float32)
    q = p * tl.exp(z)
    denom = 1.0 + tl.sum(q - p, 1)
    g = tl.where((raw >= -5.0) & (raw <= 10.0), (q / denom[:, None] - hit) * SCALE, 0.0)
    h = g[:, :, None] * sig * (1.0 + x - act) * w[None, None, :]
    tl.store(DX + offset, h, col[None, None, :] < D)
    out = OUT + t * (D + 1)
    tl.store(out + col, tl.sum(tl.sum(g[:, :, None] * act, 1), 0), col < D)
    tl.store(out + D, tl.sum(tl.sum(g, 1), 0))


def grad_into(x, logp, hit, idx, params, buf, shapes, *, grain=1):
    width = params[0].shape[0]
    batch = len(idx)
    samples = x.size(1)
    data = x.index_select(0, idx).view(batch * samples, -1)
    w0, b0, w1, b1, w2, b2 = params
    dw0, db0, dw1, db1, dw2, db2 = buf.split(shapes)
    u = F.linear(data, w0, b0)
    a = F.silu(u)
    v = F.linear(a, w1, b1)
    dv = torch.empty_like(v)
    assert batch % grain == 0
    partial = logp.new_empty((batch // grain, width + 1))
    _head[(batch // grain,)](
        v,
        logp,
        hit,
        w2,
        b2,
        idx,
        dv,
        partial,
        1.0 / batch,
        samples,
        width,
        triton.next_power_of_2(width),
        grain,
        num_warps=4,
    )
    torch.sum(partial, dim=0, out=buf[-width - 1 :])
    torch.mm(dv.T, a, out_dtype=torch.float32, out=dw1.view_as(w1))
    torch.sum(dv, dim=0, dtype=torch.float32, out=db1)
    du = torch.ops.aten.silu_backward.default(dv @ w1, u)
    torch.mm(du.T, data, out_dtype=torch.float32, out=dw0.view_as(w0))
    torch.sum(du, dim=0, dtype=torch.float32, out=db0)


class FlatOptimizer:
    """One FP32 AdamW update for all layers, with BF16 forward and backward GEMMs."""

    def __init__(self, net, lr, betas=(0.9, 0.98), wd=0.025):
        self.z = tuple(net.parameters())
        assert len(self.z) == 6
        self.shapes = [p.numel() for p in self.z]
        self.param = torch.nn.Parameter(torch.cat([p.detach().flatten() for p in self.z]))
        self.opt = torch.optim.AdamW(
            [self.param], lr=lr, betas=betas, weight_decay=wd, capturable=True, fused=True
        )
        self.param.grad = torch.empty_like(self.param)
        self.grain = 4 if self.z[0].shape[0] <= 128 else 2

    def unpack(self, p):
        return tuple(v.view_as(t) for v, t in zip(p.split(self.shapes), self.z))

    @torch.no_grad()
    def step(self, x, v, pos, idx):
        w = self.unpack(self.param.bfloat16())
        grad_into(x, v, pos, idx, w, self.param.grad, self.shapes, grain=self.grain)
        dist.all_reduce(self.param.grad, op=dist.ReduceOp.AVG)
        self.opt.step()

    @torch.no_grad()
    def reset(self):
        for p, q in zip(self.z, self.unpack(self.param)):
            q.copy_(p)
        for t in self.opt.state[self.param].values():
            t.zero_()

    @torch.no_grad()
    def ship(self):
        for p, q in zip(self.z, self.unpack(self.param)):
            p.copy_(q)
