"""Fused Track 2 residuals for eager graph capture and validation."""
import torch
import triton
import triton.language as tl


@triton.jit
def _blend(X, SCALE, DELTA, Y, N, STRIDE: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = idx // WIDTH
    valid = idx < N
    out = tl.full((BLOCK,), 0., tl.float32)
    for k in tl.static_range(len(X)):
        item = tl.load(X[k] + idx, valid, other=0.).to(tl.float32)
        if STRIDE[k] >= 0:
            s = tl.load(SCALE[k] + row * STRIDE[k], valid, other=0.).to(tl.float32)
            if DELTA is not None:
                group = (idx % WIDTH) // 64
                pos = (row * (len(X) - 1) + k - 1) * (WIDTH // 64) + group
                d = tl.load(DELTA + pos, valid, other=0.)
                s = (s + d).to(tl.bfloat16).to(tl.float32)
            item = (item * s).to(tl.bfloat16).to(tl.float32)
        out = (out + item).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + idx, out, valid)


def _strides(weights):
    # -1 passes through unchanged. A scalar uses zero, per-token gates
    # are often views into a wider matrix.
    return tuple(-1 if w is None else 0 if w.ndim == 0 else w.stride(-2) for w in weights)


def _blend_forward(xs, weights, delta):
    y = torch.empty_like(xs[0])
    count, width = y.numel(), y.size(-1)
    assert y.ndim == 3 and y.size(0) == 1 and width in (256, 512, 768)
    assert all(x.shape == y.shape and x.is_contiguous() and x.dtype == torch.bfloat16 for x in xs)
    strides = _strides(weights)
    assert all(w is None or (w.dtype == y.dtype and (w.ndim == 0 or w.shape == (*y.shape[:-1], 1))) for w in weights)
    assert all(w is None or w.ndim == 0 or w.stride(-2) > 0 for w in weights)
    if delta is not None:
        assert delta.dtype == y.dtype and all(w is not None and w.ndim > 0 for w in weights[1:])
        assert weights[0] is None and width % 64 == 0 and delta.is_contiguous()
        assert delta.shape == (*y.shape[:-1], len(xs) - 1, width // 64)
    # Contracting the multiply and add would skip an intermediate bf16 rounding.
    _blend[(triton.cdiv(count, 1024),)](xs, weights, delta, y, count, strides, width, 1024,
                                        enable_fp_fusion=False)
    return y


@triton.jit
def _blend_grad(DY, X, SCALE, DELTA, DX, DS, DD, N, STRIDE: tl.constexpr, WIDTH: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, WIDTH)
    idx = row[:, None] * WIDTH + col[None, :]
    valid = row < N
    grad = tl.load(DY + idx, valid[:, None], other=0.).to(tl.float32)
    for k in tl.static_range(len(X)):
        if STRIDE[k] >= 0:
            s = tl.load(SCALE[k] + row * STRIDE[k], valid, other=0.).to(tl.float32)
            item = tl.load(X[k] + idx, valid[:, None], other=0.).to(tl.float32)
            prod = grad * item
            if DELTA is not None:
                base = (row * (len(X) - 1) + k - 1) * (WIDTH // 64)
                d = tl.load(DELTA + base[:, None] + col[None, :] // 64, valid[:, None], other=0.)
                weight = (s[:, None] + d).to(tl.bfloat16).to(tl.float32)
                grouped = tl.reshape(prod.to(tl.bfloat16).to(tl.float32), (ROWS, WIDTH // 64, 64))
                dd = tl.sum(grouped, axis=2).to(tl.bfloat16)
                tl.store(DD + base[:, None] + tl.arange(0, WIDTH // 64)[None, :], dd, valid[:, None])
                dw = tl.sum(dd.to(tl.float32), axis=1)
            else:
                weight = s[:, None]
                # residual_fusion.scale uses fp32 products for scalar
                # gradients. Per-token products round before reduction.
                if STRIDE[k] == 0:
                    dw = tl.sum(prod, axis=1)
                else:
                    dw = tl.sum(prod.to(tl.bfloat16).to(tl.float32), axis=1)
            tl.store(DX[k] + idx, grad * weight, valid[:, None])
            tl.store(DS[k] + row, dw, valid)


class _Blend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, delta, *args):
        ctx.save_for_backward(delta, *args)
        n = len(args) // 2
        return _blend_forward(args[:n], args[n:], delta)

    @staticmethod
    def backward(ctx, dy):
        delta, *args = ctx.saved_tensors
        n = len(args) // 2
        xs, ws = tuple(args[:n]), tuple(args[n:])
        width = dy.size(-1)
        rows = dy.numel() // width
        dy = dy.contiguous()
        strides = _strides(ws)
        dx = tuple(torch.empty_like(dy) if w is not None else dy for w in ws)
        dw = tuple(None if w is None else dy.new_empty(rows, dtype=torch.float32 if w.ndim == 0 else w.dtype)
                   for w in ws)
        dd = torch.empty_like(delta) if delta is not None else None
        _blend_grad[(triton.cdiv(rows, 4),)](dy, xs, ws, delta, dx, dw, dd, rows, strides, width, 4,
                                             enable_fp_fusion=False)

        def reduce_weight(d, w):
            if w is None:
                return None
            return d.sum().to(w.dtype) if w.ndim == 0 else d.view_as(w)

        dw = (reduce_weight(d, w) for d, w in zip(dw, ws))
        return dd, *dx, *dw


def blend(*terms, delta=None):
    """Sum scaled residuals in one pass, rounding at the same places as eager bf16."""
    xs, weights = zip(*terms)
    if torch.is_grad_enabled():
        return _Blend.apply(delta, *xs, *weights)
    return _blend_forward(xs, weights, delta)
