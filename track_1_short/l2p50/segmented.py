"""Use independent candidate sets in adjacent parts of each local L2p50 batch.

This reduces the output projection cost. Each segment includes all its actual
targets. Auxiliary multi-token prediction stops at a segment boundary. A
class can appear in more than one segment, so sum its gradients in float32.
"""

import torch
import triton
import triton.language as tl

from track_1_short.perf.kernels.cross_entropy import (
    SOFTCAP_A,
    SOFTCAP_B,
    SOFTCAP_C,
    _ce_backward_gemms,
    _ce_logit_gemm,
)
from track_1_short.perf.kernels.infgram_bias import shift_grad, shift_logits
from track_1_short.perf.kernels.sampled_cross_entropy import sampled_ce_fwd_bwd


@triton.jit
def _scatter_sum(SRC, POS, DST, D, V, P, G: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
    col = tl.program_id(0) * C + tl.arange(0, C)
    row = tl.program_id(1) * B + tl.arange(0, B)
    total = tl.full((B, C), 0.0, tl.float32)
    for i in tl.static_range(G):
        slot = tl.load(POS + i * V + col, col < V, other=-1)
        offset = (i * D + row[:, None]) * P + tl.maximum(0, slot)[None, :]
        total += tl.load(SRC + offset, (row < D)[:, None] & (slot >= 0)[None, :], other=0.0).to(tl.float32)
    tl.store(DST + row[:, None] * V + col[None, :], total, (row < D)[:, None] & (col < V)[None, :])


@torch.library.custom_op("nanogpt::segmented_densify", mutates_args={"dst"})
def segmented_densify(src: torch.Tensor, positions: torch.Tensor, dst: torch.Tensor) -> None:
    g, d, p = src.shape
    v = positions.shape[1]
    assert positions.shape == (g, v) and dst.shape == (d, v)
    assert src.is_contiguous() and positions.is_contiguous() and dst.is_contiguous()
    _scatter_sum[(triton.cdiv(v, 256), triton.cdiv(d, 32))](
        src, positions, dst, d, v, p, g, 32, 256, num_warps=4, num_stages=3
    )


class SegmentedCrossEntropy(torch.autograd.Function):
    """The same FP8 matrices, prior and bias gradient as the single-set sampled loss."""

    @staticmethod
    def forward(
        ctx,
        x,
        mtp_weights,
        target_pos,
        prefix_pos,
        prefix_weight,
        lm_head_weight,
        rows,
        rows_t,
        vocab_pos,
        x_s,
        w_s,
        grad_s,
        hint_ids,
        cells,
        bias,
        prior,
    ):
        segments = vocab_pos.shape[0]
        size = rows.shape[0] // segments
        n = len(x) // segments
        assert n * segments == len(x) and size * segments == len(rows)
        x_f8 = x.div(x_s).to(torch.float8_e4m3fn)
        dys, bias_grads, losses = [], [], []
        inputs, base, pairs, indices, triples, candidates = prior
        for i in range(segments):
            tokens = slice(i * n, (i + 1) * n)
            classes = slice(i * size, (i + 1) * size)
            logits = _ce_logit_gemm(x_f8[tokens], rows[classes].T, x_s, w_s)
            groups = shift_logits(logits, hint_ids[tokens], cells[tokens], bias, vocab_pos[i])
            loss = torch.empty(n, dtype=torch.float32, device=x.device)
            dy = torch.empty((n, size), dtype=torch.float8_e5m2, device=x.device)
            local = [inputs[tokens], base[classes], pairs, indices[tokens], triples, candidates[classes]]
            sampled_ce_fwd_bwd(
                logits.contiguous(),
                target_pos[tokens],
                mtp_weights.contiguous(),
                prefix_pos[tokens],
                prefix_weight.reshape(1).float().contiguous(),
                loss,
                dy,
                n,
                len(mtp_weights),
                SOFTCAP_A,
                SOFTCAP_B,
                SOFTCAP_C,
                grad_s,
                local,
            )
            bias_grads.append(shift_grad(dy, hint_ids[tokens], groups, vocab_pos[i], grad_s, bias.numel()))
            dys.append(dy)
            losses.append(loss)
        ctx.save_for_backward(x_f8, rows_t, vocab_pos, sum(bias_grads), *dys)
        ctx.scales = x_s, w_s, grad_s
        return torch.cat(losses)

    @staticmethod
    def backward(ctx, grad_output):
        x_f8, rows_t, positions, db, *dys = ctx.saved_tensors
        g, d = len(dys), x_f8.shape[1]
        xs, ws = x_f8.view(g, -1, d), rows_t.view(g, d, -1)
        grads = [_ce_backward_gemms(dys[i], ws[i], xs[i], *ctx.scales) for i in range(g)]
        dx = torch.cat([x for x, _ in grads])
        dw = dx.new_empty((d, positions.shape[1]))
        segmented_densify(torch.stack([w for _, w in grads]).contiguous(), positions, dw)
        return dx, None, None, None, None, dw, None, None, None, None, None, None, None, None, db, None
