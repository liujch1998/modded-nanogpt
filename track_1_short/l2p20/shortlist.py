"""Select eight candidates per group of vocabulary buckets."""

import triton
import triton.language as tl


@triton.jit
def _rank(LOGP, IDS, RECENT, OUTP, OUTID, WEIGHT, P: tl.constexpr, K: tl.constexpr,
          G: tl.constexpr, B: tl.constexpr, L: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1) * B + tl.arange(0, B)
    slot = tl.arange(0, L)
    offsets = row * P + group[:, None] + slot[None, :] * G
    rank = tl.load(LOGP + offsets) + WEIGHT * tl.load(RECENT + offsets)
    # Map signed IEEE 754 values to monotonically increasing integers.
    # Pack the position into the low bits using 64-bit keys to preserve
    # every bit of the score. Break exact ties by the larger bucket ID.
    raw = rank.to(tl.int32, bitcast=True)
    key = raw ^ ((raw >> 31) & 0x7fffffff)
    encoded = key.to(tl.int64) * L + slot[None, :]
    if L <= 64:
        picked = tl.topk(encoded, 8, 1) & (L - 1)
        src = row * P + group[:, None] + picked * G
        dst = row * K + group[:, None] + tl.arange(0, 8)[None, :] * G
        tl.store(OUTP + dst, tl.load(LOGP + src))
        tl.store(OUTID + dst, tl.load(IDS + src))
    else:
        # The training shortlist has fewer groups, with 256 buckets
        # each. Eight reductions are cheaper than sorting such wide rows.
        for i in tl.static_range(8):
            best = tl.max(encoded, 1)
            picked = (best & (L - 1)).to(tl.int32)
            src = row * P + group + picked * G
            dst = row * K + group + i * G
            tl.store(OUTP + dst, tl.load(LOGP + src))
            tl.store(OUTID + dst, tl.load(IDS + src))
            encoded = tl.where(encoded == best[:, None], -(1 << 62), encoded)


def select_eight(logp, ids, count, recent, weight):
    n, buckets = logp.shape
    groups = count // 8
    block = 32
    size = buckets // groups
    assert groups % block == 0 and size * groups == buckets
    assert size >= 8 and size & (size - 1) == 0
    assert logp.is_contiguous() and ids.is_contiguous() and recent.is_contiguous()
    out = logp.new_empty((n, count))
    winners = ids.new_empty((n, count))
    _rank[(n, groups // block)](
        logp, ids, recent, out, winners, weight, buckets, count, groups, block, size,
        num_warps=1 if size <= 64 else 4,
    )
    return out, winners
