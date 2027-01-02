"""Static Track 2 prior, independent of the model, queries and labels."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from track_1_short.config import L2P20, L2P50
from track_1_short.sampled_softmax import ALL_CANDIDATE_COUNTS, candidate_groups

# Train with an additive log-ratio for the last token and the last two.
BIGRAM_SCALE = 0.7 / 16
TRIGRAM_SCALE = 0.5 / 16


# Entry d-1 scores a candidate d tokens after the conditioning token.
# The additional table backs off from two input tokens to one.
DISTANCES = 4
TRIGRAM_ROWS = 126976
# Two context spacings and four horizons share the same compressed
# output alphabet. Token y belongs to column y % EXTRA_WIDTH.
EXTRA_ROWS = 1 << 21
EXTRA_WIDTH = 2048
PRIOR_BYTES = DISTANCES * 50304 ** 2 + TRIGRAM_ROWS * (50304 + 8) + 2 * EXTRA_ROWS * (DISTANCES * (EXTRA_WIDTH // 2) + 8)


# All eight compressed tables use the same kernel. The input gap
# and target distance change the offsets, not the shape of the work.
@triton.jit(do_not_specialize=["D", "GAP"], do_not_specialize_on_alignment=["TOKENS"])
def _counts(TOKENS, COUNTS, LOOKUP, N, WIDTH: tl.constexpr, EOS: tl.constexpr, D, GAP,
            PAIRS: tl.constexpr, COLS: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = idx < N
    x = tl.load(TOKENS + idx + D, keep, other=0).to(tl.int32)
    x = tl.where(x == 65535, EOS, x)
    if LOOKUP is None:
        # Histograms for distances GAP through D. Even a single
        # vocabulary-square table needs 64-bit pointer arithmetic.
        for lag in tl.static_range(PAIRS):
            y = tl.load(TOKENS + idx + D - GAP - lag, keep, other=0).to(tl.int32)
            y = tl.where(y == 65535, EOS, y)
            offset = (x.to(tl.int64) + lag * WIDTH) * WIDTH + y
            tl.atomic_add(COUNTS + offset, 1, keep & (x <= EOS) & (y <= EOS), sem="relaxed")
    else:
        # Context (x, b) with b GAP tokens after x. Count the token
        # D positions after x, folding the continuation alphabet if needed.
        b = tl.load(TOKENS + idx + D - GAP, keep, other=0).to(tl.int32)
        y = tl.load(TOKENS + idx, keep, other=0).to(tl.int32)
        b, y = tl.where(b == 65535, EOS, b), tl.where(y == 65535, EOS, y)
        key = x.to(tl.int64) * WIDTH + b
        word = tl.load(LOOKUP + key // 32, keep & (x <= EOS) & (b <= EOS), other=0)
        bits = word.to(tl.uint32)
        flag = tl.full((BLOCK,), 1, tl.uint32) << (key.to(tl.int32) & 31)
        before = libdevice.popc((bits & (flag - 1)).to(tl.int32))
        row = tl.where((bits & flag) != 0, (word >> 32).to(tl.int32) + before, -1)
        offset = row.to(tl.int64) * COLS + y % COLS
        tl.atomic_add(COUNTS + offset, 1, keep & (row >= 0) & (y <= EOS), sem="relaxed")


def _chunks(tokens, rank, size, d, chunk, device):
    """Yield the current rank's token blocks with d earlier tokens. Consume or copy each on this stream."""
    first, end = len(tokens) * rank // size, len(tokens) * (rank + 1) // size
    # Reuse three staging slots. On each reuse the CPU waits only
    # for the upload, and the next upload waits for the previous count.
    main = torch.cuda.current_stream()
    copies = torch.cuda.Stream()
    slots = 3
    host = torch.empty((slots, min(chunk, end - first) + d), dtype=torch.uint16, pin_memory=True)
    data = torch.empty_like(host, device=device)
    loaded = [torch.cuda.Event() for _ in range(slots)]
    counted = [torch.cuda.Event() for _ in range(slots)]
    copies.wait_stream(main)
    workers = 2
    with ThreadPoolExecutor(workers) as readers:
        for i, start in enumerate(range(first, end, chunk)):
            slot = i % slots
            stop = min(start + chunk, end)
            ids = host[slot, :stop - start + d]
            buf = ids.numpy()
            loaded[slot].synchronize()
            skip = max(0, d - start)
            buf[:skip] = 65535
            src = tokens[max(0, start - d):stop]
            if len(src) < 1 << 20:
                buf[skip:] = src
            else:
                stride = (len(src) + workers - 1) // workers
                parts = [slice(j, j + stride) for j in range(0, len(src), stride)]
                jobs = [readers.submit(np.copyto, buf[skip:][part], src[part]) for part in parts]
                for job in jobs:
                    job.result()
            dev = data[slot, :len(buf)]
            with torch.cuda.stream(copies):
                copies.wait_event(counted[slot])
                dev.copy_(ids, non_blocking=True)
                loaded[slot].record(copies)
            main.wait_event(loaded[slot])
            yield dev
            counted[slot].record(main)


def _scan(tokens, counts, d, rank, size, eos, chunk, lookup=None, gap=1, cached=None):
    """Count in the reversed index. Include d continuations across each chunk and rank boundary."""
    rows, cols = counts.shape[-2:]
    if lookup is None:
        assert counts.shape == (d - gap + 1, cols, cols)
        width = cols
    else:
        width, lookup = lookup
        assert counts.shape == (rows, cols) and 0 < gap < d
    if cached is None:
        source = _chunks(tokens, rank, size, d, chunk, counts.device)
    else:
        source = (block[DISTANCES + 2 - d:] for block in cached)
    pairs = d - gap + 1 if lookup is None else 0
    for dev in source:
        n = len(dev) - d
        _counts[(triton.cdiv(n, 1024),)](dev, counts, lookup, n, width, eos, d, gap, pairs, cols, 1024)
    if size > 1:
        dist.all_reduce(counts)


def _row_totals(counts):
    # Bound the int32 -> int64 temporary to 1024 rows, including when
    # reducing the full 100B index with the CUDA graphs already resident.
    return torch.cat([block.sum(dim=1) for block in counts.split(1024)])


def _top_keys(counts, nrows):
    """Most frequent ordered pairs. Break ties by lower flat ID, even across chunks."""
    width = counts.size(1)
    # Packing the count and the complement of the key makes each score
    # unique. Keep just the local winners from each 1024-row block.
    best = []
    for i in range(0, width, 1024):
        hits = counts[i:i + 1024].view(-1)
        keys = torch.arange(i * width, i * width + len(hits), device=hits.device)
        scores = (hits.long() << 32) + (0xffffffff - keys)
        best.append(scores.topk(min(nrows, len(hits)), sorted=False).values)
    winners = torch.cat(best).topk(nrows).values
    return 0xffffffff - (winners & 0xffffffff)


def _discount(counts, out, totals, freq, n, rank, size, *, keys=None, bigram=None):
    """Discount each observed count by one, back off with 25 pseudocounts, and quantize log-ratios."""
    # Quantize disjoint row ranges and exchange the smaller int8 result.
    assert len(out) % size == 0
    block = len(out) // size
    part = slice(rank * block, (rank + 1) * block)
    local = torch.empty_like(out[part]) if size > 1 else out
    counts, totals = counts[part], totals[part]
    if keys is not None:
        keys = keys[part]
    for i in range(0, block, 1024):
        rows = slice(i, i + 1024)
        hits = counts[rows]
        if keys is None:
            base = freq.clamp_min(1).double() / n
        else:
            # Trigrams refine the discounted bigram for the second input token.
            last = keys[rows] % len(freq)
            base = (bigram[last].float() / 16).exp_() * freq.clamp_min(1).float() / n
        backoff = (hits > 0).sum(dim=1, keepdim=True).to(base.dtype) + 25
        shift = (backoff / (totals[rows, None].to(base.dtype) + 25)).log()
        lift = (hits - 1).clamp_min_(0).to(base.dtype) / (base * backoff)
        local[rows].copy_(((shift + lift.log1p_()) * 16).round_().clamp_(-127, 127))
    if size > 1:
        dist.all_gather_into_tensor(out, local)


def _bucket_base(pair, freq, n, width):
    """Fold a pair backoff distribution into the counting kernel's output buckets."""
    base = torch.empty((len(freq), width), device=pair.device, dtype=torch.float32)
    for block, dest in zip(pair.split(1024), base.split(1024)):
        p = (block.float() / 16).exp_() * freq.clamp_min(1).float() / n
        dest.copy_(F.pad(p, (0, -len(freq) % width)).view(len(block), -1, width).sum(1))
    return base


def _pack_lifts(counts, out, totals, base, keys, rank, size):
    """Store the low and high halves of the output alphabet in the two nibbles of a byte."""
    assert size * len(out) == len(keys)
    for i, dest in enumerate(out.split(1024)):
        first = rank * len(out) + i * 1024
        sl = slice(first, first + len(dest))
        hits = counts[sl]
        prob = base[keys[sl] % len(base)]
        # Discount one occurrence per observed bucket. A half count
        # in numerator and denominator shrinks poorly supported lifts.
        backoff = (hits > 0).sum(1, keepdim=True).float() + 25
        num = (hits - 1).clamp_min_(0) + prob * backoff + .5
        den = prob * (totals[sl, None].float() + 25) + .5
        lift = (num / den).log_()
        # Quantize in log space with a finer step near zero. The decoder
        # reconstructs sign(code) * code**2 / 16 from each four-bit value.
        units = (lift * 16).round_()
        code = ((units.abs().sqrt_() * units.sign()).round_().clamp_(-7, 8) + 7).byte()
        lo, hi = code.chunk(2, dim=1)
        dest.copy_(lo | (hi << 4))


def _mapping(keys, vocab):
    # Sorted, unique keys. Store a membership bitmap in the low word
    # and the first row of each group of 32 in the high word. This uses
    # ~603 MiB for a GPT-2 vocabulary in place of a 9.43 GiB dense map.
    ids = keys.long()
    group = ids >> 5
    starts = group != F.pad(group[:-1], (1, 0), value=-1)
    first = torch.arange(len(keys), device=keys.device) * starts
    words = (first << 32) + (1 << (ids & 31))
    table = torch.zeros(triton.cdiv(vocab * vocab, 32), device=keys.device, dtype=torch.int64)
    table.index_add_(0, group, words)
    return vocab, table


def _dense(tokens, keys, triples, totals, freq, pair, rank, size, eos, chunk, cached):
    counts = torch.zeros_like(triples, dtype=torch.int32)
    _scan(tokens, counts, 2, rank, size, eos, chunk, _mapping(keys, len(freq)), cached=cached)
    if not torch.equal(_row_totals(counts), totals):
        raise ValueError("Trigram totals disagree with the bigram counts")
    _discount(counts, triples, totals, freq, len(tokens), rank, size, keys=keys, bigram=pair)


def _compact(tokens, ids, tables, totals, freq, pairs, rank, size, eos, chunk, cached):
    """Two context spacings, each with four prediction horizons."""
    rows, width = ids.size(1), tables.size(-1) * 2
    # Build only the local slice while counting. Gather into the complete
    # table after freeing the counting buffer and the cached token shard.
    torch.cuda.empty_cache()
    assert rows % size == 0
    local = tables.new_empty(2, DISTANCES, rows // size, width // 2)
    counts = torch.empty((rows, width), device=ids.device, dtype=torch.int32)
    bases = [_bucket_base(p, freq, len(tokens), width) for p in pairs]
    torch.cuda.empty_cache()
    for gap, (keys, block, expected) in enumerate(zip(ids, local, totals), start=1):
        lookup = _mapping(keys, len(freq))
        for lead, (base, out) in enumerate(zip(bases, block), start=1):
            _scan(tokens, counts.zero_(), gap + lead, rank, size, eos, chunk, lookup, gap, cached)
            if not torch.equal(_row_totals(counts), expected):
                raise ValueError("Compressed context totals disagree with the pair counts")
            _pack_lifts(counts, out, expected, base, keys, rank, size)
    del lookup, counts, bases
    if cached is not None:
        cached.clear()
    tables.resize_(2, DISTANCES, rows, width // 2)
    if size == 1:
        tables.copy_(local)
    else:
        for out, part in zip(tables.flatten(0, 1), local.flatten(0, 1)):
            dist.all_gather_into_tensor(out, part)


def build_priors(tokens, pairs, keys, triples, rank=0, size=1, *, extra=None, eos=50256, chunk=64 << 20):
    """Count the external index independently of training and validation requests."""
    n, v = len(tokens), pairs.size(1)
    assert n and 0 <= eos < v and pairs.shape == (DISTANCES, v, v)
    assert triples.shape == (len(keys), v) and 0 < len(keys) <= v * v <= 2 ** 32
    # The same token shard feeds all the histograms. Keep it on device
    # if it fits beside the largest counting buffer and its workspace.
    k = extra[0].size(1) if extra else 0
    peak = max(2 * v * v, triples.numel()) * 4
    if extra:
        ids, tables = extra
        assert ids.shape == (2, k) and k <= v * v
        width = 2 * tables.size(-1)
        # One int32 histogram, local packed outputs for both gaps and
        # a float backoff distribution for each prediction horizon.
        packed = DISTANCES * k * width // size
        peak = max(peak, 4 * k * width + packed + 4 * DISTANCES * v * width)
    torch.cuda.empty_cache()
    first, end = n * rank // size, n * (rank + 1) // size
    padding = DISTANCES + 2
    shard = end - first + padding * triton.cdiv(end - first, chunk)
    free, _ = torch.cuda.mem_get_info(pairs.device)
    cached = None
    if free > 2 * shard + peak + (5 << 30):
        cached = [b.clone() for b in _chunks(tokens, rank, size, padding, chunk, pairs.device)]

    # Each histogram uses 32-bit cells. Its 64-bit total detects both
    # out-of-vocabulary tokens and any cell overflow.
    totals = []
    for start in range(0, DISTANCES, 2):
        counts = torch.zeros_like(pairs[start:start + 2], dtype=torch.int32)
        _scan(tokens, counts, start + 2, rank, size, eos, chunk, gap=start + 1, cached=cached)
        if start == 0:
            freq = _row_totals(counts[0])
            if freq.sum().item() != n:
                raise ValueError("Invalid token or overflowing pair count in GPT-2 index")
            selected = _top_keys(counts[0], max(len(keys), k))
            keys.copy_(selected[:len(keys)].sort().values)
            expected = counts[0].view(-1)[keys].long()
            if extra:
                ids[0].copy_(selected[:k].sort().values)
                ids[1].copy_(_top_keys(counts[1], k).sort().values)
                totals = [hist.view(-1)[rows].long() for hist, rows in zip(counts, ids)]
        for i in range(2):
            if start + i and not torch.equal(_row_totals(counts[i]), freq):
                raise ValueError("Invalid token or overflowing pair count in GPT-2 index")
            _discount(counts[i], pairs[start + i], freq, freq, n, rank, size)
        del counts
    torch.cuda.empty_cache()
    _dense(tokens, keys, triples, expected, freq, pairs[0], rank, size, eos, chunk, cached)
    if extra:
        _compact(tokens, ids, tables, totals, freq, pairs, rank, size, eos, chunk, cached)


def unigram_shifts(frequencies, tokens_per_rank, candidate_counts):
    """Bias for a full softmax and for each candidate budget, in vocabulary order."""
    base = np.clip(np.log(np.maximum(frequencies, 1e-8) * 50000), -6, 9) - 5
    shifts = [base]
    # The sampled vocabulary includes all distinct targets (about 3900
    # per 16,384 tokens) and a uniform sweep of the remaining IDs. Correct
    # for the different probabilities of being included as a negative.
    total = tokens_per_rank
    for p in candidate_counts:
        groups = candidate_groups(p)
        p //= groups
        tokens_per_rank = total // groups
        distinct = 3900 * (tokens_per_rank / 16384) ** .78
        q = np.clip((p - distinct) / (len(base) - distinct), 0.02, 0.999)
        inclusion = 1 - (1 - q) * np.exp(-frequencies * tokens_per_rank)
        shifts.append(base - np.log(inclusion))
    return np.asarray(shifts, dtype=np.float32)


@triton.jit
def _project_lifts(PAIRS, MATRIX, N, STRIDE: tl.constexpr, WIDTH: tl.constexpr,
                   LAGS: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    offset = (idx // WIDTH) * STRIDE + idx % WIDTH
    value = tl.full((BLOCK,), 0., tl.float32)
    for lag in tl.static_range(LAGS):
        x = tl.load(PAIRS + lag * STRIDE * STRIDE + offset, idx < N, other=0).to(tl.float32)
        pos = tl.maximum(x, 0.)
        value += pos * tl.sqrt(pos) + tl.minimum(x, 0.)
    tl.store(MATRIX + idx, value, idx < N)


def _association_rows(pairs):
    """Combine the four distances in float before the BF16 matrix products.

    Accept either a row slice or a column slice of the square pair tables.
    Keep negative associations linear while emphasizing positive ones.
    """
    lags, rows, width = pairs.shape
    stride = pairs.stride(1)
    assert lags == DISTANCES and pairs.stride() == (stride * stride, stride, 1)
    matrix = pairs.new_empty((rows, width), dtype=torch.bfloat16)
    _project_lifts[(triton.cdiv(matrix.numel(), 1024),)](
        pairs, matrix, matrix.numel(), stride, width, lags, 1024)
    return matrix


@triton.jit
def _project_trigrams(LIFTS, BASE, OUTPUT, N, V: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    lift = tl.load(LIFTS + j, j < N, other=0).to(tl.float32) / 16.
    freq = tl.load(BASE + j % V).to(tl.float32) + 5.
    row = tl.exp(1.5 * tl.log(tl.maximum(lift, .001))) + .21 * tl.minimum(0., lift)
    tl.store(OUTPUT + j, row * tl.exp(freq * .4), j < N)


class IndexPrior(nn.Module):
    def __init__(self, vocab_size, *, device, contexts=TRIGRAM_ROWS, extra_rows=0, extra_width=EXTRA_WIDTH, defer_extra=False):
        super().__init__()
        # These addresses are captured during warmup with empty statistics.
        # The model reset leaves them intact. No copies in checkpoints.
        v = vocab_size
        self.unigram = nn.Buffer(torch.zeros(1 + len(ALL_CANDIDATE_COUNTS), v, device=device), persistent=False)
        self.pairs = nn.Buffer(torch.zeros(DISTANCES, v, v, dtype=torch.int8, device=device), persistent=False)
        if L2P20:
            self.associations = nn.Buffer(torch.zeros(v, v, dtype=torch.int8, device=device), persistent=False)
        self.keys = nn.Buffer(torch.full((contexts,), -1, dtype=torch.int64, device=device), persistent=False)
        self.triples = nn.Buffer(torch.zeros(contexts, v, dtype=torch.int8, device=device), persistent=False)

        self.extra_keys = nn.Buffer(torch.full((2, extra_rows), -1, dtype=torch.int64, device=device), persistent=False)
        # These packed tables are used only by the uncaptured validation
        # forward. Warm it with one empty row and -1 keys. Grow the tables
        # after freeing the dense counts to stay below the HBM limit.
        assert extra_width > 0 and extra_width % 2 == 0
        rows = 1 if defer_extra and extra_rows else extra_rows
        init = torch.full((2, DISTANCES, rows, extra_width // 2), 0x77, dtype=torch.uint8, device=device)
        self.extra = nn.Buffer(init, persistent=False)

    def initialize_unigrams(self, frequencies, tokens_per_rank):
        shifts = unigram_shifts(frequencies, tokens_per_rank, ALL_CANDIDATE_COUNTS)
        self.unigram.copy_(torch.from_numpy(shifts))

    def load_priors(self, tokens, rank, size, storage, reused):
        if not reused:
            extra = (self.extra_keys, self.extra) if self.extra.numel() else None
            build_priors(tokens, self.pairs, self.keys, self.triples, rank, size, extra=extra)
            if storage is None:
                return
        else:
            self.extra.resize_(2, DISTANCES, self.extra_keys.size(1), self.extra.size(-1))
        # The node-local cache is published only after all writers finish.
        # Read or write just one slice per rank. On reuse, exchange
        # slices over NVLink to avoid reading the entire file eight times.
        start = 0
        host = torch.empty(min(64 << 20, len(storage)), dtype=torch.uint8, pin_memory=True)
        for table in (self.pairs, self.keys, self.triples, self.extra_keys, self.extra):
            data = table.view(torch.uint8).view(-1)
            share = reused and size > 1 and dist.is_initialized() and len(data) % size == 0
            lo, hi = len(data) * rank // size, len(data) * (rank + 1) // size
            if reused and not share:
                lo, hi = 0, len(data)
            for i in range(lo, hi, len(host)):
                j = min(i + len(host), hi)
                tmp = host[:j - i]
                part = storage[start + i:start + j]
                if reused:
                    tmp.numpy()[:] = part
                    data[i:j].copy_(tmp)
                else:
                    tmp.copy_(data[i:j])
                    part[:] = tmp.numpy()
            if share and len(data):
                dist.all_gather_into_tensor(data, data[lo:hi].clone())
            start += len(data)
        assert start == len(storage)

    @torch.no_grad()
    def project(self, random_rows, value_embeds=None, trigram_embeds=None):
        """Project directional associations onto the initial random token vectors.

        Use half the channels for common followers and half for common
        predecessors. Compute the local rows on each GPU, then center over
        the whole vocabulary, on the clock.
        """
        n, dim = random_rows.shape
        size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if size > 1 else 0
        assert n % size == 0 and dim % 2 == 0
        chunk = n // size
        part = slice(rank * chunk, (rank + 1) * chunk)
        noise = random_rows.bfloat16()
        eye = torch.eye(dim, device=noise.device)

        def gather(local):
            if size == 1:
                return local.float()
            full = local.new_empty(len(local) * size, dim)
            dist.all_gather_into_tensor(full, local)
            return full.float()

        def center(x):
            return F.normalize(x - x.mean(0))

        def whiten(x):
            # Regularized whitening of the small channel covariance.
            # Newton-Schulz uses only matrix multiplies on the GPU.
            gram = x.T @ x
            gram.add_(eye, alpha=.001 * n / dim)
            y, z = gram / gram.norm(), eye
            for _ in range(11):
                step = 1.5 * eye - .5 * (z @ y)
                y, z = y @ step, step @ z
            return F.normalize(x @ z)

        def project_direction(matrix, transpose):
            initial = gather(F.normalize((matrix @ noise).float()))
            x = center(initial)
            # Emphasize common patterns of followers and predecessors.
            x = center(gather(transpose @ x.bfloat16()))
            x = center(gather(matrix @ x.bfloat16()))
            return F.normalize(0.475 * initial + 0.525 * whiten(x))

        def aggregate(matrix, source):
            return whiten(center(gather(matrix @ source.bfloat16())))

        # Decode only the rows of each direction this rank projects.
        out = _association_rows(self.pairs[:, part])
        inc = _association_rows(self.pairs[:, :, part]).T
        # Each token pools representations of its neighbors. The two
        # directions play opposite roles, so a follower contributes its
        # incoming representation and a predecessor its outgoing one.
        forward = project_direction(out, inc)
        reverse = project_direction(inc, out)
        if trigram_embeds is not None:
            # A row describes the typical next tokens after a common pair.
            # Pool those tokens' incoming projections for the extra input.
            # Slice the rows over ranks just as in the token projection.
            assert len(self.triples) % size == 0
            block = len(self.triples) // size
            rows = self.triples[rank * block:(rank + 1) * block]
            lifted = torch.empty_like(rows, dtype=torch.bfloat16)
            _project_trigrams[(triton.cdiv(rows.numel(), 2048),)](
                rows, self.unigram[0], lifted, rows.numel(), n, 2048)
            chunk_rows = F.normalize((lifted @ reverse.bfloat16()).float())
            context = whiten(center(gather(chunk_rows.bfloat16())))
            trigram_embeds[:-1].copy_(context * 12.)
            trigram_embeds[-1].zero_()  # trigram_rows returns -1 for a missing key
        forward, reverse = aggregate(out, reverse), aggregate(inc, forward)
        if value_embeds is not None:
            # Give the two separate attention layers directional associations.
            for plane, direction in zip(value_embeds.view(-1, n, dim), (forward, reverse)):
                plane.copy_(direction * 4)
        left, right = forward[:, :dim // 2], reverse[:, dim // 2:]
        rows = center(torch.cat((left, right), dim=1))
        # Preserve the norm of the Track 2 initialization in the wider model.
        return rows * (0.065 * (256 if L2P50 else dim) ** .5)

    def context(self, inputs, eos=50256):
        """One row per prior, or -1 for a missing context. Run before splitting validation into slabs."""
        pos = torch.arange(len(inputs), device=inputs.device)
        age = pos - torch.where(inputs == eos, pos, 0).cummax(0).values
        lag = [torch.where(age >= d, F.pad(inputs, (d, 0))[:len(inputs)], -1) for d in range(1, DISTANCES)]
        dense = self.trigram_rows(inputs, eos)
        rows = [*lag, dense]
        if self.extra.numel():
            for gap, (prev, keys) in enumerate(zip(lag, self.extra_keys), start=1):
                recent = self._find_row(prev, inputs, keys, eos)
                # The dense trigram table already covers the most frequent
                # adjacent pairs at lead one. Use those pairs at other leads.
                rows.append(torch.where(dense >= 0, -1, recent) if gap == 1 else recent)
                for shift in range(1, DISTANCES):
                    older = F.pad(recent, (shift, 0))[:len(inputs)]
                    rows.append(torch.where(age >= gap + shift, older, -1))
        return tuple(rows)

    def trigram_rows(self, inputs, eos=50256):
        prev = F.pad(inputs[:-1], (1, 0), value=-1)
        return self._find_row(prev, inputs, self.keys, eos)

    def _find_row(self, prev, inputs, keys, eos):
        key = prev.long() * self.pairs.size(1) + inputs
        row = torch.searchsorted(keys, key).clamp_max_(len(keys) - 1)
        valid = (prev >= 0) & (inputs != eos) & (keys[row] == key)
        return torch.where(valid, row, -1).int()

    def args(self, inputs, sample=None):
        """Reorder the unigram row once, and gather the pair and triple shifts in the loss kernel."""
        rows = self.trigram_rows(inputs)
        if sample is None:
            return [inputs, self.unigram[0], self.pairs[0], rows, self.triples]
        p = sample.rows.size(0)
        unigram = self.unigram[1 + ALL_CANDIDATE_COUNTS.index(p)]
        # Reorder just once per batch. Eight vocabulary IDs now fit in
        # a single 16-byte load inside the sampled softmax.
        base = unigram.index_select(0, sample.candidates)
        return [inputs, base, self.pairs[0], rows, self.triples, sample.candidates.to(torch.uint16)]
