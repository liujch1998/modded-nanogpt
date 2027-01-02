"""Keep one of eight compressed evaluation tables per GPU.

Training uses the full bigram and dense trigram tables. The eight additional
tables are read by the frozen transformer only. Their rows are indexed by
a pair of input tokens, so we can gather exactly the rows needed by each
rank after seeing the input batches. Targets never enter the exchange.
"""
import torch
import torch.distributed as dist
from torch import nn


def requested_rows(keys, inputs, gap, vocab):
    """Unique indices into a sorted table of token pairs.

    Include pairs spanning batch boundaries. They cost at most a few extra
    reads and are masked by IndexPrior.context when the batches are scored.
    """
    pairs = inputs[:-gap] * vocab + inputs[gap:]
    rows = torch.searchsorted(keys, pairs).clamp_max_(len(keys) - 1)
    selected = torch.zeros_like(keys, dtype=torch.bool)
    # A missing key marks row zero. The lookup still checks key equality.
    selected[torch.where(keys[rows] == pairs, rows, 0)] = True
    return selected.nonzero().flatten()


class PriorShards:
    """One source table per (context gap, prediction distance) pair."""

    def __init__(self, prior, rank, world_size, *, chunk=8192):
        gaps, distances, n, width = prior.extra.shape
        if world_size != gaps * distances:
            raise ValueError(f"Expected {gaps * distances} workers for the packed prior")
        assert prior.extra_keys.shape == (gaps, n)
        self.keys = prior.extra_keys
        self.owned = prior.extra.flatten(0, 1)[rank].clone()
        self.gap = rank // distances
        self.chunk = chunk
        # The validation forward runs outside the captured training graphs.
        # Release the full replica before allocating the validation features.
        prior.extra_keys = nn.Buffer(self.keys.new_full((gaps, 1), -1), persistent=False)
        prior.extra = nn.Buffer(self.owned.new_full((gaps, distances, 1, width), 0x77), persistent=False)
        # No training graph uses these two validation-only buffers.
        # Keep their storage intact while the scoring pass uses packed rows.
        self.placeholders = prior.extra_keys, prior.extra
        self.buffers = self.owned.new_empty((2, world_size, chunk, width))

    def reserve(self, prior, count):
        assert prior.extra_keys is self.placeholders[0] and prior.extra is self.placeholders[1]
        groups, distances, _, width = prior.extra.shape
        stop = torch.iinfo(torch.int64).max
        prior.extra_keys = nn.Buffer(self.keys.new_full((groups, count), stop), persistent=False)
        prior.extra = nn.Buffer(self.owned.new_empty((groups, distances, count, width)), persistent=False)

    def release(self, prior):
        prior.extra_keys, prior.extra = self.placeholders

    def warmup(self):
        # Establish the peer communicators on placeholders before the timed run.
        send, receive = self.buffers
        dist.all_to_all_single(receive, send.zero_())

    @torch.no_grad()
    def gather(self, prior, inputs):
        """Route each rank's row IDs to the owners and copy the replies in blocks."""
        device = self.owned.device
        tokens = torch.cat(inputs).to(device=device, dtype=torch.int64)
        requests = [requested_rows(keys, tokens, gap, prior.pairs.size(1))
                    for gap, keys in enumerate(self.keys, 1)]
        # Use the same number of collectives on all ranks. Padded keys
        # sort after every legal pair and can never match an input.
        size = torch.tensor(max(map(len, requests)), device=device)
        dist.all_reduce(size, op=dist.ReduceOp.MAX)
        block = self.chunk
        count = max(1, (size.item() + block - 1) // block) * block
        self.reserve(prior, count)
        send, receive = self.buffers
        ids = self.keys.new_zeros(count)
        for gap, (keys, requested) in enumerate(zip(self.keys, requests)):
            n = len(requested)
            prior.extra_keys[gap, :n].copy_(keys[requested])
            ids[:n].copy_(requested)
            gathered = self.keys.new_empty((len(send), count))
            dist.all_gather_into_tensor(gathered, ids[None])
            if gap == self.gap:
                mine = gathered
        target = prior.extra.flatten(0, 1)
        for start in range(0, count, block):
            sl = slice(start, start + block)
            torch.index_select(self.owned, 0, mine[:, sl].reshape(-1), out=send.flatten(0, 1))
            dist.all_to_all_single(receive, send)
            target[:, sl].copy_(receive)
