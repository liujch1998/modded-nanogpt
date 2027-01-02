"""Causal similarities to earlier residuals projected onto token embeddings."""

import torch
from torch.nn import functional as F


from track_1_short.l2p20.history import BLOCK, WINDOW


class Cache:
    """Compare candidate embeddings to the expected and observed words at similar earlier positions."""

    def __init__(self, table, words, cache):
        self.words = words
        self.doc, self.sim, _ = cache
        self.block, self.window = BLOCK, WINDOW
        x = table.float()
        # L2 normalization makes residual features comparable across words.
        d = x.size(1)
        x = F.normalize(x - x.mean(0), dim=-1)
        self.desc = x.bfloat16()
        self.dim = d
        # Stores errors shifted by W places, in the same layout as sim.
        self.val = torch.zeros(len(words) + self.window, 2 * d, device=x.device, dtype=torch.bfloat16)

    def update(self, lo, ids, logp):
        n, k = ids.shape
        top = 16
        conf, j = logp.topk(top, dim=1, sorted=False)
        pred = F.embedding(ids.gather(1, j).long(), self.desc)
        mass = conf.exp()
        prob = mass / mass.sum(1, keepdim=True).clamp_min(0.1).pow(0.43)
        expected = (prob[:, :, None] * pred).sum(1)
        # Input j+1 is used only by the next row or later. No actual
        # labels are read here, even when called on the fitting set.
        words = self.words[lo + 1 : lo + n + 1]
        if len(words) < n:
            words = F.pad(words, (0, 1))
        actual = F.embedding(words.long(), self.desc)
        prior = actual.float() - expected
        self.val[lo + self.window : lo + self.window + n] = torch.cat([prior, actual], 1).bfloat16()

    def weights(self, lo, n):
        b, w = self.block, self.window
        assert lo % b == 0 and n % b == 0
        device = self.words.device
        q = torch.arange(lo, lo + n, device=device).view(-1, b, 1)
        k = q[:, 0:1, :] + torch.arange(-w, b, device=device)
        distance = q - k
        active = (k >= 0) & (distance > 0) & (distance <= w) & (self.doc[q] == self.doc[k.clamp_min(0)])
        raw = self.sim[lo : lo + n].view(-1, b, w + b).float()
        score = raw.clamp(-0.2, 0.95)
        r = (1.0 + distance.clamp_min(0)).float().log()
        logits = torch.stack((-0.52 * r, score * 10.0 - 0.17 * r, score * 22.0 - 0.31 * r, score * 4.0 - r * 1.1))
        val = logits.masked_fill(~active.unsqueeze(0), -10000.0)
        weighted = torch.softmax(val, dim=-1)
        return torch.where(active.unsqueeze(0), weighted, 0.0).bfloat16()

    def score(self, start, ids):
        n, k = ids.shape
        b, w = self.block, self.window
        weights = self.weights(start, n)
        # Read only fully initialized rows. Future rows in the same slab
        # have exactly zero attention for every query before them.
        block = self.val[start : start + n + w].unfold(0, b + w, b).transpose(1, 2)
        q = torch.bmm(weights.transpose(0, 1).reshape(len(block), -1, w + b), block)
        q = q.view(len(block), 4, b, 2, self.dim).transpose(1, 2).reshape(n, 8, self.dim)
        norm = q.float().norm(dim=-1).clamp_min(0.05)[:, :, None]
        query = (q / norm).bfloat16()
        if k <= 128:
            v = F.embedding(ids.long(), self.desc)
            score = torch.bmm(query, v.transpose(1, 2))
        else:
            matrix = query.flatten(0, 1) @ self.desc.T
            score = matrix.view(n, 8, -1).gather(2, ids.long()[:, None, :].expand(n, 8, k))
        x = score.float().transpose(1, 2)
        return torch.cat([x * 6, x * norm.transpose(1, 2) * 10], dim=-1).bfloat16()
