"""Samplers: each call returns the blocks (rows, cols, scale) whose likelihood makes up one optimiser step.

rows/cols are slices or index tensors into the graph; `scale` makes the block sum unbiased for the full
train log-likelihood.
"""
import torch


class Exact:
    """All train dyads every step, in row chunks of `chunk_dyads` dyads (no approximation)."""

    def __init__(self, shape, chunk_dyads=16_000_000, **_):
        n_r, n_c = shape
        step = max(1, chunk_dyads // n_c)
        self.blocks = [(slice(i, min(i + step, n_r)), slice(None), 1.0) for i in range(0, n_r, step)]

    def __call__(self):
        return self.blocks

    def dyads_per_step(self, shape):
        return shape[0] * shape[1]


class RandomNode:
    """Uniform random subset of `frac` of the rows and of the cols; one unchunked block on the induced subgraph."""

    def __init__(self, shape, frac, device, seed=0, **_):
        self.n_r, self.n_c = shape
        self.b_r, self.b_c = max(1, round(frac * self.n_r)), max(1, round(frac * self.n_c))
        self.scale = (self.n_r * self.n_c) / (self.b_r * self.b_c)
        self.device = device
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def _pick(self, n, b):
        if b == n:
            return slice(None)
        return torch.randperm(n, generator=self.gen)[:b].sort().values.to(self.device)

    def __call__(self):
        return [(self._pick(self.n_r, self.b_r), self._pick(self.n_c, self.b_c), self.scale)]

    def dyads_per_step(self, shape):
        return self.b_r * self.b_c


def make(name, shape, device, **kw):
    if name == "exact":
        return Exact(shape, **kw)
    if name == "random_node":
        return RandomNode(shape, device=device, **kw)
    raise ValueError(name)
