"""Poisson latent distance model: k_ij ~ Poisson(λ_ij), log λ_ij = γ_i + δ_j − ‖z_i − w_j‖₂.

bipartite=False: one node set, log λ_ij = γ_i + γ_j − ‖z_i − z_j‖₂ (dyads i < j only; masking is the
graph's job). node_effects=False: a single global bias β replaces γ (and δ).
"""
import math

import torch
from torch import nn

EPS_SQ = 1e-12  # floor on the squared distance: keeps the gradient finite at z_i == w_j


class LDM(nn.Module):
    def __init__(self, n_rows, n_cols=None, dim=2, bipartite=True, node_effects=True, init_scale=None,
                 generator=None):
        super().__init__()
        self.bipartite, self.node_effects, self.dim = bipartite, node_effects, dim
        n_cols = n_rows if not bipartite else n_cols
        s = 1 / math.sqrt(dim) if init_scale is None else init_scale

        def p(*shape):
            return nn.Parameter(torch.randn(*shape, generator=generator) * s)

        self.z = p(n_rows, dim)
        self.w = p(n_cols, dim) if bipartite else None
        if node_effects:
            self.gamma = p(n_rows)
            self.delta = p(n_cols) if bipartite else None
        else:
            self.beta = p(1)

    def col_params(self):
        w = self.w if self.bipartite else self.z
        d = (self.delta if self.bipartite else self.gamma) if self.node_effects else None
        return w, d

    def eta(self, rows, cols=None):
        """log λ for the dense block rows × cols (index tensors; None = all)."""
        w, d = self.col_params()
        z = self.z if rows is None else self.z[rows]
        if cols is not None:
            w = w[cols]
        sq = (z[:, None, 0] - w[None, :, 0]) ** 2
        for a in range(1, self.dim):
            sq = sq + (z[:, None, a] - w[None, :, a]) ** 2
        dist = sq.clamp_min(EPS_SQ).sqrt()
        if not self.node_effects:
            return self.beta - dist
        g = self.gamma if rows is None else self.gamma[rows]
        dd = d if cols is None else d[cols]
        return g[:, None] + dd[None, :] - dist

    def eta_pairs(self, r, c):
        """log λ for the dyads (r[n], c[n])."""
        w, d = self.col_params()
        dist = ((self.z[r] - w[c]) ** 2).sum(-1).clamp_min(EPS_SQ).sqrt()
        if not self.node_effects:
            return self.beta - dist
        return self.gamma[r] + d[c] - dist

    @torch.no_grad()
    def positions(self):
        w, _ = self.col_params()
        return self.z.detach().cpu().numpy(), w.detach().cpu().numpy()
