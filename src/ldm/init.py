"""Initial layouts (T9). Every init reads train dyads only: val/test dyads are masked, never treated as zeros.

  random    N(0, 1)/√dim for positions and effects (the T8 init; nothing to do here)
  effects   random positions; γ, δ fitted to the train margins given those positions
  spectral  CA-style positions: top-2 SVD of the standardised Pearson residuals of the train dyads (masked dyads
            get residual 0, i.e. their expected value under independence), scaled by a line search on the train
            LL; then γ, δ fitted to the margins as in `effects`

The caller times `initialise` and adds that time to the training clock.
"""
import numpy as np
import torch

from src.ldm.model import EPS_SQ
from src.ldm.split import TRAIN


@torch.no_grad()
def _dist(z, w):
    sq = (z[:, None, 0] - w[None, :, 0]) ** 2 + (z[:, None, 1] - w[None, :, 1]) ** 2
    return sq.clamp_min(EPS_SQ).sqrt()


@torch.no_grad()
def _fit_effects(z, w, K, M, n_iter=3):
    """Alternating closed-form updates so that Σ_j m_ij λ_ij = Σ_j m_ij k_ij (rows) and likewise for cols."""
    R, C = (K * M).sum(1), (K * M).sum(0)
    E = torch.exp(-_dist(z, w)) * M
    g = torch.zeros(len(z), device=z.device)
    d = torch.zeros(len(w), device=z.device)
    for _ in range(n_iter):
        g = R.log() - (E * d.exp()[None, :]).sum(1).log()
        d = C.log() - (E * g.exp()[:, None]).sum(0).log()
    return g, d


@torch.no_grad()
def _train_ll(z, w, g, d, K, M):
    eta = g[:, None] + d[None, :] - _dist(z, w)
    return float(torch.where(M > 0, K * eta - eta.exp(), 0.0).sum().item())  # without −Σ log k! (constant)


@torch.no_grad()
def _spectral_positions(K, M, seed):
    R, C = (K * M).sum(1), (K * M).sum(0)
    r_rate, c_rate = R / M.sum(1), C / M.sum(0)
    mean_rate = (K * M).sum() / M.sum()
    E = r_rate[:, None] * c_rate[None, :] / mean_rate
    Z = M * (K - E) / E.sqrt()
    torch.manual_seed(seed)
    U, s, V = torch.svd_lowrank(Z, q=6, niter=4)
    del Z, E
    z, w = U[:, :2] * s[:2].sqrt(), V[:, :2] * s[:2].sqrt()
    rms = torch.cat([z, w]).pow(2).sum(1).mean().sqrt()
    return z / rms, w / rms  # unit rms radius; the scale is chosen by line search


@torch.no_grad()
def initialise(model, graph, kind, seed=0, scales=(0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 4)):
    """Overwrite model parameters in place. Returns a dict of diagnostics."""
    if kind == "random":
        return {}
    K = graph.K.float()
    M = (graph.S == TRAIN).float()
    info = {}
    if kind == "effects":
        z, w = model.z.data, model.w.data
    elif kind == "spectral":
        z0, w0 = _spectral_positions(K, M, seed)
        best = None
        for a in scales:
            g, d = _fit_effects(a * z0, a * w0, K, M)
            ll = _train_ll(a * z0, a * w0, g, d, K, M)
            info[f"train_ll_scale{a}"] = ll / float(M.sum().item())
            if np.isfinite(ll) and (best is None or ll > best[0]):
                best = (ll, a)
        info["scale"] = best[1]
        z, w = best[1] * z0, best[1] * w0
    else:
        raise ValueError(kind)
    g, d = _fit_effects(z, w, K, M)
    model.z.data.copy_(z)
    model.w.data.copy_(w)
    model.gamma.data.copy_(g)
    model.delta.data.copy_(d)
    del K, M
    return info
