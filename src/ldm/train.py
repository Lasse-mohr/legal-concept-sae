"""Training loop: masked Poisson likelihood on train dyads only (val/test dyads never enter as zeros)."""
import time

import numpy as np
import pandas as pd
import torch

from src.ldm.eval import _chunks, evaluate
from src.ldm.model import EPS_SQ
from src.ldm.split import TRAIN


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def train_constants(graph, chunk_dyads=16_000_000):
    """(number of train dyads, Σ_train log k!) — the constant turns Σ(k log λ − λ) into the full log-lik."""
    n, c = 0, 0.0
    for rs in _chunks(*graph.shape, chunk_dyads):
        m = graph.S[rs] == TRAIN
        k = graph.K[rs][m].float()
        n += int(m.sum().item())
        c += float(torch.lgamma(k + 1).cpu().numpy().astype(np.float64).sum())
    return n, c


def _block(graph, rows, cols):
    K, S = graph.K[rows], graph.S[rows]
    if cols is not None:
        K, S = K[:, cols], S[:, cols]
    return K, S


def _index_add(param, idx, grad):
    if param.grad is None:
        param.grad = torch.zeros_like(param)
    if idx is None:
        param.grad += grad
    else:
        param.grad.index_add_(0, idx, grad)


@torch.no_grad()
def step_loss_analytic(model, graph, blocks, n_train):
    """Same objective and gradient as `step_loss`, with the gradient written out by hand (bipartite, node effects,
    dim 2). dLL/dη = m (k − λ); dη/dz_i = −(z_i − w_j)/‖z_i − w_j‖ (0 where the distance floor is active)."""
    assert model.bipartite and model.node_effects and model.dim == 2
    parts = []
    for rows, cols, scale in blocks:
        rows = None if isinstance(rows, slice) and rows == slice(None) else rows
        cols = None if isinstance(cols, slice) and cols == slice(None) else cols
        K, S = _block(graph, slice(None) if rows is None else rows, cols)
        z = model.z if rows is None else model.z[rows]
        g = model.gamma if rows is None else model.gamma[rows]
        w = model.w if cols is None else model.w[cols]
        d = model.delta if cols is None else model.delta[cols]
        dx = z[:, None, 0] - w[None, :, 0]
        dy = z[:, None, 1] - w[None, :, 1]
        sq = dx * dx + dy * dy
        floor = sq < EPS_SQ
        dist = sq.clamp_min_(EPS_SQ).sqrt_()
        del sq
        eta = g[:, None] + d[None, :] - dist
        lam = eta.exp()
        m = S == TRAIN
        Kf = K.float()
        ll = torch.where(m, Kf * eta - lam, 0.0).sum(1)
        del eta
        r = torch.where(m, Kf - lam, 0.0)  # dLL/dη
        del lam, Kf, m
        c = -scale / n_train  # gradient of −(scale/n_train)·LL
        _index_add(model.gamma, rows, c * r.sum(1))
        _index_add(model.delta, cols, c * r.sum(0))
        q = torch.where(floor, 0.0, r / dist)
        del r, dist, floor
        qdx, qdy = q * dx, q * dy
        del q, dx, dy
        _index_add(model.z, rows, -c * torch.stack([qdx.sum(1), qdy.sum(1)], 1))
        _index_add(model.w, cols, c * torch.stack([qdx.sum(0), qdy.sum(0)], 1))
        parts.append((ll, scale))
    return sum(float(p.cpu().numpy().astype(np.float64).sum()) * s for p, s in parts)


def step_loss(model, graph, blocks, n_train):
    """Accumulate gradients of −LL/n_train over the blocks; returns the (scaled) Σ(k log λ − λ) as float64."""
    parts = []
    for rows, cols, scale in blocks:
        cols = None if isinstance(cols, slice) and cols == slice(None) else cols
        K, S = _block(graph, rows, cols)
        eta = model.eta(rows, cols)
        ll = torch.where(S == TRAIN, K.float() * eta - eta.exp(), 0.0).sum(1)
        (-(scale / n_train) * ll.sum()).backward()
        parts.append((ll.detach(), scale))
    return sum(float(p.cpu().numpy().astype(np.float64).sum()) * s for p, s in parts)


def lr_factor(decay):
    """Step-based lr multiplier: None = constant; {"half_steps": h, "floor": f} = 0.5^(step/h), floored at f."""
    if not decay:
        return None
    return lambda step: max(0.5 ** (step / decay["half_steps"]), decay["floor"])


def fit(model, graph, sampler, lr, max_time, eval_every=10.0, conv_tol=1e-6, conv_window=100,
        check_convergence=True, max_steps=None, consts=None, log=print, grad="autograd", decay=None, t_start=0.0):
    """Adam on the sampler's blocks. Stops at convergence (exact LL only), max_time seconds of training, or max_steps.

    Training time is wall clock between torch.mps.synchronize() calls and excludes evaluation. `t_start` (e.g. the
    init time) is added to the clock and counts toward max_time. eval_every=None: no val eval (e.g. a fit on all
    dyads); the curve then has the start and end rows with val_* = NaN. grad: "autograd" or "analytic" (same gradient).
    decay: see `lr_factor`. Returns (curve DataFrame, info dict).
    """
    device = graph.K.device
    n_train, c_train = consts or train_constants(graph)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    f = lr_factor(decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, f) if f else None
    loss_fn = {"autograd": step_loss, "analytic": step_loss_analytic}[grad]
    rows, t_train, step, calm, converged, prev = [], float(t_start), 0, 0, False, None

    def record(train_ll):
        ev = evaluate(model, graph, "val") if eval_every else {"ll": np.nan, "auroc": np.nan}
        rows.append({"step": step, "train_time": t_train, "train_ll": train_ll, "val_ll": ev["ll"],
                     "val_auroc": ev["auroc"]})
        log(f"  step {step:6d}  t={t_train:8.1f}s  train_ll/dyad={train_ll:.6f}  val_ll={ev['ll']:.6f}  "
            f"val_auroc={ev['auroc']:.5f}")

    record(np.nan)
    next_eval = t_train + (eval_every or np.inf)
    while True:
        sync(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        s = loss_fn(model, graph, sampler(), n_train)
        opt.step()
        if sched:
            sched.step()
        sync(device)
        t_train += time.perf_counter() - t0
        step += 1
        ll = (s - c_train) / n_train  # train log-lik per train dyad, at the parameters before this step
        if not np.isfinite(ll):
            raise FloatingPointError(f"non-finite train LL at step {step}")
        if check_convergence and prev is not None:
            calm = calm + 1 if abs(ll - prev) / abs(prev) < conv_tol else 0
            converged = calm >= conv_window
        prev = ll
        done = converged or t_train >= max_time or (max_steps is not None and step >= max_steps)
        if t_train >= next_eval or done:
            record(ll)
            next_eval = t_train + (eval_every or np.inf)
        if done:
            break
    return pd.DataFrame(rows), {"steps": step, "train_time": t_train, "converged": converged,
                                "final_train_ll": prev}
