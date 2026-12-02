"""Training loop: masked Poisson likelihood on train dyads only (val/test dyads never enter as zeros)."""
import time

import numpy as np
import pandas as pd
import torch

from src.ldm.eval import _chunks, evaluate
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


def fit(model, graph, sampler, lr, max_time, eval_every=10.0, conv_tol=1e-6, conv_window=100,
        check_convergence=True, max_steps=None, consts=None, log=print):
    """Adam on the sampler's blocks. Stops at convergence (exact LL only), max_time seconds of training, or max_steps.

    Training time is wall clock between torch.mps.synchronize() calls and excludes evaluation.
    Returns (curve DataFrame, info dict).
    """
    device = graph.K.device
    n_train, c_train = consts or train_constants(graph)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rows, t_train, step, calm, converged, prev = [], 0.0, 0, 0, False, None

    def record(train_ll):
        ev = evaluate(model, graph, "val")
        rows.append({"step": step, "train_time": t_train, "train_ll": train_ll, "val_ll": ev["ll"],
                     "val_auroc": ev["auroc"]})
        log(f"  step {step:6d}  t={t_train:8.1f}s  train_ll/dyad={train_ll:.6f}  val_ll={ev['ll']:.6f}  "
            f"val_auroc={ev['auroc']:.5f}")

    record(np.nan)
    next_eval = eval_every
    while True:
        sync(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        s = step_loss(model, graph, sampler(), n_train)
        opt.step()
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
            next_eval = t_train + eval_every
        if done:
            break
    return pd.DataFrame(rows), {"steps": step, "train_time": t_train, "converged": converged,
                                "final_train_ll": prev}
