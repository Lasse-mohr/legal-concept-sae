"""Fit a 2D Poisson LDM to the L19 doc × latent count graph (T8; default procedure from T9).

Default stage:
  fit        one fit with a named procedure from `src/ldm/procedures.py` (default: the T9 winner) for a fixed
             training budget -> fit/<name>.{parquet,pt}, fit/coords_<name>.parquet. `--all-dyads` trains on
             train + val + test (no held-out eval).
T8 stages (run by name; each resumable; finished runs are skipped):
  split      fixed 80/10/10 dyad split -> split.json
  reference  exact full-batch Adam: lr sweep on seed 0, then 3 seeds at the chosen lr -> reference.csv
  memprobe   peak driver memory of one unchunked random-node step per block fraction -> memprobe.csv
  baseline   random-node sampling, 3 seeds, up to 3x the reference time-to-band -> baseline.csv
  scaling    throughput on stratified doc subsamples, exact vs random-node -> scaling.csv
  figures    curves.png, scaling.png
Outputs go to results/fit_ldm/ and figures/fit_ldm/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch  # before scipy/matplotlib (MPS import-order issue seen in T6)
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ldm import samplers
from src.ldm.data import load_counts, stratified_docs, to_graph
from src.ldm.eval import evaluate
from src.ldm.data import Graph
from src.ldm.model import LDM
from src.ldm.procedures import CONFIGS, DEFAULT, DEFAULT_BUDGET, fit_procedure
from src.ldm.split import TRAIN, definition, split_labels
from src.ldm.train import fit, step_loss, sync, train_constants
from src.paths import figures_dir, results_dir

OUT = results_dir("fit_ldm")
CURVES = results_dir("fit_ldm", "curves")
MODELS = results_dir("fit_ldm", "models")
FIGS = figures_dir("fit_ldm")
LRS = [0.01, 0.03, 0.1]
SEEDS = [0, 1, 2]
LL_TOL, AUC_TOL = 0.005, 0.002
MEM_CAP = 48 * 2**30


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", nargs="+", default=["fit"],
                   help="fit, or T8's: split reference memprobe baseline scaling figures")
    p.add_argument("--procedure", default=DEFAULT, choices=list(CONFIGS), help="for stage fit")
    p.add_argument("--budget", type=float, default=DEFAULT_BUDGET, help="stage fit: training s, init included")
    p.add_argument("--seed", type=int, default=0, help="stage fit")
    p.add_argument("--all-dyads", action="store_true", help="stage fit: train on all dyads, no val eval")
    p.add_argument("--tag", default="full")
    p.add_argument("--max-time", type=float, default=1800.0, help="cap on training seconds per reference run")
    p.add_argument("--eval-every", type=float, default=10.0)
    p.add_argument("--smoke", type=float, default=0, help="if > 0: one exact run of this many seconds, no outputs")
    return p.parse_args()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load(a, dev):
    docs, lat, K = load_counts(a.tag)
    S = split_labels(*K.shape, seed=0)
    for axis, name in ((1, "doc"), (0, "latent")):
        n_train_links = ((K > 0) & (S == TRAIN)).sum(axis)
        assert n_train_links.min() >= 1, f"some {name} has no train link"
    log(f"graph {K.shape}, {int((K > 0).sum()):,} links, {K.size:,} dyads")
    return docs, lat, K, S, to_graph(K, S, dev)


def new_model(shape, seed, dev):
    return LDM(*shape, generator=torch.Generator().manual_seed(seed)).to(dev)


# ---------------------------------------------------------------- band / time-to-band
def mean_curve(curves):
    grid = np.unique(np.concatenate([c.train_time.values for c in curves]))
    ll = np.mean([np.interp(grid, c.train_time, c.val_ll) for c in curves], 0)
    auc = np.mean([np.interp(grid, c.train_time, c.val_auroc) for c in curves], 0)
    return pd.DataFrame({"train_time": grid, "val_ll": ll, "val_auroc": auc})


def in_band(c, target):
    return (c.val_ll.values >= target["val_ll"] - LL_TOL * abs(target["val_ll"])) & \
           (c.val_auroc.values >= target["val_auroc"] - AUC_TOL)


def time_to_band(c, target):
    """First logged time from which the curve enters the band and stays in it (None if it ends outside)."""
    ok = in_band(c, target)
    if not ok[-1]:
        return None
    first_bad_from_end = np.flatnonzero(~ok)
    i = 0 if len(first_bad_from_end) == 0 else first_bad_from_end[-1] + 1
    return float(c.train_time.values[i])


def read_target():
    return json.loads((OUT / "reference_summary.json").read_text())


def coords_frame(model, docs, lat):
    """(node_type, id, x, y) with T6's node ids (doc id string, latent number as string) and node order."""
    z, w = model.positions()
    return pd.concat([pd.DataFrame({"node_type": "doc", "id": docs.id.values, "x": z[:, 0], "y": z[:, 1]}),
                      pd.DataFrame({"node_type": "latent", "id": lat.latent.astype(str).values,
                                    "x": w[:, 0], "y": w[:, 1]})], ignore_index=True)


def fit_named(graph, docs, lat, procedure, seed, budget, all_dyads, eval_every=10.0, consts=None):
    """Fit `procedure` (see src/ldm/procedures.py). all_dyads: every dyad counts as train (no val eval).
    Returns (model, curve, info, coords)."""
    if all_dyads:
        graph = Graph(graph.K, torch.zeros_like(graph.S), graph.bipartite)
        consts, eval_every = None, None
    consts = consts or train_constants(graph)
    model = new_model(graph.shape, seed, graph.K.device)
    log(f"fit {procedure} seed={seed} budget={budget:.0f}s all_dyads={all_dyads}: {CONFIGS[procedure]}")
    curve, info = fit_procedure(model, graph, CONFIGS[procedure], seed, budget, eval_every, consts=consts, log=log)
    info.update({"procedure": procedure, "config": CONFIGS[procedure], "seed": seed, "budget": budget,
                 "all_dyads": all_dyads, "n_train_dyads": consts[0]})
    return model, curve, info, coords_frame(model, docs, lat)


# ---------------------------------------------------------------- stages
def stage_fit(a, graph, consts, docs, lat):
    out = results_dir("fit_ldm", "fit")
    name = f"{a.procedure}{'_all' if a.all_dyads else ''}_s{a.seed}"
    model, curve, info, coords = fit_named(graph, docs, lat, a.procedure, a.seed, a.budget, a.all_dyads,
                                           a.eval_every, consts)
    curve.to_parquet(out / f"{name}.parquet")
    torch.save(model.state_dict(), out / f"{name}.pt")
    (out / f"{name}.json").write_text(json.dumps(info, default=str, indent=2))
    coords.to_parquet(out / f"coords_{name}.parquet", index=False)
    log(f"fit {name}: {info}")


def stage_split(a, K, S):
    links = K > 0
    d = definition(0)
    d.update({"shape": list(K.shape), "n_dyads": int(K.size)})
    for code, name in ((0, "train"), (1, "val"), (2, "test")):
        m = S == code
        d[name] = {"dyads": int(m.sum()), "links": int((links & m).sum()), "frac": float(m.mean())}
    tr = links & (S == TRAIN)
    d["min_train_links_per_doc"] = int(tr.sum(1).min())
    d["min_train_links_per_latent"] = int(tr.sum(0).min())
    (OUT / "split.json").write_text(json.dumps(d, indent=2))
    log(f"split: {json.dumps({k: d[k] for k in ('train', 'val', 'test')})}")


def run_one(name, graph, consts, sampler, lr, seed, max_time, a, check_convergence=True):
    cpath, mpath = CURVES / f"{name}.parquet", MODELS / f"{name}.pt"
    model = new_model(graph.shape, seed, graph.K.device)
    if cpath.exists() and mpath.exists():
        log(f"{name}: done earlier, loading")
        model.load_state_dict(torch.load(mpath))
        return model, pd.read_parquet(cpath), json.loads((MODELS / f"{name}.json").read_text())
    log(f"{name}: lr={lr} seed={seed} max_time={max_time:.0f}s")
    curve, info = fit(model, graph, sampler, lr, max_time, a.eval_every, check_convergence=check_convergence,
                      consts=consts, log=log)
    curve.to_parquet(cpath)
    torch.save(model.state_dict(), mpath)
    (MODELS / f"{name}.json").write_text(json.dumps(info))
    log(f"{name}: {info}")
    return model, curve, info


def stage_reference(a, graph, consts, docs, lat):
    dev = graph.K.device
    exact = samplers.make("exact", graph.shape, dev)
    sweep = []
    for lr in LRS:
        _, curve, info = run_one(f"reference_lr{lr}_s0", graph, consts, exact, lr, 0, a.max_time, a)
        sweep.append({"lr": lr, "seed": 0, **info, "val_ll": curve.val_ll.iloc[-1], "val_auroc": curve.val_auroc.iloc[-1]})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(OUT / "lr_sweep.csv", index=False)
    lr = float(sweep.loc[sweep.val_ll.idxmax(), "lr"])
    log(f"lr sweep:\n{sweep.to_string(index=False)}\nchosen lr = {lr}")
    rows, curves = [], []
    for seed in SEEDS:
        model, curve, info = run_one(f"reference_lr{lr}_s{seed}", graph, consts, exact, lr, seed, a.max_time, a)
        te = evaluate(model, graph, "test")
        rows.append({"seed": seed, "lr": lr, **info, "val_ll": curve.val_ll.iloc[-1],
                     "val_auroc": curve.val_auroc.iloc[-1], "test_ll": te["ll"], "test_auroc": te["auroc"]})
        curves.append(curve)
        if seed == 0:
            z, w = model.positions()
            pd.concat([pd.DataFrame({"node_type": "doc", "id": docs.doc_idx.values, "x": z[:, 0], "y": z[:, 1]}),
                       pd.DataFrame({"node_type": "latent", "id": lat.latent.values, "x": w[:, 0], "y": w[:, 1]})]
                      ).to_parquet(OUT / "coords_reference.parquet", index=False)
    ref = pd.DataFrame(rows)
    ref.to_csv(OUT / "reference.csv", index=False)
    target = {"val_ll": float(ref.val_ll.mean()), "val_auroc": float(ref.val_auroc.mean())}
    mc = mean_curve(curves)
    mc.to_parquet(CURVES / "reference_mean.parquet")
    summary = {"lr": lr, **target, "val_ll_sd": float(ref.val_ll.std()), "val_auroc_sd": float(ref.val_auroc.std()),
               "val_ll_range": float(ref.val_ll.max() - ref.val_ll.min()),
               "band": {"val_ll_min": target["val_ll"] - LL_TOL * abs(target["val_ll"]),
                        "val_auroc_min": target["val_auroc"] - AUC_TOL},
               "time_to_band": time_to_band(mc, target),
               "time_to_band_per_seed": [time_to_band(c, target) for c in curves],
               "test_ll": float(ref.test_ll.mean()), "test_auroc": float(ref.test_auroc.mean()),
               "all_converged": bool(ref.converged.all())}
    (OUT / "reference_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"reference:\n{ref.to_string(index=False)}\n{json.dumps(summary, indent=2)}")


def probe_memory(graph, frac, dev):
    model = new_model(graph.shape, 0, dev)
    sampler = samplers.make("random_node", graph.shape, dev, frac=frac, seed=0)
    (rows, cols, scale), = sampler()
    cols = None if isinstance(cols, slice) else cols
    torch.mps.empty_cache()
    sync(dev)
    base = torch.mps.driver_allocated_memory()
    K, S = graph.K[rows], graph.S[rows]
    if cols is not None:
        K, S = K[:, cols], S[:, cols]
    eta = model.eta(rows, cols)
    ll = torch.where(S == TRAIN, K.float() * eta - eta.exp(), 0.0).sum(1)
    sync(dev)
    m_fwd = torch.mps.driver_allocated_memory()
    (-ll.sum()).backward()
    sync(dev)
    m_bwd = torch.mps.driver_allocated_memory()
    del K, S, eta, ll, model
    torch.mps.empty_cache()
    return {"frac": frac, "block_rows": sampler.b_r, "block_cols": sampler.b_c, "block_dyads": sampler.b_r * sampler.b_c,
            "driver_before_gb": base / 2**30, "peak_driver_gb": max(m_fwd, m_bwd) / 2**30}


def stage_memprobe(a, graph):
    dev = graph.K.device
    rows = [probe_memory(graph, f, dev) for f in (0.1, 0.25, 0.5, 0.75, 1.0)]
    df = pd.DataFrame(rows)
    df["fits_48gb"] = df.peak_driver_gb * 2**30 <= MEM_CAP
    df.to_csv(OUT / "memprobe.csv", index=False)
    log(f"memprobe:\n{df.to_string(index=False)}")


def stage_baseline(a, graph, consts):
    dev = graph.K.device
    target = read_target()
    mp = pd.read_csv(OUT / "memprobe.csv")
    frac = float(mp[mp.fits_48gb].frac.max())
    budget = 3 * target["time_to_band"]
    log(f"baseline: block frac {frac}, budget {budget:.0f}s (3x reference time-to-band)")
    rows, curves = [], []
    for seed in SEEDS:
        s = samplers.make("random_node", graph.shape, dev, frac=frac, seed=seed)
        _, curve, info = run_one(f"baseline_f{frac}_s{seed}", graph, consts, s, target["lr"], seed, budget, a,
                                 check_convergence=False)
        rows.append({"seed": seed, "frac": frac, "block_rows": s.b_r, "block_cols": s.b_c, "lr": target["lr"], **info,
                     "val_ll": curve.val_ll.iloc[-1], "val_auroc": curve.val_auroc.iloc[-1],
                     "time_to_band": time_to_band(curve, target)})
        curves.append(curve)
    df = pd.DataFrame(rows)
    mc = mean_curve(curves)
    mc.to_parquet(CURVES / "baseline_mean.parquet")
    ttb = time_to_band(mc, target)
    df["time_to_band_mean_curve"] = ttb
    df["speedup"] = (target["time_to_band"] / ttb) if ttb else np.nan
    df.to_csv(OUT / "baseline.csv", index=False)
    log(f"baseline:\n{df.to_string(index=False)}\nmean-curve time-to-band: {ttb}")


def time_steps(model, graph, sampler, n_train, n_warm=10, n_steps=50):
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    dev = graph.K.device
    for i in range(n_warm + n_steps):
        if i == n_warm:
            sync(dev)
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        step_loss(model, graph, sampler(), n_train)
        opt.step()
    sync(dev)
    return (time.perf_counter() - t0) / n_steps


def stage_scaling(a, docs, K):
    dev = torch.device("mps")
    mp = pd.read_csv(OUT / "memprobe.csv")
    frac_block = float(mp[mp.fits_48gb].frac.max())
    rows_out = []
    for frac in (0.1, 0.25, 0.5, 1.0):
        r = stratified_docs(docs, frac, seed=0)
        Ks = K[r]
        c = np.flatnonzero((Ks > 0).any(0))
        Ks = Ks[:, c]
        S = split_labels(*K.shape, seed=0, rows=r, cols=c)
        g = to_graph(Ks, S, dev)
        n_train = int((S == TRAIN).sum())
        for method in ("exact", "random_node"):
            s = samplers.make(method, g.shape, dev, frac=frac_block, seed=0)
            model = new_model(g.shape, 0, dev)
            sec = time_steps(model, g, s, n_train)
            train_per_step = s.dyads_per_step(g.shape) * n_train / Ks.size
            rows_out.append({"doc_frac": frac, "n_docs": len(r), "n_latents": len(c), "n_dyads": Ks.size,
                             "n_train": n_train, "method": method, "block_frac": frac_block if method != "exact" else 1.0,
                             "sec_per_step": sec, "train_dyads_per_s": train_per_step / sec,
                             "sec_per_epoch_equiv": n_train / (train_per_step / sec)})
            log(f"scaling: {rows_out[-1]}")
            del model
        del g
        torch.mps.empty_cache()
    pd.DataFrame(rows_out).to_csv(OUT / "scaling.csv", index=False)


def stage_figures(a):
    target = read_target()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, lo in ((axes[0], "val_ll", target["band"]["val_ll_min"]),
                        (axes[1], "val_auroc", target["band"]["val_auroc_min"])):
        mc = pd.read_parquet(CURVES / "reference_mean.parquet")
        vals = mc[col].values
        y_lo = np.quantile(vals, 0.1)
        y_hi = max(vals.max(), target[col]) + 0.1 * (vals.max() - y_lo)
        ax.axhspan(lo, y_hi, color="#009E73", alpha=0.12, lw=0, label="band")
        for lr, color in zip(LRS, ("#CC79A7", "#E69F00", "#56B4E9")):
            p = CURVES / f"reference_lr{lr}_s0.parquet"
            if p.exists() and lr != target["lr"]:
                c = pd.read_parquet(p)
                ax.plot(c.train_time, c[col], color=color, lw=1, alpha=0.7, label=f"exact lr={lr} (seed 0)")
        for seed in SEEDS:
            c = pd.read_parquet(CURVES / f"reference_lr{target['lr']}_s{seed}.parquet")
            ax.plot(c.train_time, c[col], color="#0072B2", lw=0.8, alpha=0.5)
        ax.plot(mc.train_time, mc[col], color="#0072B2", lw=2, label=f"exact lr={target['lr']} (mean of 3)")
        bp = CURVES / "baseline_mean.parquet"
        if bp.exists():
            bc = pd.read_parquet(bp)
            ax.plot(bc.train_time, bc[col], color="#D55E00", lw=2, ls="--", label="random-node (mean of 3)")
        if target["time_to_band"] is not None:
            ax.axvline(target["time_to_band"], color="0.4", lw=0.8, ls=":")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel("training time (s)")
        ax.set_ylabel({"val_ll": "val log-lik per dyad", "val_auroc": "val AUROC"}[col])
        ax.set_ylim(y_lo, y_hi)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("L19 doc × latent LDM (2D, Poisson): validation curves")
    fig.tight_layout()
    fig.savefig(FIGS / "curves.png", dpi=150)
    plt.close(fig)

    sc = pd.read_csv(OUT / "scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for m, color, mk in (("exact", "#0072B2", "o"), ("random_node", "#D55E00", "s")):
        d = sc[sc.method == m]
        axes[0].plot(d.n_dyads, d.train_dyads_per_s, color=color, marker=mk, label=m)
        axes[1].plot(d.n_dyads, d.sec_per_epoch_equiv, color=color, marker=mk, label=m)
    for ax, yl in zip(axes, ("train dyads / s", "s per epoch-equivalent")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("dyads in graph (doc subsample 10/25/50/100%)")
        ax.set_ylabel(yl)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGS / "scaling.png", dpi=150)
    plt.close(fig)


def main():
    a = parse_args()
    dev = torch.device("mps")
    assert torch.backends.mps.is_available(), "MPS not available"
    docs, lat, K, S, graph = (None,) * 5
    if set(a.stage) - {"figures"} or a.smoke:
        docs, lat, K, S, graph = load(a, dev)
        consts = train_constants(graph)
        log(f"train dyads {consts[0]:,}, sum log k! {consts[1]:.1f}")
    if a.smoke:
        model = new_model(graph.shape, 0, dev)
        t0 = time.perf_counter()
        ev = evaluate(model, graph, "val")
        log(f"eval time {time.perf_counter() - t0:.2f}s: {ev}")
        fit(model, graph, samplers.make("exact", graph.shape, dev), 0.1, a.smoke, a.eval_every, consts=consts, log=log)
        return
    for st in a.stage:
        t0 = time.perf_counter()
        log(f"=== stage {st}")
        if st == "fit":
            stage_fit(a, graph, consts, docs, lat)
        elif st == "split":
            stage_split(a, K, S)
        elif st == "reference":
            stage_reference(a, graph, consts, docs, lat)
        elif st == "memprobe":
            stage_memprobe(a, graph)
        elif st == "baseline":
            stage_baseline(a, graph, consts)
        elif st == "scaling":
            del graph
            torch.mps.empty_cache()
            stage_scaling(a, docs, K)
        elif st == "figures":
            stage_figures(a)
        log(f"=== stage {st} done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
