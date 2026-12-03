"""T9: fast LDM fitting. Which procedure reaches T8's reference band fastest?

Stages (resumable; finished runs are skipped):
  bench    seconds per step for autograd vs analytic gradient (and that they agree), init times -> bench.json
  screen   every config in CONFIGS on seed 0 -> runs.csv, curves/<run_id>.parquet
  confirm  the `--n-confirm` screened configs with the shortest 1-seed time-to-band, on seeds 1 and 2
  summary  per-variant table (mean-of-seeds curve, time-to-band, speedup, accepted) -> variants.csv
Every run: training clock includes the init time and excludes eval (T8 `fit`); scored with T8's `eval.py` on val
every 10 s; fixed budget `--budget` seconds; band / time-to-band exactly as in T8 (`fit_ldm.py`).
Outputs go to results/ldm_speed/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch  # before scipy/matplotlib (MPS import-order issue seen in T6)
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from fit_ldm import in_band, load, mean_curve, new_model, read_target, time_to_band  # noqa: E402
from src.ldm import samplers  # noqa: E402
from src.ldm.init import initialise  # noqa: E402
from src.ldm.train import fit, step_loss, step_loss_analytic, sync, train_constants  # noqa: E402
from src.paths import results_dir  # noqa: E402

OUT = results_dir("ldm_speed")
CURVES = results_dir("ldm_speed", "curves")
MODELS = results_dir("ldm_speed", "models")

# name -> config. sampler "full" = all train dyads in one unchunked block; "random_node" = T8's sampler.
CONFIGS = {
    "full_analytic":            {"sampler": "full", "init": "random", "lr": 0.01, "decay": None, "grad": "analytic"},
    "effects":                  {"sampler": "full", "init": "effects", "lr": 0.01, "decay": None, "grad": "analytic"},
    "spectral":                 {"sampler": "full", "init": "spectral", "lr": 0.01, "decay": None, "grad": "analytic"},
    "effects_lr.03decay":       {"sampler": "full", "init": "effects", "lr": 0.03,
                                 "decay": {"half_steps": 1500, "floor": 0.1}, "grad": "analytic"},
    "spectral_lr.03decay":      {"sampler": "full", "init": "spectral", "lr": 0.03,
                                 "decay": {"half_steps": 1500, "floor": 0.1}, "grad": "analytic"},
    "spectral_lr.1decay":       {"sampler": "full", "init": "spectral", "lr": 0.1,
                                 "decay": {"half_steps": 1000, "floor": 0.03}, "grad": "analytic"},
    "spectral_rn0.5":           {"sampler": "random_node", "frac": 0.5, "init": "spectral", "lr": 0.01,
                                 "decay": None, "grad": "analytic"},
    "spectral_rn0.25_decay":    {"sampler": "random_node", "frac": 0.25, "init": "spectral", "lr": 0.01,
                                 "decay": {"half_steps": 4000, "floor": 0.1}, "grad": "analytic"},
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", nargs="+", default=["screen", "confirm", "summary"])
    p.add_argument("--configs", nargs="+", default=None, help="subset of CONFIGS for screen (default: all)")
    p.add_argument("--budget", type=float, default=400.0, help="training seconds per run, init included")
    p.add_argument("--n-confirm", type=int, default=2)
    p.add_argument("--eval-every", type=float, default=10.0)
    p.add_argument("--tag", default="full")
    p.add_argument("--smoke", action="store_true", help="write to results/ldm_speed/smoke/ instead")
    return p.parse_args()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_sampler(cfg, shape, dev, seed):
    if cfg["sampler"] == "full":
        return samplers.make("random_node", shape, dev, frac=1.0, seed=seed)
    if cfg["sampler"] == "exact":
        return samplers.make("exact", shape, dev)
    return samplers.make(cfg["sampler"], shape, dev, frac=cfg["frac"], seed=seed)


def run(name, cfg, seed, graph, consts, target, a):
    run_id = f"{name}_s{seed}"
    cpath = CURVES / f"{run_id}.parquet"
    runs_csv = OUT / "runs.csv"
    if cpath.exists():
        log(f"{run_id}: done earlier, skipping")
        return pd.read_parquet(cpath)
    dev = graph.K.device
    log(f"{run_id}: {json.dumps(cfg)}")
    model = new_model(graph.shape, seed, dev)
    sync(dev)
    t0 = time.perf_counter()
    init_info = initialise(model, graph, cfg["init"], seed=seed)
    sync(dev)
    t_init = time.perf_counter() - t0
    log(f"{run_id}: init {cfg['init']} {t_init:.2f}s {init_info}")
    curve, info = fit(model, graph, make_sampler(cfg, graph.shape, dev, seed), cfg["lr"], a.budget, a.eval_every,
                      check_convergence=False, consts=consts, log=log, grad=cfg["grad"], decay=cfg["decay"],
                      t_start=t_init)
    curve.to_parquet(cpath)
    torch.save(model.state_dict(), MODELS / f"{run_id}.pt")
    row = {"run_id": run_id, "variant": name, "config": json.dumps(cfg, sort_keys=True), "seed": seed,
           "time_to_band": time_to_band(curve, target), "final_val_ll": curve.val_ll.iloc[-1],
           "final_val_auroc": curve.val_auroc.iloc[-1], "accepted": "", "init_time": t_init,
           "train_time": info["train_time"], "steps": info["steps"], "budget": a.budget,
           "notes": json.dumps(init_info) if init_info else ""}
    pd.DataFrame([row]).to_csv(runs_csv, mode="a", header=not runs_csv.exists(), index=False)
    log(f"{run_id}: {row}")
    return curve


def stage_bench(graph, consts):
    """Seconds per step and gradient agreement: autograd vs analytic, one unchunked block; plus init times."""
    dev = graph.K.device
    n_train = consts[0]
    block = samplers.make("random_node", graph.shape, dev, frac=1.0, seed=0)()
    out = {}
    grads = {}
    for name, fn in (("autograd", step_loss), ("analytic", step_loss_analytic)):
        model = new_model(graph.shape, 0, dev)
        model.zero_grad(set_to_none=True)
        out[f"{name}_ll"] = fn(model, graph, block, n_train)
        grads[name] = [p.grad.detach().clone() for p in model.parameters()]
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for i in range(25):
            if i == 5:
                sync(dev)
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            fn(model, graph, block, n_train)
            opt.step()
        sync(dev)
        out[f"{name}_sec_per_step"] = (time.perf_counter() - t0) / 20
        peak = torch.mps.driver_allocated_memory() / 2**30
        out[f"{name}_driver_gb"] = peak
        del model, opt
        torch.mps.empty_cache()
    out["max_rel_grad_diff"] = max(float(((a - b).abs().max() / b.abs().max()).item())
                                   for a, b in zip(grads["autograd"], grads["analytic"]))
    for kind in ("effects", "spectral"):
        model = new_model(graph.shape, 0, dev)
        sync(dev)
        t0 = time.perf_counter()
        info = initialise(model, graph, kind, seed=0)
        sync(dev)
        out[f"init_{kind}_sec"] = time.perf_counter() - t0
        out[f"init_{kind}_info"] = info
        from src.ldm.eval import evaluate
        out[f"init_{kind}_val"] = evaluate(model, graph, "val")
    log(json.dumps(out, indent=2))
    (OUT / "bench.json").write_text(json.dumps(out, indent=2))


def stage_summary(target):
    runs = pd.read_csv(OUT / "runs.csv")
    rows = []
    for name, g in runs.groupby("variant", sort=False):
        curves = [pd.read_parquet(CURVES / f"{r}.parquet") for r in g.run_id]
        mc = mean_curve(curves)
        mc.to_parquet(CURVES / f"{name}_mean.parquet")
        ttb = time_to_band(mc, target)
        ll, auc = float(g.final_val_ll.mean()), float(g.final_val_auroc.mean())
        accepted = len(g) >= 3 and bool(in_band(pd.DataFrame({"val_ll": [ll], "val_auroc": [auc]}), target)[0])
        rows.append({"variant": name, "config": g.config.iloc[0], "n_seeds": len(g), "seeds": list(g.seed),
                     "mean_val_ll": ll, "mean_val_auroc": auc, "time_to_band": ttb,
                     "speedup": target["time_to_band"] / ttb if ttb else np.nan, "accepted": accepted,
                     "ll_gain_vs_target_rel": (ll - target["val_ll"]) / abs(target["val_ll"])})
    df = pd.DataFrame(rows).sort_values("time_to_band", na_position="last")
    df.to_csv(OUT / "variants.csv", index=False)
    acc = set(df.variant[df.accepted])
    runs["accepted"] = runs.variant.isin(acc)
    runs.to_csv(OUT / "runs.csv", index=False)
    log(f"variants (target val_ll {target['val_ll']:.5f}, auroc {target['val_auroc']:.5f}, "
        f"ttb {target['time_to_band']:.1f}s):\n{df.drop(columns='config').to_string(index=False)}")


def main():
    global OUT, CURVES, MODELS
    a = parse_args()
    if a.smoke:
        OUT, CURVES, MODELS = (results_dir("ldm_speed", "smoke", *s) for s in ((), ("curves",), ("models",)))
    dev = torch.device("mps")
    assert torch.backends.mps.is_available(), "MPS not available"
    target = read_target()
    if set(a.stage) - {"summary"}:
        docs, lat, K, S, graph = load(a, dev)
        del K, S
        consts = train_constants(graph)
    for st in a.stage:
        t0 = time.perf_counter()
        log(f"=== stage {st}")
        if st == "bench":
            stage_bench(graph, consts)
        elif st == "screen":
            for name in a.configs or CONFIGS:
                run(name, CONFIGS[name], 0, graph, consts, target, a)
        elif st == "confirm":
            runs = pd.read_csv(OUT / "runs.csv")
            s0 = runs[(runs.seed == 0) & runs.time_to_band.notna()].sort_values("time_to_band")
            pick = list(s0.variant.head(a.n_confirm))
            log(f"confirm: {pick} (1-seed time-to-band {list(s0.time_to_band.head(a.n_confirm))})")
            for name in pick:
                for seed in (1, 2):
                    run(name, CONFIGS[name], seed, graph, consts, target, a)
        elif st == "summary":
            stage_summary(target)
        log(f"=== stage {st} done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
