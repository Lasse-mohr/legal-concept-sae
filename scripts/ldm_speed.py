"""T9: fast LDM fitting. Which procedure reaches T8's reference band fastest?

Stages (resumable; finished runs are skipped):
  bench    seconds per step for autograd vs analytic gradient (and that they agree), init times -> bench.json
  screen   every config in CONFIGS on seed 0 -> runs.csv, curves/<run_id>.parquet
  confirm  the `--n-confirm` screened configs with the shortest 1-seed time-to-band (or `--confirm-configs`),
           on seeds 1 and 2
  summary  per-variant table (mean-of-seeds curve, time-to-band, speedup, accepted) -> variants.csv
  finalise the winner (fastest accepted variant; must equal procedures.DEFAULT) scored on test from its saved
           3-seed models -> winner_test.csv; refit on all dyads, seed 0 -> coords_ldm.parquet
  figures  figures/ldm_speed/{pareto,map_ldm_vs_ca}.png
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
from fit_ldm import LL_TOL, fit_named, in_band, load, mean_curve, new_model, read_target, time_to_band  # noqa: E402
from src.ldm import samplers  # noqa: E402
from src.ldm.init import initialise  # noqa: E402
from src.ldm.eval import evaluate  # noqa: E402
from src.ldm.procedures import CONFIGS, DEFAULT, DEFAULT_BUDGET, fit_procedure  # noqa: E402
from src.ldm.train import step_loss, step_loss_analytic, sync, train_constants  # noqa: E402
from src.paths import results_dir  # noqa: E402

OUT = results_dir("ldm_speed")
CURVES = results_dir("ldm_speed", "curves")
MODELS = results_dir("ldm_speed", "models")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", nargs="+", default=["screen", "confirm", "summary"])
    p.add_argument("--configs", nargs="+", default=None, help="subset of CONFIGS for screen (default: all)")
    p.add_argument("--budget", type=float, default=DEFAULT_BUDGET, help="training seconds per run, init included")
    p.add_argument("--n-confirm", type=int, default=2)
    p.add_argument("--confirm-configs", nargs="+", default=None,
                   help="confirm these variants on seeds 1-2 instead of the n-confirm fastest")
    p.add_argument("--eval-every", type=float, default=10.0)
    p.add_argument("--tag", default="full")
    p.add_argument("--smoke", action="store_true", help="write to results/ldm_speed/smoke/ instead")
    return p.parse_args()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(name, cfg, seed, graph, consts, target, a):
    run_id = f"{name}_s{seed}"
    cpath = CURVES / f"{run_id}.parquet"
    runs_csv = OUT / "runs.csv"
    if cpath.exists():
        log(f"{run_id}: done earlier, skipping")
        return pd.read_parquet(cpath)
    log(f"{run_id}: {json.dumps(cfg)}")
    model = new_model(graph.shape, seed, graph.K.device)
    curve, info = fit_procedure(model, graph, cfg, seed, a.budget, a.eval_every, consts=consts, log=log)
    init_info, t_init = info["init_info"], info["init_time"]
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
        out[f"init_{kind}_val"] = evaluate(model, graph, "val")
    log(json.dumps(out, indent=2))
    (OUT / "bench.json").write_text(json.dumps(out, indent=2))


def variant_table(runs, target, ref_ttb):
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
                     "speedup": ref_ttb / ttb if (ttb and ref_ttb) else np.nan, "accepted": accepted,
                     "ll_gain_vs_target_rel": (ll - target["val_ll"]) / abs(target["val_ll"])})
    return pd.DataFrame(rows).sort_values("time_to_band", na_position="last")


def stage_summary(target):
    """Variant table against T8's target; then the rising bar: if an accepted variant beats the target val LL by
    > LL_TOL (3-seed mean), the best such variant's 3-seed mean becomes the target and everything is re-stated
    (speedup numerator = T8 reference mean-curve time-to-band against the new target) -> target_t9.json."""
    runs = pd.read_csv(OUT / "runs.csv")
    df = variant_table(runs, target, target["time_to_band"])
    df.to_csv(OUT / "variants_vs_t8.csv", index=False)
    risers = df[df.accepted & (df.ll_gain_vs_target_rel > LL_TOL)]
    final = {"source": "T8 reference", "val_ll": target["val_ll"], "val_auroc": target["val_auroc"],
             "ref_time_to_band": target["time_to_band"]}
    if len(risers):
        best = risers.loc[risers.mean_val_ll.idxmax()]
        new = {"val_ll": float(best.mean_val_ll), "val_auroc": float(best.mean_val_auroc)}
        ref_ttb = time_to_band(pd.read_parquet(ROOT / "results" / "fit_ldm" / "curves" / "reference_mean.parquet"), new)
        final = {"source": best.variant, **new, "ref_time_to_band": ref_ttb}
        log(f"bar rises: {best.variant} beats the T8 target by {best.ll_gain_vs_target_rel:.4%}; new target {new}, "
            f"T8 reference time-to-band against it: {ref_ttb}")
        df = variant_table(runs, new, ref_ttb)
    else:
        log("bar does not rise: no accepted variant beats the T8 target val LL by > "
            f"{LL_TOL:.1%} (best accepted gain: {df[df.accepted].ll_gain_vs_target_rel.max():.4%})")
    (OUT / "target_t9.json").write_text(json.dumps(final, indent=2))
    df["target"] = final["source"]
    df.to_csv(OUT / "variants.csv", index=False)
    acc = set(df.variant[df.accepted])
    runs["accepted"] = runs.variant.isin(acc)
    runs.to_csv(OUT / "runs.csv", index=False)
    log(f"variants (target {final}):\n{df.drop(columns='config').to_string(index=False)}")


def stage_finalise(graph, consts, docs, lat, a):
    """Test score of the winner's saved 3-seed models (first look at test), then the all-dyad refit."""
    var = pd.read_csv(OUT / "variants.csv")
    acc = var[var.accepted].sort_values("time_to_band")
    winner = acc.variant.iloc[0]
    assert winner == DEFAULT, f"winner {winner} != procedures.DEFAULT {DEFAULT}: update DEFAULT first"
    rows = []
    for seed in (0, 1, 2):
        model = new_model(graph.shape, seed, graph.K.device)
        model.load_state_dict(torch.load(MODELS / f"{winner}_s{seed}.pt"))
        rows.append({"variant": winner, "seed": seed, **{f"val_{k}": v for k, v in evaluate(model, graph, "val").items()},
                     **{f"test_{k}": v for k, v in evaluate(model, graph, "test").items()}})
    te = pd.DataFrame(rows)
    te.to_csv(OUT / "winner_test.csv", index=False)
    log(f"winner {winner} on test:\n{te.to_string(index=False)}\nmean test LL {te.test_ll.mean():.5f}, "
        f"AUROC {te.test_auroc.mean():.5f}")
    model, curve, info, coords = fit_named(graph, docs, lat, winner, 0, a.budget, all_dyads=True)
    curve.to_parquet(CURVES / f"final_all_dyads_{winner}_s0.parquet")
    torch.save(model.state_dict(), MODELS / f"final_all_dyads_{winner}_s0.pt")
    (OUT / "final_all_dyads.json").write_text(json.dumps(info, default=str, indent=2))
    coords.to_parquet(OUT / "coords_ldm.parquet", index=False)
    log(f"all-dyad refit: {info}; coords {coords.shape}, {coords.node_type.value_counts().to_dict()}")


def main():
    global OUT, CURVES, MODELS
    a = parse_args()
    if a.smoke:
        OUT, CURVES, MODELS = (results_dir("ldm_speed", "smoke", *s) for s in ((), ("curves",), ("models",)))
    dev = torch.device("mps")
    assert torch.backends.mps.is_available(), "MPS not available"
    target = read_target()
    if set(a.stage) - {"summary", "figures"}:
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
            pick = a.confirm_configs or list(s0.variant.head(a.n_confirm))
            log(f"confirm: {pick} (1-seed time-to-band {list(s0.set_index('variant').time_to_band.reindex(pick))})")
            for name in pick:
                for seed in (1, 2):
                    run(name, CONFIGS[name], seed, graph, consts, target, a)
        elif st == "summary":
            stage_summary(target)
        elif st == "finalise":
            stage_finalise(graph, consts, docs, lat, a)
        elif st == "figures":
            from report_t9 import figures
            figures()
        log(f"=== stage {st} done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
