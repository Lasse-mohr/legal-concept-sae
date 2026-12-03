"""Named LDM fitting procedures (T9): sampler × init × optimiser schedule × gradient implementation.

`DEFAULT` is the T9 winner (fastest variant accepted against T8's band on 3 seeds); `scripts/fit_ldm.py` uses it.
`fit_procedure` times the init and counts it toward the training clock, exactly as in the T9 search.
"""
import time

from src.ldm import samplers
from src.ldm.init import initialise
from src.ldm.train import fit, sync

# sampler "full" = all train dyads in one unchunked block; "random_node" = T8's sampler with block fraction `frac`.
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
DEFAULT = "spectral_lr.1decay"
DEFAULT_BUDGET = 400.0  # training seconds (init included) used for every T9 run


def make_sampler(cfg, shape, dev, seed):
    if cfg["sampler"] == "full":
        return samplers.make("random_node", shape, dev, frac=1.0, seed=seed)
    if cfg["sampler"] == "exact":
        return samplers.make("exact", shape, dev)
    return samplers.make(cfg["sampler"], shape, dev, frac=cfg["frac"], seed=seed)


def fit_procedure(model, graph, cfg, seed, budget, eval_every=10.0, consts=None, log=print):
    """Init (timed, counted toward `budget`) + Adam with a fixed budget and no convergence stop.
    Returns (curve, info) as `train.fit`, with info["init_time"] and info["init_info"] added."""
    dev = graph.K.device
    sync(dev)
    t0 = time.perf_counter()
    init_info = initialise(model, graph, cfg["init"], seed=seed)
    sync(dev)
    t_init = time.perf_counter() - t0
    log(f"init {cfg['init']} {t_init:.2f}s {init_info}")
    curve, info = fit(model, graph, make_sampler(cfg, graph.shape, dev, seed), cfg["lr"], budget, eval_every,
                      check_convergence=False, consts=consts, log=log, grad=cfg["grad"], decay=cfg["decay"],
                      t_start=t_init)
    return curve, {**info, "init_time": t_init, "init_info": init_info}
