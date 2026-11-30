"""Central output/input locations. All scripts route file placement through here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"  # read-only for the nightly agent (symlink in worktrees)
MODELS = DATA_RAW / "models"
CORPUS = DATA_RAW / "corpus"
NEURONPEDIA = DATA_RAW / "neuronpedia"

GEMMA_DIR = MODELS / "gemma-2-2b"
SCOPE_DIR = MODELS / "gemma-scope-2b-pt-res"


def results_dir(script: str, *sub: str) -> Path:
    p = ROOT / "results" / script / Path(*sub) if sub else ROOT / "results" / script
    p.mkdir(parents=True, exist_ok=True)
    return p


def figures_dir(script: str, *sub: str) -> Path:
    p = ROOT / "figures" / script / Path(*sub) if sub else ROOT / "figures" / script
    p.mkdir(parents=True, exist_ok=True)
    return p
