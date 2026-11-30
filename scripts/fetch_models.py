"""Download gemma-2-2b and the canonical Gemma Scope residual SAEs into data/raw/models (needs network)."""
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import GEMMA_DIR, SCOPE_DIR

# Canonical L0 per sae_lens `gemma-scope-2b-pt-res-canonical` (same SAEs as Neuronpedia's *-gemmascope-res-16k).
CANONICAL = {6: "layer_6/width_16k/average_l0_70",
             12: "layer_12/width_16k/average_l0_82",
             19: "layer_19/width_16k/average_l0_73"}


def main():
    snapshot_download("google/gemma-2-2b", local_dir=GEMMA_DIR,
                      allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    for path in CANONICAL.values():
        hf_hub_download("google/gemma-scope-2b-pt-res", f"{path}/params.npz", local_dir=SCOPE_DIR)
    print("done:", GEMMA_DIR, SCOPE_DIR)


if __name__ == "__main__":
    main()
