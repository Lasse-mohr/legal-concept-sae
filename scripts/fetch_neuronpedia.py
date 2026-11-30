"""Download Neuronpedia auto-interp explanations for the Gemma Scope SAEs we use (public S3 export).

Writes data/raw/neuronpedia/<layer>-gemmascope-res-16k.parquet with columns (latent, description, explanation_model).
Used only as a second opinion next to our own contexts.
"""
import gzip
import json
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import NEURONPEDIA

BUCKET = "https://neuronpedia-datasets.s3.us-east-1.amazonaws.com"
LAYERS = (6, 12, 19)


def main():
    NEURONPEDIA.mkdir(parents=True, exist_ok=True)
    for layer in LAYERS:
        sae = f"{layer}-gemmascope-res-16k"
        prefix = f"v1/gemma-2-2b/{sae}/explanations/"
        listing = urllib.request.urlopen(f"{BUCKET}/?list-type=2&prefix={prefix}").read().decode()
        keys = re.findall(r"<Key>([^<]+\.jsonl\.gz)</Key>", listing)
        rows = []
        for key in keys:
            for line in gzip.decompress(urllib.request.urlopen(f"{BUCKET}/{key}").read()).splitlines():
                d = json.loads(line)
                rows.append({"latent": int(d["index"]), "description": d.get("description"),
                             "explanation_model": d.get("explanationModelName")})
        df = pd.DataFrame(rows).sort_values("latent")
        df.to_parquet(NEURONPEDIA / f"{sae}.parquet", index=False)
        print(f"{sae}: {len(df)} explanations for {df.latent.nunique()} latents")


if __name__ == "__main__":
    main()
