# legal-concepts-sae

Do sparse-autoencoder latents in LLMs pick up *legal* concepts, and can they be used to audit or steer
legal reasoning? First step: compare Gemma Scope residual SAE activations (gemma-2-2b, layers 6/12/19,
16k width) on legal text (pile-of-law subsets) vs non-legal text (pile-uncopyrighted subsets), with the
document as the unit of analysis.

## Run
```bash
conda activate legal-sae                      # ~/miniforge3, see environment.yml
python scripts/fetch_models.py                # needs network + HF auth (gated Gemma)
python scripts/fetch_corpus.py                # needs network + HF auth (gated pile-of-law)
python scripts/fetch_neuronpedia.py
python scripts/extract_sae_codes.py --tag full
python scripts/contrast.py --tag full
```
Raw inputs live in `data/raw/` (gitignored); outputs go to `results/<script>/` and `figures/<script>/`
via `src/paths.py`. Unattended work is queued in `NIGHTLY.md` on the `wt/nightly` worktree.
