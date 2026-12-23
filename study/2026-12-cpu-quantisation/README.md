# Quantising Llama 3.1 8B for retrieval-augmented QA on one CPU (December 2026)

This folder holds everything behind the paper *Quantising Llama 3.1 8B for Retrieval-Augmented Question Answering on a Single CPU: FP16, INT8 and INT4 in OpenVINO* (Segun John Oni, The Elixirs Lab Ltd).

| Path | What it is |
|---|---|
| `plan.md`, `plan.sha256` | The analysis plan, frozen before any model output was produced (SHA-256 `3a4b3e2d…ce10`). It was never edited. |
| `results.md` | Results, with every deviation from the plan and the limitations |
| `paper/` | LaTeX source (`main.tex`, `refs.bib`) and the PDF |
| `code/` | The harness: `prepare.py` (corpus, sample, embeddings), `run_condition.py` (one condition, one JSONL row per question), `run_precision.sh` (export, run, hash, delete), `squad_eval.py` (official SQuAD v1.1 scoring), `analyze.py` (paired bootstrap and tables) |
| `results/` | One JSONL row per question for each of the 6 conditions, plus summaries, `analysis.json` and `tables.md` |
| `prepared/` | Sample and warm-up question IDs (seed 20261204) |
| `env/` | Package versions and file hashes of the model, dataset and embedding model |
| `logs/` | Run logs, including the export that was cut off when the VM powered off (see `results.md`) |

## Headline results (retrieved context, n = 500)

| Precision | Size | Peak memory | F1 | ΔF1 vs FP16 (95% CI) | Decode speed |
|---|---|---|---|---|---|
| FP16 | 16.1 GB | 29.1 GB | 66.76 | — | 3.5 tok/s |
| INT8 | 8.1 GB | 16.2 GB | 66.68 | −0.08 [−0.67, +0.60] | 6.7 tok/s |
| INT4 | 5.5 GB | 12.0 GB | 67.66 | +0.90 [−0.48, +2.30] | 8.8 tok/s |

Neither quantised model showed a detectable change in F1. See `results.md` for the oracle condition, latency and caveats. One caveat in particular: the FP16 baseline computes in bf16 and ran close to the machine's memory limit.

## Licences

- **Code in this folder:** MIT licence (see `LICENSE` in this folder).
- **SQuAD v1.1 text in `results/`:** question and paragraph identifiers and question text come from SQuAD v1.1 (Rajpurkar et al., 2016), licensed CC BY-SA 4.0.
- **Analysis plan, results and per-question outputs** (`plan.md`, `results.md`, `results/`, `prepared/`): © 2026 The Elixirs Lab Ltd, licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Share-alike, because they contain SQuAD v1.1 text.
- **Model:** Built with Llama. Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. No model weights are stored here.
- **The rest of this repository** (the original RAG system) is separate from this study. The Procyon Guide PDF it was built around belongs to UL Solutions and is not included; obtain it from UL.
