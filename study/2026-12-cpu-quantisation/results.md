# Results: Llama 3.1 8B Instruct at FP16, INT8 and INT4 for retrieval QA on one CPU

**Run date:** 4 December 2026, 08:01 to 11:44 UTC, on `ere-check`.

**Plan:** `plan.md` v1.0, SHA-256 `3a4b3e2d54a6e064a1bbb0a0c8726a3d04f3f399f38dc4139b88ea266c44ce10`. It was frozen before any model output and was not edited afterwards.

**Question sample:** 500 questions plus 5 warm-up questions, seed 20261204. SHA-256 of `sample_ids.txt` is `d56f5b9442565ca50390f30f8d7390730e060dff1ad556bd1508ab753853f3e3`.

**Raw outputs:** `results/` holds one JSONL row per question per condition, plus summaries and `analysis.json`. Run logs are in `logs/`, environment files in `env/`, and the harness in `code/`.

## Setup (as planned)

| Item | Value |
|---|---|
| Machine | GCP c4d-standard-8: AMD EPYC 9B45, 8 vCPU, 30 GB RAM, Ubuntu 24.04.5 |
| Software | openvino, openvino-genai and openvino-tokenizers 2026.5.0; optimum-intel 2.3.0; nncf 3.5.0; transformers 5.15.1; torch 2.15.0+cpu; sentence-transformers 6.3.0; faiss-cpu 1.16.0 |
| Model | Llama 3.1 8B Instruct, from the `unsloth/Llama-3.1-8B-Instruct` mirror at revision 4699cc75…. File hashes match the mirror's LFS hashes and byte sizes match Meta's repo. Meta's hashes are hidden without a token, so a hash comparison was not possible. |
| INT4 | `--weight-format int4 --group-size 64 --ratio 0.8 --awq`, asymmetric, with no calibration data (data-free AWQ) |
| INT8 | `--weight-format int8`, per-channel, asymmetric |
| FP16 | `--weight-format fp16` |
| Runtime | `openvino_genai.LLMPipeline` on CPU with 8 threads, using the plugin defaults: **activations computed in bf16** and KV cache in u8, for all three formats. The FP16 condition therefore has FP16 weights but computes in bf16. |
| Decoding | Greedy, at most 32 new tokens |
| Retrieval | all-MiniLM-L6-v2 embeddings, FAISS IndexFlatIP, top 3 of 2,067 SQuAD v1.1 validation paragraphs |

## Main table: retrieved context (primary)

| Precision | Size (GB) | Peak RSS (GB) | EM | F1 | Recall@3 | TTFT median (ms) | Decode tok/s | Latency median (ms) | Latency p90 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 16.09 | 29.05 | 54.00 | 66.76 | 79.4% | 4683 | 3.49 | 6272 | 9836 |
| INT8 | 8.07 | 16.19 | 53.60 | 66.68 | 79.4% | 3786 | 6.68 | 4546 | 6210 |
| INT4 | 5.49 | 12.01 | 54.80 | 67.66 | 79.4% | 4007 | 8.78 | 4694 | 6428 |

## Oracle context: the correct paragraph only (secondary)

| Precision | EM | F1 | TTFT median (ms) | Decode tok/s | Latency median (ms) | Latency p90 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 70.00 | 84.84 | 2063 | 3.52 | 3467 | 5731 |
| INT8 | 68.80 | 84.07 | 1611 | 6.72 | 2361 | 3704 |
| INT4 | 72.20 | 86.11 | 1639 | 8.88 | 2102 | 2998 |

## Paired bootstrap against FP16

Mean per-question difference. 95% CI from 10,000 resamples of the 500 questions, `default_rng(20261204)`.

| Comparison | Role | ΔF1 | 95% CI | ΔEM | 95% CI | Identical predictions |
|---|---|---:|---|---:|---|---:|
| INT8 − FP16, retrieved | **primary** | −0.08 | [−0.67, +0.60] | −0.40 | [−1.40, +0.60] | 460/500 |
| INT4 − FP16, retrieved | **primary** | +0.90 | [−0.48, +2.30] | +0.80 | [−1.20, +2.80] | 358/500 |
| INT8 − FP16, oracle | secondary | −0.78 | [−1.51, −0.18] | −1.20 | [−2.40, −0.20] | 474/500 |
| INT4 − FP16, oracle | secondary | +1.26 | [+0.02, +2.53] | +2.20 | [+0.20, +4.40] | 389/500 |

## Ratios against FP16 (point estimates, secondary)

| Comparison | Latency median | Latency p90 | TTFT median | Decode tok/s | Peak RSS | Size |
|---|---:|---:|---:|---:|---:|---:|
| INT8 / FP16, retrieved | 0.725 | 0.631 | 0.808 | 1.915 | 0.557 | 0.501 |
| INT4 / FP16, retrieved | 0.748 | 0.653 | 0.856 | 2.516 | 0.414 | 0.341 |
| INT8 / FP16, oracle | 0.681 | 0.646 | 0.781 | 1.908 | 0.525 | 0.501 |
| INT4 / FP16, oracle | 0.606 | 0.523 | 0.794 | 2.522 | 0.377 | 0.341 |

## What the numbers say

1. **Primary result: neither precision showed a detectable F1 difference from FP16 with retrieved context.** Both 95% intervals include zero. INT8's interval is narrow (±0.6 F1). INT4's is wider: from 0.5 F1 worse to 2.3 F1 better.
2. **Quantisation changed many individual answers without moving the average.** INT4 gave a different answer from FP16 on 142 of 500 questions (28%); INT8 did on 40 (8%).
3. **Oracle mode (secondary):**
   - INT8 was slightly worse than FP16: −0.78 F1, with the interval just below zero.
   - INT4 was slightly better: +1.26 F1, with the interval just above zero.
   - These are 2 of 4 interval comparisons with no adjustment for multiple comparisons, and both intervals sit next to zero. We read them as sensitivity to small numeric changes, not as evidence that INT4 is more accurate than FP16.
4. **Retrieval is the main error source.** Recall@3 is 79.4% in every condition (the retriever is the same). F1 is about 17–18 points higher when the model is given the correct paragraph.
5. **Size, memory and decoding speed:**

   | | Size | Peak memory | Decoding speed |
   |---|---|---|---|
   | INT8 vs FP16 | −50% | −44% | 1.9× |
   | INT4 vs FP16 | −66% | −59% | 2.5× |

6. **End-to-end latency fell only 25–28% (retrieved).** These answers are short (about 7.5 generated tokens on average), so processing the prompt (median about 563 tokens retrieved, 239 oracle) dominates. INT8's prompt processing was a little faster than INT4's, which is why INT8's median latency is slightly lower despite slower decoding.

## Deviations and things to know

- **VM power-off.** The VM's idle watchdog powered it off during the first INT4 export, at 07:10 UTC. The partial export was deleted and redone (log kept as `logs/export_int4_attempt1_vm_poweroff.log`), and every job was registered with the watchdog from then on. No model output existed before the power-off, so results are unaffected.
- **Swap file for FP16.** Before the FP16 export, a temporary 6 GB swap file was added (logged in `chain_all.log`) and removed at the end. This is an environment change, not a method change.
- **FP16 memory pressure (affects FP16 timing only).** FP16 inference peaked at about 30.4 million KB resident (`/usr/bin/time`), at the limit of this 30 GB machine with swap on.
  - Its runs had about 31,000 (retrieved) and 15,500 (oracle) major page faults, against 0–4,140 for INT8 and INT4.
  - Some of those faults are the model being memory-mapped from disk; some may be swapping.
  - **FP16 latency and TTFT may therefore be inflated, which favours INT8 and INT4 in the speed ratios.** Accuracy is not affected.
- **Smoke test.** A 3-question INT4 smoke test ran before the full runs, to check that the prompt had exactly one beginning-of-text token (it did: 128000, 128006, …) and that answers were sane. It is not part of the results.
- **Weight hashes.** The Meta repo's hashes could not be compared without a token. See Setup.

None of these changes the plan's method.

## Limitations

- One CPU, one model and one dataset.
- SQuAD v1.1 is extractive and probably in Llama's pretraining data.
- Exact match and F1 undercount correct generative answers (Kamalloo et al. 2023).
- n = 500.
- Greedy decoding only.
- INT4 used data-free AWQ, not calibration data.
- The "FP16" baseline computes in bf16 (OpenVINO default on this CPU).
- Results apply to these software versions.
