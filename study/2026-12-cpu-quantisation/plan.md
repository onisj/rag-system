# Pre-registered analysis plan

**Study:** Llama 3.1 8B Instruct for retrieval-augmented question answering at FP16, INT8 and INT4 in OpenVINO, on one CPU
**Plan version:** 1.0
**Date:** 4 December 2026
**Author:** Segun John Oni, The Elixirs Lab Ltd

This plan is fixed before any model output is produced. Its SHA-256 is recorded in `plan.sha256`. It will not be edited. Any change will be made in a new, dated version file that states the reasons, and every deviation will be reported in `results.md` and in the paper.

## 1. Question

How much answer quality (SQuAD exact match and F1) and speed/memory does Llama 3.1 8B Instruct lose or gain when its weights are compressed from FP16 to INT8 and INT4 with OpenVINO / NNCF, when it is used as the generator in a simple retrieval-augmented question-answering (RAG) pipeline on one CPU?

## 2. Hardware and software (results apply to this setup only)

- Machine: Google Cloud VM `ere-check`, zone europe-west2-b, 8 vCPU, AMD EPYC 9B45, about 30 GB RAM, Ubuntu 24.04.5 LTS. Exact `lscpu` output is saved with the results.
- Python 3.12, separate uv virtual environment. Main packages as installed on 4 December 2026: openvino 2026.5.0, openvino-genai 2026.5.0.0, openvino-tokenizers 2026.5.0.0, optimum-intel 2.3.0, optimum 2.3.1, nncf 3.5.0, transformers 5.15.1, torch 2.15.0+cpu, sentence-transformers 6.3.0, faiss-cpu 1.16.0, datasets 5.2.0, numpy 2.5.5. The full `pip freeze` is saved with the results.
- OpenVINO CPU plugin defaults on this machine, left unchanged: `INFERENCE_PRECISION_HINT` = bf16 (activations computed in bf16), `KV_CACHE_PRECISION` = u8. These apply equally to all three weight formats. `INFERENCE_NUM_THREADS` is set to 8 (all vCPUs).
- No claim is made about other CPUs, GPUs, other software versions, other models or other datasets.

## 3. Model

- Weights: `unsloth/Llama-3.1-8B-Instruct` on Hugging Face, revision `4699cc75b550f9c6f3173fb80f4703b62d946aa5` (an ungated copy of Meta's Llama 3.1 8B Instruct). The four safetensors files have the same byte sizes as the files in `meta-llama/Llama-3.1-8B-Instruct`. The Hugging Face API masks the LFS SHA-256 of the gated Meta repository for unauthenticated requests (no token is used in this study), so the SHA-256 values cannot be cross-checked against Meta's repository; the SHA-256 of every downloaded file is recorded instead.
- Licence: Llama 3.1 Community License ("Built with Llama").

## 4. Conditions

Three weight formats, each exported with `optimum-cli export openvino --task text-generation-with-past` from the same local copy of the weights:

| Condition | Export arguments | Meaning |
| --- | --- | --- |
| FP16 | `--weight-format fp16` | All weights stored in FP16. |
| INT8 | `--weight-format int8` | Weight-only INT8, asymmetric, per output channel (group size -1), all layers (optimum-intel default for int8). |
| INT4 | `--weight-format int4 --group-size 64 --ratio 0.8 --awq` | Weight-only INT4, asymmetric, group size 64; 80% of eligible linear layers in INT4 and the rest in the INT8-asymmetric backup precision (chosen by NNCF's default data-free sensitivity criterion); embeddings and the final projection in INT8-asymmetric; data-free AWQ (no calibration dataset). |

The INT4 parameters are the optimum-intel 2.3.0 default recorded for `meta-llama/Llama-3.1-8B-Instruct` (asym, group size 64, ratio 0.8, AWQ). Because the export runs from a local path, the default is not picked up automatically, so it is passed explicitly. No calibration dataset is supplied (none is approved for download), so NNCF applies its data-free AWQ variant. This is stated as a limitation.

Each weight format is run in two context modes:

- **Retrieved** (primary): context = top-3 retrieved paragraphs.
- **Oracle** (secondary): context = the gold paragraph only. This separates retrieval errors from generation errors.

Total: 6 runs (3 weight formats x 2 context modes).

## 5. Data

- Dataset: SQuAD v1.1, validation split, from `rajpurkar/squad` on Hugging Face (CC BY-SA 4.0). File SHA-256 values are recorded.
- Corpus: all unique `context` strings in the validation split (exact string match), numbered in order of first appearance. A question's gold paragraph is its own `context`.
- Question sample: `numpy.random.default_rng(20261204).permutation(N)` over the N validation rows in dataset order. The first 500 indices are the evaluation sample, in that order. The next 5 indices are the warm-up questions. The selected question ids are written one per line to `sample_ids.txt` (and the warm-up ids to `warmup_ids.txt`) and their SHA-256 is recorded.
- Gold answers: all `answers.text` strings for the question.

## 6. Retriever

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`, run with sentence-transformers on CPU (torch, 8 threads).
- Paragraph and question embeddings are L2-normalised (`normalize_embeddings=True`), float32.
- Index: FAISS `IndexFlatIP` (exact inner product = cosine similarity on normalised vectors).
- Top k = 3. Paragraph embeddings are computed once before the runs (not timed). At question time the question is embedded and searched one question at a time, and this time is included in the end-to-end latency.
- Context = the 3 retrieved paragraphs concatenated in rank order, separated by one blank line (`"\n\n"`).

## 7. Prompt (fixed, identical for all conditions)

Llama 3.1 chat format, as rendered by the model's own chat template with one system message and one user message and the generation prompt added. The exact string given to the tokenizer (special tokens encoded as tokens; no extra BOS is added by the tokenizer) is:

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

You answer questions using only the given context. Reply with the shortest exact phrase copied from the context that answers the question. Do not explain.<|eot_id|><|start_header_id|>user<|end_header_id|>

Context:
{context}

Question: {question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

(The prompt ends with the two newlines after `<|end_header_id|>`.) `{context}` is replaced by the context of section 6 (or the gold paragraph in oracle mode) and `{question}` by the question text with leading/trailing whitespace stripped.

## 8. Generation

- Runtime: `openvino_genai.LLMPipeline` on device `CPU`, property `INFERENCE_NUM_THREADS=8`.
- Greedy decoding (`do_sample=False`), `max_new_tokens=32`; stop on the model's end-of-sequence tokens from `generation_config.json`.
- Prediction = decoded output with special tokens skipped, cut at the first newline, leading/trailing whitespace stripped.
- Same question order in all runs. The 5 warm-up questions are run first in each run and excluded from all metrics.
- Each of the 6 runs is a separate process (so memory figures are per run).

## 9. Metrics

Per question:

- Exact match (EM) and F1: the official SQuAD v1.1 evaluation logic (`normalize_answer`: lower-case, remove punctuation, remove articles a/an/the, collapse whitespace; maximum over all gold answers). Reported x100.
- Gold retrieved: 1 if the gold paragraph is among the top 3 retrieved paragraphs (retrieved mode only).
- Time to first token (TTFT): from openvino-genai `PerfMetrics.get_ttft()`, ms.
- Generated tokens: `PerfMetrics.get_num_generated_tokens()`; input tokens: `get_num_input_tokens()`.
- Decode tokens per second: 1000 / `PerfMetrics.get_tpot()` (mean time per output token after the first). Questions with only 1 generated token have no decode rate and are excluded from this metric; their count is reported.
- End-to-end latency: wall-clock time from receiving the question to having the prediction string (retrieved mode: question embedding + FAISS search + prompt build + tokenisation + generation + decoding; oracle mode: the same without embedding and search), ms.

Per run:

- EM and F1 (means over the 500 questions), recall@3 (mean of gold retrieved).
- TTFT median; decode tokens/s median; latency median and 90th percentile (`numpy.percentile`, linear interpolation).
- Peak resident memory of the process: `resource.getrusage(RUSAGE_SELF).ru_maxrss` at the end of the run (includes the retriever in retrieved mode, and model loading/compilation).
- Model size on disk: total bytes of the exported OpenVINO model directory, and of `openvino_model.bin` alone. SHA-256 of `openvino_model.xml` and `openvino_model.bin` recorded.

## 10. Analysis

- **Primary:** F1 difference INT4 - FP16 and INT8 - FP16 in retrieved mode, with a paired bootstrap 95% confidence interval: resample the 500 question indices with replacement 10,000 times using `numpy.random.default_rng(20261204)`, recompute the mean per-question F1 difference each time, report the 2.5th and 97.5th percentiles.
- **Secondary:** the same for EM; the same F1/EM differences in oracle mode; latency ratios (median latency of INT8 and INT4 divided by FP16, and TTFT and decode tokens/s ratios), reported as point estimates.
- No significance threshold is used to make claims beyond what the intervals show. A CI that contains 0 is reported as "no difference detected at n = 500", not as "no difference".

## 11. Execution order and disk plan

Weights are downloaded once. Then: export INT4, run INT4 retrieved and oracle, record hashes, delete the INT4 IR; then the same for INT8; then FP16. The original weights are kept until all three are done. Heavy steps start only when no other heavy job is running on the VM.

## 12. Outputs

For each run: one JSONL row per question (id, question, gold answers, retrieved paragraph ids, gold-retrieved flag, prediction, EM, F1, TTFT, input and generated tokens, decode tok/s, latency) and a summary JSON. Plus environment info (pip freeze, lscpu, OS), file hashes, logs, the analysis output (`analysis.json`, tables), all saved to `results/`.

## 13. Known limitations (stated in advance)

One CPU, one model, one dataset (extractive QA), one prompt, n = 500, a simple dense retriever, greedy decoding, data-free INT4 compression. The results do not show how other models, tasks, prompts or hardware behave.
