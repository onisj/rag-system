"""Run one condition (weight format x context mode) of the study (plan v1.0, sections 6-9).

Writes one JSONL row per evaluated question, a warm-up JSONL and a summary JSON.

Usage:
  python run_condition.py --root ~/rag-precision --model-dir ir/int4 --precision int4 \
      --mode retrieved --out results/int4_retrieved [--limit N]
"""
import argparse
import json
import os
import platform
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from squad_eval import score  # noqa: E402

TOP_K = 3
MAX_NEW_TOKENS = 32
THREADS = 8
SYSTEM = ("You answer questions using only the given context. Reply with the shortest exact phrase "
          "copied from the context that answers the question. Do not explain.")
TEMPLATE = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n"
            "{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
            "Context:\n{context}\n\nQuestion: {question}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n")


def build_prompt(context, question):
    return TEMPLATE.format(system=SYSTEM, context=context, question=question.strip())


def vm_rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return float("nan")


def dir_bytes(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)


class Retriever:
    def __init__(self, root, corpus):
        import faiss
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(THREADS)
        faiss.omp_set_num_threads(THREADS)
        self.st = SentenceTransformer(os.path.join(root, "hf/all-MiniLM-L6-v2"), device="cpu")
        emb = np.load(os.path.join(root, "prepared/corpus_emb.npy"))
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        self.corpus = corpus

    def __call__(self, question):
        qe = self.st.encode([question], normalize_embeddings=True, convert_to_numpy=True,
                            show_progress_bar=False).astype(np.float32)
        scores, ids = self.index.search(qe, TOP_K)
        return [int(i) for i in ids[0]], [float(s) for s in scores[0]]


def answer(pipe, tok, cfg, prompt):
    enc = tok.encode(prompt, add_special_tokens=False)
    res = pipe.generate(enc, cfg)
    text = tok.decode(list(res.tokens[0]), skip_special_tokens=True)
    pred = text.split("\n")[0].strip()
    pm = res.perf_metrics
    n_gen = int(pm.get_num_generated_tokens())
    tpot = float(pm.get_tpot().mean)
    return {
        "raw_output": text,
        "prediction": pred,
        "input_tokens": int(pm.get_num_input_tokens()),
        "generated_tokens": n_gen,
        "ttft_ms": float(pm.get_ttft().mean),
        "tpot_ms": tpot,
        "decode_tok_s": (1000.0 / tpot) if (n_gen > 1 and tpot > 0) else None,
        "generate_ms": float(pm.get_generate_duration().mean),
        "first_input_ids": [int(x) for x in np.array(enc.input_ids.data).reshape(-1)[:3]],
    }


def run_one(q, mode, retriever, corpus, pipe, tok, cfg):
    t0 = time.perf_counter()
    if mode == "retrieved":
        pids, sims = retriever(q["question"])
        context = "\n\n".join(corpus[p] for p in pids)
    else:
        pids, sims = [q["gold_pid"]], None
        context = corpus[q["gold_pid"]]
    out = answer(pipe, tok, cfg, build_prompt(context, q["question"]))
    latency_ms = (time.perf_counter() - t0) * 1000.0
    em, f1 = score(out["prediction"], q["answers"])
    row = {
        "id": q["id"], "question": q["question"], "gold_answers": q["answers"],
        "gold_pid": q["gold_pid"], "context_pids": pids, "retrieval_scores": sims,
        "gold_retrieved": (q["gold_pid"] in pids) if mode == "retrieved" else None,
        "prediction": out["prediction"], "raw_output": out["raw_output"], "em": em, "f1": f1,
        "ttft_ms": out["ttft_ms"], "input_tokens": out["input_tokens"],
        "generated_tokens": out["generated_tokens"], "tpot_ms": out["tpot_ms"],
        "decode_tok_s": out["decode_tok_s"], "generate_ms": out["generate_ms"],
        "latency_ms": latency_ms,
    }
    return row, out["first_input_ids"]


def summarise(rows, mode):
    lat = np.array([r["latency_ms"] for r in rows])
    ttft = np.array([r["ttft_ms"] for r in rows])
    dec = np.array([r["decode_tok_s"] for r in rows if r["decode_tok_s"] is not None])
    s = {
        "n": len(rows),
        "em": float(np.mean([r["em"] for r in rows])),
        "f1": float(np.mean([r["f1"] for r in rows])),
        "ttft_ms_median": float(np.median(ttft)),
        "ttft_ms_p90": float(np.percentile(ttft, 90)),
        "decode_tok_s_median": float(np.median(dec)) if len(dec) else None,
        "decode_tok_s_n": int(len(dec)),
        "n_single_token_outputs": int(len(rows) - len(dec)),
        "latency_ms_median": float(np.median(lat)),
        "latency_ms_p90": float(np.percentile(lat, 90)),
        "latency_ms_mean": float(np.mean(lat)),
        "input_tokens_median": float(np.median([r["input_tokens"] for r in rows])),
        "generated_tokens_mean": float(np.mean([r["generated_tokens"] for r in rows])),
        "n_hit_max_new_tokens": int(sum(r["generated_tokens"] >= MAX_NEW_TOKENS for r in rows)),
    }
    if mode == "retrieved":
        s["recall_at_3"] = float(np.mean([1.0 if r["gold_retrieved"] else 0.0 for r in rows]))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--precision", required=True)
    ap.add_argument("--mode", choices=["retrieved", "oracle"], required=True)
    ap.add_argument("--out", required=True, help="output path prefix")
    ap.add_argument("--limit", type=int, default=None, help="smoke test only")
    a = ap.parse_args()

    import openvino as ov
    import openvino_genai as ov_genai

    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(os.path.join(a.root, "prepared/questions.json")) as f:
        qs = json.load(f)
    with open(os.path.join(a.root, "prepared/corpus.json")) as f:
        corpus = json.load(f)
    sample = qs["sample"][: a.limit] if a.limit else qs["sample"]

    t = time.perf_counter()
    retriever = Retriever(a.root, corpus) if a.mode == "retrieved" else None
    retriever_load_s = time.perf_counter() - t
    t = time.perf_counter()
    pipe = ov_genai.LLMPipeline(a.model_dir, "CPU", INFERENCE_NUM_THREADS=THREADS)
    model_load_s = time.perf_counter() - t
    rss_after_load = vm_rss_mb()
    tok = pipe.get_tokenizer()
    cfg = pipe.get_generation_config()
    cfg.max_new_tokens = MAX_NEW_TOKENS
    cfg.do_sample = False

    first_ids = None
    with open(a.out + ".warmup.jsonl", "w") as f:
        for q in qs["warmup"]:
            row, first_ids = run_one(q, a.mode, retriever, corpus, pipe, tok, cfg)
            f.write(json.dumps(row) + "\n")

    rows = []
    with open(a.out + ".jsonl", "w") as f:
        for i, q in enumerate(sample):
            row, _ = run_one(q, a.mode, retriever, corpus, pipe, tok, cfg)
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if (i + 1) % 25 == 0:
                print(f"{time.strftime('%H:%M:%S')} {i + 1}/{len(sample)} "
                      f"F1={np.mean([r['f1'] for r in rows]):.2f}", flush=True)

    summary = {
        "precision": a.precision, "mode": a.mode, "model_dir": os.path.abspath(a.model_dir),
        "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "limit": a.limit,
        **summarise(rows, a.mode),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "rss_after_load_mb": rss_after_load,
        "model_dir_bytes": dir_bytes(a.model_dir),
        "model_bin_bytes": os.path.getsize(os.path.join(a.model_dir, "openvino_model.bin")),
        "model_load_s": model_load_s, "retriever_load_s": retriever_load_s,
        "first_prompt_input_ids": first_ids,
        "settings": {"top_k": TOP_K, "max_new_tokens": MAX_NEW_TOKENS, "threads": THREADS,
                     "do_sample": False, "device": "CPU"},
        "versions": {"openvino": ov.__version__, "openvino_genai": ov_genai.__version__,
                     "python": platform.python_version()},
        "cpu_properties": {
            "INFERENCE_PRECISION_HINT": str(ov.Core().get_property("CPU", "INFERENCE_PRECISION_HINT")),
            "KV_CACHE_PRECISION": str(ov.Core().get_property("CPU", "KV_CACHE_PRECISION")),
        },
    }
    with open(a.out + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
