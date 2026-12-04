"""Paired bootstrap and tables (plan v1.0, section 10).

Usage: python analyze.py RESULTS_DIR
"""
import json
import os
import sys

import numpy as np

SEED = 20261204
B = 10_000
PRECS = ["fp16", "int8", "int4"]
MODES = ["retrieved", "oracle"]


def load(results, p, m):
    with open(os.path.join(results, f"{p}_{m}.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    with open(os.path.join(results, f"{p}_{m}.summary.json")) as f:
        summ = json.load(f)
    return rows, summ


def paired_bootstrap(a, b):
    """Mean of (a - b) with a 95% percentile CI; fresh RNG with the fixed seed per comparison."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci95": [float(lo), float(hi)], "n": int(len(d)), "resamples": B,
            "seed": SEED, "n_better": int((d > 0).sum()), "n_worse": int((d < 0).sum()),
            "n_same": int((d == 0).sum())}


def main(results):
    data = {(p, m): load(results, p, m) for p in PRECS for m in MODES
            if os.path.exists(os.path.join(results, f"{p}_{m}.jsonl"))}
    out = {"summaries": {f"{p}_{m}": s for (p, m), (_, s) in data.items()}, "comparisons": {},
           "ratios": {}}
    for m in MODES:
        if ("fp16", m) not in data:
            continue
        base_rows, base_s = data[("fp16", m)]
        base_ids = [r["id"] for r in base_rows]
        for p in ["int8", "int4"]:
            if (p, m) not in data:
                continue
            rows, s = data[(p, m)]
            assert [r["id"] for r in rows] == base_ids, "question order differs"
            key = f"{p}_minus_fp16_{m}"
            out["comparisons"][key] = {
                "f1": paired_bootstrap([r["f1"] for r in rows], [r["f1"] for r in base_rows]),
                "em": paired_bootstrap([r["em"] for r in rows], [r["em"] for r in base_rows]),
                "prediction_identical_to_fp16": int(sum(r["prediction"] == b["prediction"]
                                                        for r, b in zip(rows, base_rows))),
            }
            out["ratios"][f"{p}_over_fp16_{m}"] = {
                "latency_median": s["latency_ms_median"] / base_s["latency_ms_median"],
                "latency_p90": s["latency_ms_p90"] / base_s["latency_ms_p90"],
                "ttft_median": s["ttft_ms_median"] / base_s["ttft_ms_median"],
                "decode_tok_s_median": s["decode_tok_s_median"] / base_s["decode_tok_s_median"],
                "peak_rss": s["peak_rss_mb"] / base_s["peak_rss_mb"],
                "model_dir_bytes": s["model_dir_bytes"] / base_s["model_dir_bytes"],
            }
    with open(os.path.join(results, "analysis.json"), "w") as f:
        json.dump(out, f, indent=2)

    lines = []
    for m in MODES:
        lines.append(f"### {m}\n")
        lines.append("| Precision | Size on disk (GB) | Peak RSS (GB) | EM | F1 | Recall@3 | TTFT median (ms) "
                     "| Decode tok/s (median) | Latency median (ms) | Latency p90 (ms) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in PRECS:
            if (p, m) not in data:
                continue
            s = data[(p, m)][1]
            rec = f"{100 * s['recall_at_3']:.1f}%" if "recall_at_3" in s else "n/a"
            lines.append(f"| {p.upper()} | {s['model_dir_bytes'] / 1e9:.2f} | {s['peak_rss_mb'] / 1024:.2f} | "
                         f"{s['em']:.2f} | {s['f1']:.2f} | {rec} | {s['ttft_ms_median']:.0f} | "
                         f"{s['decode_tok_s_median']:.2f} | {s['latency_ms_median']:.0f} | "
                         f"{s['latency_ms_p90']:.0f} |")
        lines.append("")
    lines.append("### Paired bootstrap (difference vs FP16, 95% CI, 10,000 resamples)\n")
    lines.append("| Comparison | dF1 | 95% CI | dEM | 95% CI | identical predictions |")
    lines.append("| --- | ---: | --- | ---: | --- | ---: |")
    for k, c in out["comparisons"].items():
        lines.append(f"| {k} | {c['f1']['diff']:+.2f} | [{c['f1']['ci95'][0]:+.2f}, {c['f1']['ci95'][1]:+.2f}] | "
                     f"{c['em']['diff']:+.2f} | [{c['em']['ci95'][0]:+.2f}, {c['em']['ci95'][1]:+.2f}] | "
                     f"{c['prediction_identical_to_fp16']}/{c['f1']['n']} |")
    lines.append("")
    lines.append("### Ratios vs FP16 (point estimates)\n")
    lines.append("| Comparison | latency median | latency p90 | TTFT median | decode tok/s | peak RSS | size |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for k, r in out["ratios"].items():
        lines.append(f"| {k} | {r['latency_median']:.3f} | {r['latency_p90']:.3f} | {r['ttft_median']:.3f} | "
                     f"{r['decode_tok_s_median']:.3f} | {r['peak_rss']:.3f} | {r['model_dir_bytes']:.3f} |")
    with open(os.path.join(results, "tables.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
