"""Build the corpus, draw the question sample and embed the corpus (plan v1.0, sections 5-6).

Usage: python prepare.py ROOT   (ROOT = ~/rag-precision on the VM)
"""
import hashlib
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

SEED = 20261204
N_SAMPLE = 500
N_WARMUP = 5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(root):
    out = os.path.join(root, "prepared")
    os.makedirs(out, exist_ok=True)
    table = pq.read_table(os.path.join(root, "data/squad/plain_text/validation-00000-of-00001.parquet"))
    rows = table.to_pylist()

    corpus, pid_of = [], {}
    for r in rows:
        if r["context"] not in pid_of:
            pid_of[r["context"]] = len(corpus)
            corpus.append(r["context"])

    perm = np.random.default_rng(SEED).permutation(len(rows))
    sample_idx = perm[:N_SAMPLE].tolist()
    warmup_idx = perm[N_SAMPLE:N_SAMPLE + N_WARMUP].tolist()

    def q(i):
        r = rows[i]
        return {"row": int(i), "id": r["id"], "question": r["question"],
                "answers": list(r["answers"]["text"]), "gold_pid": pid_of[r["context"]]}

    sample = [q(i) for i in sample_idx]
    warmup = [q(i) for i in warmup_idx]
    with open(os.path.join(out, "sample_ids.txt"), "w") as f:
        f.write("".join(x["id"] + "\n" for x in sample))
    with open(os.path.join(out, "warmup_ids.txt"), "w") as f:
        f.write("".join(x["id"] + "\n" for x in warmup))
    with open(os.path.join(out, "questions.json"), "w") as f:
        json.dump({"sample": sample, "warmup": warmup}, f)
    with open(os.path.join(out, "corpus.json"), "w") as f:
        json.dump(corpus, f)

    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(8)
    st = SentenceTransformer(os.path.join(root, "hf/all-MiniLM-L6-v2"), device="cpu")
    emb = st.encode(corpus, batch_size=64, normalize_embeddings=True,
                    convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    np.save(os.path.join(out, "corpus_emb.npy"), emb)

    info = {
        "n_validation_rows": len(rows),
        "n_unique_paragraphs": len(corpus),
        "n_sample": len(sample),
        "n_warmup": len(warmup),
        "seed": SEED,
        "embedding_shape": list(emb.shape),
        "sha256": {name: sha256(os.path.join(out, name)) for name in
                   ["sample_ids.txt", "warmup_ids.txt", "questions.json", "corpus.json", "corpus_emb.npy"]},
    }
    with open(os.path.join(out, "prepare_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
