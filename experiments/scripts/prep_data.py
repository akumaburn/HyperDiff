"""Prep domain data for the HyperDiff experiment.

For each domain: stream rows from the HF dataset, filter, tokenize with the
brain tokenizer, pack into 512-token blocks, split 90/10 stream-order into
train/val with first-120-char hash dedup between the two. Saves .npz files
(int32 token ids) plus a meta.json per domain.

Targets (reduced budget, logged as deviation in RESULTS.md):
  1024 train blocks (524,288 tokens) + 256 val blocks (131,072 tokens).

Run:  .venv/bin/python experiments/scripts/prep_data.py
"""
import json
import hashlib
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments" / "data"
SEQ = 512
N_TRAIN_BLOCKS = 1024
N_VAL_BLOCKS = 256

DOMAINS = {
    # name: (hub id, config, split, text column, row filter description)
    "web": ("allenai/c4", "en", "train", "text",
            "CC-BY-4.0; rows 50..4000 chars"),
    "code": ("ml6team/the-stack-smol-python", None, "train", "content",
             "The Stack (OSS); permissive license filter, 20..8000 chars"),
    "math": ("open-web-math/open-web-math", None, "train", "text",
             "CC0; rows 80..6000 chars"),
    "science": ("gfissore/arxiv-abstracts-2021", None, "train", None,
                "arXiv abstracts (arXiv nonexclusive license)"),
    "dialogue": ("Anthropic/hh-rlhf", None, "train", "chosen",
                 "MIT; chosen side, 80..6000 chars"),
    "legal": ("nguha/legalbench", None, "train", "text",
              "LegalBench text field; 40..4000 chars"),
    "lowres": ("ffatty/plaintext-wikipedia-full-french", None, "train", "text",
               "Wikipedia (CC BY-SA / GFDL); French, 80..6000 chars"),
}
# science column resolved at runtime (probe first row)
TUNE_BLOCKS = 150  # tuning-domain blocks carved from the web stream head


def row_text(row, col):
    if col is None:
        # arxiv-abstracts: try common field names
        for k in ("abstract", "text", "abs"):
            if k in row and isinstance(row[k], str):
                return row[k]
        return None
    v = row.get(col)
    return v if isinstance(v, str) else None


def permissive(row):
    lic = " ".join(row.get("licenses") or [])
    if not lic:
        return False
    bad = ("GPL", "AGPL", "LGPL", "EPL")
    return not any(b in lic.upper() for b in bad)


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    out_dir = DATA
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, (ds, cfg, split, col, desc) in DOMAINS.items():
        ddir = out_dir / name
        ddir.mkdir(exist_ok=True)
        if (ddir / "train.npz").exists() and (ddir / "val.npz").exists():
            print(f"[{name}] already prepared, skipping")
            continue
        it = iter(load_dataset(ds, cfg, streaming=True, split=split)
                  if cfg else load_dataset(ds, streaming=True,
                                           split=split))
        seen = set()
        n_docs = n_skip = 0
        # stream-order split: first 90% of docs -> train, next 10% -> val
        train_target = N_TRAIN_BLOCKS * SEQ * 1.15  # slack for packing waste
        val_target = N_VAL_BLOCKS * SEQ * 1.3
        train_chunks, val_chunks, tune_chunks = [], [], []
        n_train_toks = n_val_toks = 0
        while n_train_toks < train_target or n_val_toks < val_target:
            try:
                row = next(it)
            except StopIteration:
                break
            text = row_text(row, col)
            if text is None or not (50 <= len(text) <= 8000):
                n_skip += 1
                continue
            if name == "code" and not permissive(row):
                n_skip += 1
                continue
            h = hashlib.md5(text[:120].encode()).hexdigest()
            if h in seen:
                n_skip += 1
                continue
            toks = tok(text, add_special_tokens=False)["input_ids"]
            if len(toks) < 32:
                n_skip += 1
                continue
            seen.add(h)
            n_docs += 1
            if n_train_toks < train_target:
                train_chunks.append(toks)
                n_train_toks += len(toks)
                if name == "web" and len(tune_chunks) < TUNE_BLOCKS:
                    tune_chunks.append(toks)
            else:
                val_chunks.append(toks)
                n_val_toks += len(toks)
        # pack chunks into 512-token blocks
        def pack(chunks, n_blocks):
            blocks = []
            cur = []
            for c in chunks:
                cur.extend(c)
                while len(cur) >= SEQ and len(blocks) < n_blocks:
                    blocks.append(cur[:SEQ])
                    cur = cur[SEQ:]
            return blocks

        train_b = pack(train_chunks, N_TRAIN_BLOCKS)
        val_b = pack(val_chunks, N_VAL_BLOCKS)
        tune_b = pack(tune_chunks, TUNE_BLOCKS) if name == "web" else []
        if len(train_b) < N_TRAIN_BLOCKS:
            print(f"[{name}] SHORT: train {len(train_b)}/{N_TRAIN_BLOCKS} "
                  f"(docs={n_docs}, skipped={n_skip})")
        if len(val_b) < N_VAL_BLOCKS:
            print(f"[{name}] SHORT: val {len(val_b)}/{N_VAL_BLOCKS}")
        np.savez_compressed(ddir / "train.npz",
                            ids=np.asarray(train_b, dtype=np.int32))
        np.savez_compressed(ddir / "val.npz",
                            ids=np.asarray(val_b, dtype=np.int32))
        if tune_b:
            np.savez_compressed(ddir / "tune.npz",
                                ids=np.asarray(tune_b, dtype=np.int32))
        meta = {
            "domain": name, "source": ds, "config": cfg, "column": col,
            "filter": desc, "seq_len": SEQ,
            "train_blocks": len(train_b), "val_blocks": len(val_b),
            "train_tokens": len(train_b) * SEQ, "val_tokens": len(val_b) * SEQ,
            "docs_used": n_docs, "docs_skipped": n_skip,
        }
        (ddir / "meta.json").write_text(json.dumps(meta, indent=1))
        summary[name] = meta
        print(f"[{name}] train={len(train_b)} val={len(val_b)} "
              f"docs={n_docs} skipped={n_skip}")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print("done")


if __name__ == "__main__":
    main()
