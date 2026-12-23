#!/usr/bin/env python3
"""Build document-level (source, target) rewriting pairs from your own writing.

Takes a directory of your own .txt / .md documents, splits them into clean chunks
(target = your human prose), calls any local OpenAI-compatible LLM (vLLM, llama.cpp,
MLX, Ollama) to draft a neutral/formal source passage capturing every fact, enforces
exact-number and length checks, and writes document-disjoint train/dev JSONL files.

Usage:
  python3 train/build_pairs.py \
    --docs-dir ./my_writing \
    --out-dir ./data/my_voice \
    --llm-url http://127.0.0.1:8000/v1 \
    --llm-model Qwen/Qwen2.5-14B-Instruct
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import httpx

NUM_RE = re.compile(r"(?<![A-Za-z])\d+(?:[.,:/-]\d+)*(?:%|x|ms|s|kb|mb|gb|tb|k|m|b)?\b", re.I)

MIRROR_SYS_PROMPT = (
    "You convert a human-written passage into a clean, neutral, formal draft that preserves "
    "EVERY concrete fact, number, unit, currency, date, proper name, and logical relation. "
    "Rules:\n"
    "1. Preserve every number, date, percentage, and proper noun verbatim.\n"
    "2. Do NOT add new facts, examples, or opinions.\n"
    "3. Rewrite the phrasing and sentence structure into clear, neutral, standard prose.\n"
    "4. Output ONLY the neutral rewritten passage — no preamble, no bullet list unless original has one."
)


def norm_nums(text: str) -> set[str]:
    return {m.group(0).lower().replace(",", "") for m in NUM_RE.finditer(text)}


def chunk_document(text: str, min_words: int = 120, max_words: int = 380) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    buf_w = 0
    for p in paras:
        pw = len(p.split())
        if pw > max_words * 1.4:
            if buf_w >= min_words:
                chunks.append("\n\n".join(buf))
                buf, buf_w = [], 0
            continue
        if buf and buf_w + pw > max_words:
            if buf_w >= min_words:
                chunks.append("\n\n".join(buf))
            buf, buf_w = [p], pw
        else:
            buf.append(p)
            buf_w += pw
    if buf and buf_w >= min_words:
        chunks.append("\n\n".join(buf))
    return chunks


def generate_source_draft(
    client: httpx.Client,
    llm_url: str,
    model: str,
    target_text: str,
    temperature: float = 0.4,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": MIRROR_SYS_PROMPT},
            {"role": "user", "content": target_text},
        ],
        "temperature": temperature,
        "max_tokens": min(1024, max(256, int(len(target_text.split()) * 2.0))),
    }
    r = client.post(f"{llm_url.rstrip('/')}/chat/completions", json=payload, timeout=120.0)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="Build clean (source, target) pairs from your own docs")
    ap.add_argument("--docs-dir", required=True, help="Directory of your own .txt / .md files")
    ap.add_argument("--out-dir", required=True, help="Output directory for train.jsonl and dev.jsonl")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8000/v1", help="Local OpenAI-compatible LLM endpoint")
    ap.add_argument("--llm-model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--dev-ratio", type=float, default=0.08)
    ap.add_argument("--min-words", type=int, default=120)
    ap.add_argument("--max-words", type=int, default=380)
    ap.add_argument("--exact-num-parity", action="store_true", default=True, help="Require exact numeric parity")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    docs = sorted(
        p for p in Path(args.docs_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".md"}
    )
    if not docs:
        raise SystemExit(f"No .txt/.md files found under {args.docs_dir}")

    rng = random.Random(args.seed)
    doc_ids = [str(p.relative_to(args.docs_dir)) for p in docs]
    rng.shuffle(doc_ids)
    n_dev = max(1, int(round(len(doc_ids) * args.dev_ratio))) if len(doc_ids) >= 5 else 0
    dev_docs = set(doc_ids[:n_dev])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    dropped = {"len_ratio": 0, "num_mismatch": 0, "error": 0}

    with httpx.Client() as client:
        for p in docs:
            rel = str(p.relative_to(args.docs_dir))
            text = p.read_text(encoding="utf-8", errors="replace")
            chunks = chunk_document(text, args.min_words, args.max_words)
            for idx, target in enumerate(chunks):
                try:
                    source = generate_source_draft(client, args.llm_url, args.llm_model, target)
                except Exception:
                    dropped["error"] += 1
                    continue
                tw = max(1, len(target.split()))
                sw = len(source.split())
                if not (0.60 <= sw / tw <= 1.50):
                    dropped["len_ratio"] += 1
                    continue
                if args.exact_num_parity and norm_nums(target) != norm_nums(source):
                    dropped["num_mismatch"] += 1
                    continue
                rec = {
                    "id": hashlib.sha256(f"{rel}:{idx}:{target[:80]}".encode("utf-8")).hexdigest()[:16],
                    "doc_id": rel,
                    "source": source,
                    "target": target,
                }
                if rel in dev_docs:
                    dev_rows.append(rec)
                else:
                    train_rows.append(rec)

    (out_dir / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows),
        encoding="utf-8",
    )
    (out_dir / "dev.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev_rows),
        encoding="utf-8",
    )
    print(json.dumps({"train": len(train_rows), "dev": len(dev_rows), "dropped": dropped}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
