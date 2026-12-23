"""I/O utilities for loading Cotty-Bench cases, predictions, and reports."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def default_public_bench_path() -> Path:
    """Locate the bundled public v2 JSONL dataset relative to the installed package."""
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir.parent / "data" / "cotty_bench_public_v2.jsonl",
        pkg_dir / "data" / "cotty_bench_public_v2.jsonl",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Could not locate bundled cotty_bench_public_v2.jsonl; pass --bench explicitly."
    )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {p}: {exc}") from exc
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def load_benchmark(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    p = Path(path) if path else default_public_bench_path()
    rows = load_jsonl(p)
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        cid = r["case_id"]
        if cid in out:
            raise ValueError(f"Duplicate case_id {cid!r} in {p}")
        out[cid] = r
    return out
