"""Protocol helper for plugging external verified pre-2022 human controls into detector evaluation."""
from __future__ import annotations

import hashlib
import random
import re
from collections import Counter, defaultdict
from typing import Any

PRE_LLM_CUTOFF = "2022-11-30"


def _length_bucket(wc: int) -> str:
    if wc < 80:
        return "short"
    if wc < 250:
        return "medium"
    if wc < 600:
        return "long"
    return "very_long"


def _sixgrams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return set(zip(*(toks[i:] for i in range(6)))) if len(toks) >= 6 else set()


def prepare_human_controls(
    raw_controls: list[dict[str, Any]],
    bench: dict[str, dict[str, Any]],
    match_strata: bool = True,
    allow_consented_post_2022: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate and optionally domain/length-match external human control passages.

    Expected input record fields:
      - control_id (or case_id)
      - text (or source_text)
      - canonical_domain
      - provenance_date (YYYY-MM-DD, strictly < 2022-11-30 unless consented post-2022)
      - license (e.g., CC0-1.0, CC-BY-4.0, Public-Domain, Consented-Internal)
      - source_corpus (e.g., pre2022_arxiv, wikipedia_2021, consented_org)
    """
    bench_shas = {r["source_sha256"] for r in bench.values()}
    bench_6g: set[tuple[str, ...]] = set()
    for r in bench.values():
        bench_6g |= _sixgrams(r["source_text"])

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen_shas: set[str] = set()

    for idx, row in enumerate(raw_controls):
        cid = str(row.get("control_id") or row.get("case_id") or f"hc_{idx + 1:04d}")
        text = str(row.get("text") or row.get("source_text") or "").strip()
        if len(text.split()) < 15:
            rejected.append({"control_id": cid, "reason": "too_short_lt_15w"})
            continue

        lic = str(row.get("license") or "").strip()
        if not lic:
            rejected.append({"control_id": cid, "reason": "missing_license"})
            continue

        pdate = str(row.get("provenance_date") or "").strip()
        consented = bool(row.get("consent_verified", False))
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", pdate):
            rejected.append({"control_id": cid, "reason": "invalid_or_missing_provenance_date"})
            continue
        if pdate >= PRE_LLM_CUTOFF and not (allow_consented_post_2022 and consented):
            rejected.append({"control_id": cid, "reason": f"post_cutoff_date({pdate})"})
            continue

        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if sha in seen_shas or sha in bench_shas:
            rejected.append({"control_id": cid, "reason": "duplicate_or_benchmark_collision"})
            continue

        if len(_sixgrams(text) & bench_6g) >= 2:
            rejected.append({"control_id": cid, "reason": "6gram_overlap_with_benchmark"})
            continue

        seen_shas.add(sha)
        wc = len(text.split())
        accepted.append({
            "case_id": cid,
            "schema_version": "2.0",
            "split": "external_human_control",
            "track": "detector_calibration",
            "origin": "verified_external_human",
            "is_human_ground_truth": True,
            "canonical_domain": str(row.get("canonical_domain", "unknown")).strip().lower(),
            "length_bucket": _length_bucket(wc),
            "word_count": wc,
            "provenance_date": pdate,
            "license": lic,
            "source_corpus": str(row.get("source_corpus", "external")).strip(),
            "source_sha256": sha,
            "source_text": text,
        })

    selected = accepted
    if match_strata and accepted and bench:
        rng = random.Random(seed)
        target_counts = Counter((r["canonical_domain"], r["length_bucket"]) for r in bench.values())
        by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for item in accepted:
            by_stratum[(item["canonical_domain"], item["length_bucket"])].append(item)

        matched: list[dict[str, Any]] = []
        for key, items in sorted(by_stratum.items()):
            rng.shuffle(items)
            cap = target_counts.get(key, len(items))
            matched.extend(items[:cap])
        selected = sorted(matched, key=lambda r: r["case_id"])

    return {
        "summary": {
            "input_count": len(raw_controls),
            "accepted_count": len(accepted),
            "selected_count": len(selected),
            "rejected_count": len(rejected),
            "rejected_reasons": dict(Counter(r["reason"] for r in rejected)),
            "by_canonical_domain": dict(sorted(Counter(r["canonical_domain"] for r in selected).items())),
            "by_length_bucket": dict(sorted(Counter(r["length_bucket"] for r in selected).items())),
        },
        "controls": selected,
        "rejected": rejected,
    }
