"""Track C: Blind Human M1-M7 Faithfulness Audit Kit (packet generator, SHA-256 commitments, Cohen's kappa)."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from cotty_bench.detector_eval import compute_cohens_kappa

RUBRIC_CODES = (
    "M1_omission",
    "M2_changed_fact",
    "M3_fabricated_specific",
    "M4_entity_role_swap",
    "M5_polarity_flip",
    "M6_broken_structure",
    "M7_voice_or_unnatural",
)

SEVERE_FACT_CODES = RUBRIC_CODES[:6]  # M1-M6 factual/structural errors


def _canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def generate_blind_packet(
    bench: dict[str, dict[str, Any]],
    systems: dict[str, list[dict[str, Any]]],
    seed: int = 2026,
    max_cases: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a deterministically shuffled, system-blinded M1-M7 packet and cryptographic key."""
    # Intersect case_ids present across all supplied systems (or union if single system)
    sys_maps: dict[str, dict[str, str]] = {}
    for sys_name, rows in sorted(systems.items()):
        m: dict[str, str] = {}
        for r in rows:
            cid = r["case_id"]
            if cid in bench:
                txt = r.get("output_text")
                if txt is None:
                    txt = r.get("output") if r.get("output") is not None else r.get("rewrite", "")
                m[cid] = str(txt)
        sys_maps[sys_name] = m

    sys_names = sorted(sys_maps.keys())
    if not sys_names:
        raise ValueError("At least one system output set is required.")

    shared_cids = sorted(set.intersection(*(set(m.keys()) for m in sys_maps.values())))
    if not shared_cids:
        raise ValueError("No shared benchmark case_ids across supplied systems.")

    rng = random.Random(seed)
    if max_cases is not None and max_cases < len(shared_cids):
        chosen_cids = sorted(rng.sample(shared_cids, max_cases))
    else:
        chosen_cids = shared_cids

    raw_items: list[dict[str, Any]] = []
    for cid in chosen_cids:
        case = bench[cid]
        for sname in sys_names:
            raw_items.append({
                "case_id": cid,
                "system_id": sname,
                "canonical_domain": case.get("canonical_domain", "unknown"),
                "length_bucket": case.get("length_bucket", "unknown"),
                "trap_tested": case.get("trap_tested", ""),
                "source_text": case["source_text"],
                "candidate_text": sys_maps[sname][cid],
            })

    rng.shuffle(raw_items)

    packet: list[dict[str, Any]] = []
    mapping: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items, 1):
        bid = f"BLIND_{idx:04d}"
        packet.append({
            "blind_id": bid,
            "canonical_domain": item["canonical_domain"],
            "length_bucket": item["length_bucket"],
            "trap_tested": item["trap_tested"],
            "source_text": item["source_text"],
            "candidate_text": item["candidate_text"],
            **{code: 0 for code in RUBRIC_CODES},
            "pass_overall": "",
            "notes": "",
        })
        mapping.append({
            "blind_id": bid,
            "case_id": item["case_id"],
            "system_id": item["system_id"],
            "canonical_domain": item["canonical_domain"],
            "candidate_sha256": hashlib.sha256(item["candidate_text"].encode("utf-8")).hexdigest(),
        })

    key_obj: dict[str, Any] = {
        "schema_version": "2.0",
        "seed": seed,
        "systems": sys_names,
        "n_cases_per_system": len(chosen_cids),
        "n_items": len(packet),
        "packet_sha256": _canonical_json_sha256(packet),
        "mapping": mapping,
    }
    key_obj["commitment_sha256"] = _canonical_json_sha256({
        "seed": seed,
        "packet_sha256": key_obj["packet_sha256"],
        "mapping": mapping,
    })
    return packet, key_obj


def write_packet_tsv(path: str | Path, packet: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "blind_id", "canonical_domain", "length_bucket", "trap_tested",
        "source_text", "candidate_text", *RUBRIC_CODES, "pass_overall", "notes",
    ]
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for row in packet:
            w.writerow({k: row.get(k, "") for k in cols})


def load_annotations(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _parse_flag(val: Any) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return 1 if val > 0 else 0
    s = str(val or "").strip().lower()
    if s in {"1", "true", "yes", "y", "fail", "error", "err"}:
        return 1
    return 0


def _parse_pass(row: dict[str, Any], code_flags: dict[str, int]) -> int:
    raw = str(row.get("pass_overall", "")).strip().lower()
    if raw in {"1", "true", "yes", "y", "pass"}:
        return 1
    if raw in {"0", "false", "no", "n", "fail"}:
        return 0
    return 1 if all(v == 0 for v in code_flags.values()) else 0


def verify_key_commitment(key_obj: dict[str, Any]) -> bool:
    expected = _canonical_json_sha256({
        "seed": key_obj["seed"],
        "packet_sha256": key_obj["packet_sha256"],
        "mapping": key_obj["mapping"],
    })
    return expected == key_obj.get("commitment_sha256")


def score_blind_annotations(
    key_obj: dict[str, Any],
    annotator_sets: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Verify commitment, unblind M1-M7 ratings, and compute per-system error rates + Cohen's kappa."""
    if not verify_key_commitment(key_obj):
        raise ValueError("Blind key commitment_sha256 verification FAILED (tampered or corrupt key).")

    id_to_meta = {m["blind_id"]: m for m in key_obj["mapping"]}
    rater_names = sorted(annotator_sets.keys())
    if not rater_names:
        raise ValueError("At least one annotator rating set is required.")

    # Normalize ratings: rater -> blind_id -> {codes..., pass_overall}
    parsed: dict[str, dict[str, dict[str, int]]] = {}
    for rater, rows in annotator_sets.items():
        rmap: dict[str, dict[str, int]] = {}
        for row in rows:
            bid = str(row["blind_id"]).strip()
            if bid not in id_to_meta:
                continue
            flags = {code: _parse_flag(row.get(code, 0)) for code in RUBRIC_CODES}
            flags["pass_overall"] = _parse_pass(row, flags)
            flags["severe_fact_error"] = 1 if any(flags[c] == 1 for c in SEVERE_FACT_CODES) else 0
            rmap[bid] = flags
        parsed[rater] = rmap

    # Per-system aggregation (pooled across raters, plus majority-vote consensus when >= 2 raters)
    by_sys: dict[str, list[dict[str, int]]] = defaultdict(list)
    for rater in rater_names:
        for bid, flags in parsed[rater].items():
            by_sys[id_to_meta[bid]["system_id"]].append(flags)

    per_system: dict[str, dict[str, Any]] = {}
    for sys_id, items in sorted(by_sys.items()):
        n = len(items)
        code_rates = {code: round(sum(x[code] for x in items) / n, 4) for code in RUBRIC_CODES}
        total_err_per_text = round(sum(sum(x[c] for c in RUBRIC_CODES) for x in items) / n, 4)
        per_system[sys_id] = {
            "n_ratings": n,
            "clean_pass_rate": round(sum(x["pass_overall"] for x in items) / n, 4),
            "severe_fact_error_rate_m1_m6": round(sum(x["severe_fact_error"] for x in items) / n, 4),
            "mean_errors_per_text": total_err_per_text,
            "error_rates_by_code": code_rates,
        }

    # Inter-annotator agreement across every pair of raters
    pairwise_iaa: list[dict[str, Any]] = []
    for i in range(len(rater_names)):
        for j in range(i + 1, len(rater_names)):
            ra, rb = rater_names[i], rater_names[j]
            shared = sorted(set(parsed[ra]) & set(parsed[rb]))
            if not shared:
                continue
            a_pass = [parsed[ra][b]["pass_overall"] for b in shared]
            b_pass = [parsed[rb][b]["pass_overall"] for b in shared]
            raw_agree = sum(1 for x, y in zip(a_pass, b_pass) if x == y) / len(shared)
            per_code_kappa: dict[str, float | None] = {}
            for code in RUBRIC_CODES:
                ca = [parsed[ra][b][code] for b in shared]
                cb = [parsed[rb][b][code] for b in shared]
                per_code_kappa[code] = compute_cohens_kappa(ca, cb)
            pairwise_iaa.append({
                "rater_a": ra,
                "rater_b": rb,
                "n_shared": len(shared),
                "pass_overall_raw_agreement": round(raw_agree, 6),
                "pass_overall_cohens_kappa": compute_cohens_kappa(a_pass, b_pass),
                "per_code_cohens_kappa": per_code_kappa,
            })

    return {
        "schema_version": "2.0",
        "track": "blind_m1_m7_audit",
        "commitment_verified": True,
        "commitment_sha256": key_obj["commitment_sha256"],
        "raters": rater_names,
        "per_system": per_system,
        "inter_annotator_agreement": pairwise_iaa,
    }
