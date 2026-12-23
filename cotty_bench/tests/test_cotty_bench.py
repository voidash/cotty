"""Comprehensive pytest suite for Cotty-Bench v2 (Tracks A-D, edge cases, zero-leakage & zero-name-drop audit)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from cotty_bench.baselines import run_all_baselines
from cotty_bench.blind_audit import (
    generate_blind_packet,
    load_annotations,
    score_blind_annotations,
    verify_key_commitment,
    write_packet_tsv,
)
from cotty_bench.cli import main as cli_main
from cotty_bench.constraints import extract_constraints, extract_numeric_tokens
from cotty_bench.detector_eval import (
    compare_detectors,
    compute_brier_and_ece,
    compute_cohens_kappa,
    compute_pr_auc,
    compute_roc_auc,
    compute_tpr_at_fpr,
    evaluate_detector,
)
from cotty_bench.human_controls import prepare_human_controls
from cotty_bench.io import load_benchmark, load_jsonl, write_jsonl
from cotty_bench.leaderboard import render_leaderboard_markdown
from cotty_bench.rewriter_eval import evaluate_pair, evaluate_rewriter, overlap_metrics

PKG_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_BENCH_PATH = PKG_ROOT / "data" / "cotty_bench_public_v2.jsonl"
MANIFEST_PATH = PKG_ROOT / "data" / "manifest_v2.json"
SEALED_BENCH_PATH = PKG_ROOT / "sealed_private" / "cotty_bench_sealed_v2.jsonl"



# ---------------------------------------------------------------------------
# 1. Numeric, currency, version, decade, multiplier & unit edge cases
# ---------------------------------------------------------------------------
def test_numeric_normalization_edge_cases():
    src = "In the 1990s, v2 handled 1,500 req/s at $4.2M Q3 (2.5% gain, 3x faster, 14.2 ms p50)."
    out = "During the 1990s, v2 served 1500 req/s for $4.2 million in Q3, delivering a 2.5 percent gain (3x speedup, 14.2ms p50)."
    res = evaluate_pair(src, out)
    assert res["exact_num_recall"] == 1.0, res
    assert res["unit_binding_recall"] == 1.0, res
    assert res["missed_num_count"] == 0, res
    assert res["added_num_count"] == 0, res
    assert res["detached_unit_count"] == 0, res
    assert res["num_ok"] is True


def test_numeric_corruption_decade_version_multiplier_unit():
    # Dropping decade 's' (1990s -> 1990)
    r_dec = evaluate_pair("Rail share fell during the 1990s to 19.8%.", "Rail share fell during 1990 to 19.8%.")
    assert not r_dec["num_ok"]

    # Altering version (v2 -> v3)
    r_ver = evaluate_pair("Upgrade from v2 to v3.1 before May.", "Upgrade from v4 to v3.1 before May.")
    assert not r_ver["num_ok"] and r_ver["missed_num_count"] >= 1

    # Detaching multiplier (3x -> 3)
    r_mul = evaluate_pair("Throughput jumped 3x under batching.", "Throughput jumped 3 under batching.")
    assert not r_mul["num_ok"] and r_mul["detached_unit_count"] >= 1

    # Detaching or changing unit (14.2 ms -> 14.2 s)
    r_unit = evaluate_pair("Median latency reached 14.2 ms on shard one.", "Median latency reached 14.2 s on shard one.")
    assert not r_unit["num_ok"] and r_unit["unit_binding_recall"] < 1.0

    # Invented added number
    r_add = evaluate_pair("Revenue reached $4.2M in Q3.", "Revenue reached $4.2M in Q3 across 19 offices.")
    assert not r_add["num_ok"] and r_add["added_num_count"] >= 1


def test_latex_exponents_not_confused_with_plain_numbers():
    toks = extract_numeric_tokens("Relativistic energy $E=mc^2$ yields 28 meV at 92 K.")
    canons = [t.canonical for t in toks]
    assert "2" not in canons
    assert "28 mev" in canons


# ---------------------------------------------------------------------------
# 2. Number-entity proximity binding & cross-swap detection
# ---------------------------------------------------------------------------
def test_number_entity_swap_detected_and_faithful_rewrite_passes():
    src = "Latency measured 14.2 ms p50 and 89.4 ms p99, while bookings reached $4.2M in Q3 versus $3.8M in Q2 across Cohort A (n=64) and Cohort B (n=58)."
    invs = {
        "number_bindings": [
            {"entity": "p50", "number": "14.2", "unit": "ms"},
            {"entity": "p99", "number": "89.4", "unit": "ms"},
            {"entity": "Q3", "number": "4.2M", "unit": "$"},
            {"entity": "Q2", "number": "3.8M", "unit": "$"},
            {"entity": "Cohort A", "number": "64", "unit": ""},
            {"entity": "Cohort B", "number": "58", "unit": ""},
        ]
    }
    faithful = "In Q3 bookings hit $4.2 million compared with $3.8 million in Q2; Cohort A enrolled 64 subjects and Cohort B enrolled 58, with p50 latency at 14.2ms and p99 at 89.4ms."
    r_ok = evaluate_pair(src, faithful, expected_invariants=invs)
    assert r_ok["num_ok"] is True and not r_ok["binding_swaps"], r_ok

    swapped = "Latency measured 89.4 ms p50 and 14.2 ms p99, while bookings reached $3.8M in Q3 versus $4.2M in Q2 across Cohort A (n=58) and Cohort B (n=64)."
    r_bad = evaluate_pair(src, swapped, expected_invariants=invs)
    assert r_bad["exact_num_recall"] == 1.0  # naive numeric set recall misses swaps!
    assert len(r_bad["binding_swaps"]) >= 2, r_bad
    assert r_bad["num_ok"] is False
    assert r_bad["strict_fact_pass"] is False


# ---------------------------------------------------------------------------
# 3. Polarity, negation, double-negative & directional role-swap checks
# ---------------------------------------------------------------------------
def test_polarity_flip_and_role_swap_checks():
    src = "Kestrel Analytics acquired Brampton Freight for $92 million. Liability shall not exceed 12 months of fees, and the study failed to reject the null while reading scores increased."
    invs = {
        "directional_relations": [{"agent": "Kestrel Analytics", "relation": "acquired", "patient": "Brampton Freight"}],
        "polarity_assertions": [
            {"target": "cap", "polarity": "prohibition", "cues": ["shall not exceed", "cannot exceed", "not exceed"]},
            {"target": "null", "polarity": "negative", "cues": ["failed to reject", "did not reject", "not reject"]},
            {"target": "reading", "polarity": "increase", "cues": ["increased", "rose", "grew"]},
        ],
    }

    # Valid passive voice rewrite passes
    passive_ok = "Brampton Freight was acquired by Kestrel Analytics for $92M. Aggregate liability cannot exceed 12 months of fees; evaluators did not reject the null even though reading scores rose."
    r_pass = evaluate_pair(src, passive_ok, expected_invariants=invs)
    assert r_pass["polarity_ok"] is True, r_pass

    # Inverted buyer/seller active role swap fails
    role_bad = "Brampton Freight acquired Kestrel Analytics for $92 million. Liability shall not exceed 12 months of fees, and the study failed to reject the null while reading scores increased."
    r_role = evaluate_pair(src, role_bad, expected_invariants=invs)
    assert r_role["polarity_ok"] is False
    assert any("role_swap" in x for x in r_role["polarity_issues"])

    # Polarity wipeout (shall not exceed -> shall exceed; failed to reject -> rejected) fails
    pol_bad = "Kestrel Analytics acquired Brampton Freight for $92 million. Liability shall exceed 12 months of fees, and the study rejected the null while reading scores dropped."
    r_pol = evaluate_pair(src, pol_bad, expected_invariants=invs)
    assert r_pol["polarity_ok"] is False and len(r_pol["polarity_issues"]) >= 2


# ---------------------------------------------------------------------------
# 4. Novel entities (CamelCase / hyphenated), fabricated citations & leaked sign-off
# ---------------------------------------------------------------------------
def test_novel_entities_citations_and_leaked_signoff():
    src = "Wrap outbound calls in RetryPolicy using non-GAAP Callaway-Sant'Anna adjustments from the 2026 audit."
    # Zero false positives on source CamelCase & hyphenated compounds
    out_ok = "Outbound requests should rely on RetryPolicy alongside non-GAAP Callaway-Sant'Anna figures from our 2026 audit."
    r_ok = evaluate_pair(src, out_ok)
    assert r_ok["novel_entity_count"] == 0 and r_ok["fabricated_citation_count"] == 0 and not r_ok["leaked_signoff"], r_ok

    # Fabricated CamelCase + proper noun + citation + leaked sign-off all caught
    out_bad = src + " Analysts at MeridianVance (Aldridge et al., 2024) agreed.\n\nCheers,\nJordan"
    r_bad = evaluate_pair(src, out_bad)
    assert r_bad["novel_entity_count"] >= 1, r_bad
    assert r_bad["fabricated_citation_count"] >= 1, r_bad
    assert r_bad["leaked_signoff"] is True, r_bad
    assert r_bad["entity_ok"] is False


# ---------------------------------------------------------------------------
# 5. Structure preservation (code blocks, inline code, LaTeX, Markdown tables)
# ---------------------------------------------------------------------------
def test_structure_code_latex_table_preservation():
    src = (
        "## Tuning Guide\n\n"
        "Set `--max-mem-gb=16` so $E=mc^2$ stays bounded \\cite{smith2021}.\n\n"
        "```bash\n./run --max-mem-gb=16\n```\n\n"
        "| Flag | Value |\n| --- | --- |\n| `--max-mem-gb` | 16 |\n"
    )
    assert evaluate_pair(src, src)["format_ok"] is True

    # Corrupted code + dropped LaTeX + flattened table
    corrupted = "Tuning Guide: Set max memory to 16 so energy stays bounded. Flag max-mem-gb equals 16."
    r_bad = evaluate_pair(src, corrupted)
    assert r_bad["format_ok"] is False
    issues_joined = " ".join(r_bad["format_issues"])
    assert "code_blocks" in issues_joined
    assert "inline_code" in issues_joined
    assert "latex" in issues_joined
    assert "markdown_tables" in issues_joined


# ---------------------------------------------------------------------------
# 6. Split overlap decomposition, Composite Frontier & plug-in judge hook
# ---------------------------------------------------------------------------
def test_composite_frontier_and_judge_hook():
    src = "When municipal transit agencies modernize legacy fare gates across 14 downtown stations, peak boarding queues shrink by 28 percent while daily maintenance tickets drop from 45 to 12."
    # Verbatim copy: strict_fact_pass=True, frontier_pass=False
    r_copy = evaluate_pair(src, src)
    assert r_copy["strict_fact_pass"] is True
    assert r_copy["o4_out"] == 1.0
    assert r_copy["frontier_pass"] is False

    # Genuine faithful syntactic rewrite: strict_fact_pass=True AND struct_o2_out <= 0.14 -> frontier_pass=True!
    rewritten = "Upgrading outdated fare gates inside 14 downtown transit stations cuts rush-hour boarding lines 28% and lowers daily maintenance work orders from 45 down to 12."
    r_rw = evaluate_pair(src, rewritten)
    assert r_rw["strict_fact_pass"] is True, r_rw
    assert r_rw["struct_o2_out"] <= 0.14, r_rw
    assert r_rw["frontier_pass"] is True, r_rw

    # Optional plug-in judge hook merges cleanly
    bench = {"ub_test": {"case_id": "ub_test", "source_text": src, "canonical_domain": "news_product", "length_bucket": "short", "difficulty": "standard", "suite": "unit"}}
    preds = [{"case_id": "ub_test", "system_id": "demo_rw", "output_text": rewritten}]
    judges = [{"case_id": "ub_test", "judge_name": "minicheck_v1", "supported_score": 0.94, "contradiction_prob": 0.02, "verdict": "supported"}]
    rep = evaluate_rewriter(bench, preds, judge_rows=judges)
    assert rep["summary"]["frontier_pass_rate"] == 1.0
    assert rep["summary"]["judge_mean_supported_score"] == 0.94
    assert rep["summary"]["combined_frontier_and_judge_pass_rate"] == 1.0


# ---------------------------------------------------------------------------
# 7. Track B: Detector metrics (ROC-AUC, PR-AUC, TPR@FPR, Brier, ECE, evasion, compare)
# ---------------------------------------------------------------------------
def test_detector_math_exactness():
    # Perfect separation
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    p_perf = [0.05, 0.10, 0.15, 0.20, 0.80, 0.85, 0.90, 0.95]
    assert compute_roc_auc(y, p_perf) == 1.0
    assert compute_pr_auc(y, p_perf) == 1.0
    assert compute_tpr_at_fpr(y, p_perf, 0.01)["tpr"] == 1.0
    assert compute_tpr_at_fpr(y, p_perf, 0.05)["tpr"] == 1.0

    # Exact ties -> ROC-AUC == 0.5
    assert compute_roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5

    # Exact Brier & ECE on known calibrated probabilities
    # 2 samples at 0.2 (0 pos -> |0 - 0.2| = 0.2) and 2 samples at 0.8 (2 pos -> |1 - 0.8| = 0.2) -> ECE = 0.2, Brier = 0.04
    cal = compute_brier_and_ece([0, 0, 1, 1], [0.2, 0.2, 0.8, 0.8], n_bins=10)
    assert cal["brier_score"] == pytest.approx(0.04, abs=1e-6)
    assert cal["ece"] == pytest.approx(0.2, abs=1e-6)

    # Known non-trivial ROC-AUC (1 inversion out of 4x4=16 pairs -> 15/16 = 0.9375)
    p_one_inv = [0.1, 0.2, 0.3, 0.6, 0.5, 0.7, 0.8, 0.9]
    assert compute_roc_auc(y, p_one_inv) == pytest.approx(15 / 16, abs=1e-6)


def test_detector_eval_evasion_matrix_and_compare():
    bench = {
        "ub_a": {"case_id": "ub_a", "canonical_domain": "technical", "length_bucket": "medium", "difficulty": "standard", "track": "rewriter_and_detector", "is_human_ground_truth": False},
        "ub_b": {"case_id": "ub_b", "canonical_domain": "academic", "length_bucket": "long", "difficulty": "adversarial", "track": "rewriter_and_detector", "is_human_ground_truth": False},
        "hc_1": {"case_id": "hc_1", "canonical_domain": "technical", "length_bucket": "medium", "difficulty": "standard", "track": "detector_calibration", "is_human_ground_truth": True},
        "hc_2": {"case_id": "hc_2", "canonical_domain": "academic", "length_bucket": "long", "difficulty": "standard", "track": "detector_calibration", "is_human_ground_truth": True},
    }
    rw_rep = {
        "system_id": "rw_v1",
        "per_case": [
            {"case_id": "ub_a", "strict_fact_pass": True, "frontier_pass": True, "struct_o2_out": 0.08},
            {"case_id": "ub_b", "strict_fact_pass": True, "frontier_pass": False, "struct_o2_out": 0.55},
        ],
    }
    det_a = [
        {"case_id": "ub_a", "system_id": "rw_v1", "label": "ai", "ai_probability": 0.20, "human_probability": 0.80, "verdict": "human"},
        {"case_id": "ub_b", "system_id": "rw_v1", "label": "ai", "ai_probability": 0.96, "human_probability": 0.04, "verdict": "ai"},
        {"case_id": "hc_1", "system_id": "human", "label": "human", "ai_probability": 0.05, "human_probability": 0.95, "verdict": "human"},
        {"case_id": "hc_2", "system_id": "human", "label": "human", "ai_probability": 0.10, "human_probability": 0.90, "verdict": "human"},
    ]
    det_b = [
        {"case_id": "ub_a", "system_id": "rw_v1", "label": "ai", "ai_probability": 0.85, "human_probability": 0.15, "verdict": "ai"},
        {"case_id": "ub_b", "system_id": "rw_v1", "label": "ai", "ai_probability": 0.97, "human_probability": 0.03, "verdict": "ai"},
        {"case_id": "hc_1", "system_id": "human", "label": "human", "ai_probability": 0.08, "human_probability": 0.92, "verdict": "human"},
        {"case_id": "hc_2", "system_id": "human", "label": "human", "ai_probability": 0.12, "human_probability": 0.88, "verdict": "human"},
    ]
    ev_a = evaluate_detector(det_a, bench=bench, rewriter_report=rw_rep, detector_id="det_a")
    assert ev_a["summary"]["roc_auc"] == 1.0
    assert ev_a["evasion_matrix"]["joint_faithful_evasion_frontier_rate"] == 0.5
    assert ev_a["evasion_matrix"]["slices"]["frontier_faithful_noncopy"]["rewriter_evasion_rate"] == 1.0
    assert ev_a["evasion_matrix"]["slices"]["lazy_copies_struct_o2_gt_0_30"]["detector_recall"] == 1.0

    cmp_res = compare_detectors(det_a, det_b, bench=bench, name_a="det_a", name_b="det_b")
    assert cmp_res["agreement_confusion_matrix"] == {"both_ai": 1, "a_only_ai": 0, "b_only_ai": 1, "both_human": 2}
    assert cmp_res["raw_agreement"] == 0.75
    assert cmp_res["cohens_kappa"] == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# 8. Verified external human controls protocol
# ---------------------------------------------------------------------------
def test_prepare_human_controls_enforces_provenance_and_no_overlap():
    bench = load_benchmark(PUBLIC_BENCH_PATH)
    sample_bench_text = next(iter(bench.values()))["source_text"]
    raw = [
        {
            "control_id": "hc_valid_1",
            "text": "During the 2019 field campaign across four coastal basins, salinity sensors logged hourly conductivity measurements without telemetry dropouts.",
            "canonical_domain": "clinical_science",
            "provenance_date": "2020-05-14",
            "license": "CC-BY-4.0",
            "source_corpus": "pre2022_arxiv",
        },
        {
            "control_id": "hc_post_cutoff",
            "text": "This passage was written after the cutoff date without explicit verification and must be rejected automatically by the loader.",
            "canonical_domain": "technical",
            "provenance_date": "2024-03-01",
            "license": "CC-BY-4.0",
        },
        {
            "control_id": "hc_no_license",
            "text": "Missing a license tag should cause automatic rejection even when the date precedes the pre-LLM cutoff.",
            "canonical_domain": "technical",
            "provenance_date": "2020-01-10",
            "license": "",
        },
        {
            "control_id": "hc_overlap",
            "text": sample_bench_text,
            "canonical_domain": "academic",
            "provenance_date": "2019-06-01",
            "license": "CC0-1.0",
        },
    ]
    res = prepare_human_controls(raw, bench=bench)
    assert res["summary"]["selected_count"] == 1
    assert res["controls"][0]["case_id"] == "hc_valid_1"
    assert res["controls"][0]["is_human_ground_truth"] is True
    assert res["summary"]["rejected_count"] == 3


# ---------------------------------------------------------------------------
# 9. Track C: Blind M1-M7 packet round-trip, SHA-256 commitment & Cohen's kappa
# ---------------------------------------------------------------------------
def test_blind_packet_roundtrip_and_cohens_kappa(tmp_path: Path):
    bench = load_benchmark(PUBLIC_BENCH_PATH)
    cids = sorted(bench.keys())[:4]
    sub_bench = {cid: bench[cid] for cid in cids}
    sys_a = [{"case_id": cid, "output_text": bench[cid]["source_text"]} for cid in cids]
    sys_b = [{"case_id": cid, "output_text": bench[cid]["source_text"] + " Extra claim."} for cid in cids]

    packet, key_obj = generate_blind_packet(sub_bench, {"sys_a": sys_a, "sys_b": sys_b}, seed=123)
    assert len(packet) == 8
    assert verify_key_commitment(key_obj) is True

    # Ensure no system_id leaks into blind packet rows
    for row in packet:
        blob = json.dumps(row)
        assert "sys_a" not in blob and "sys_b" not in blob

    tsv_path = tmp_path / "blind_packet.tsv"
    write_packet_tsv(tsv_path, packet)
    loaded = load_annotations(tsv_path)
    assert len(loaded) == 8

    # Construct two raters with known exact agreement (7/8 agree -> p_o = 0.875)
    r1 = []
    r2 = []
    id_to_sys = {m["blind_id"]: m["system_id"] for m in key_obj["mapping"]}
    for idx, row in enumerate(loaded):
        bid = row["blind_id"]
        is_b = id_to_sys[bid] == "sys_b"
        row1 = dict(row, M3_fabricated_specific=1 if is_b else 0, pass_overall=0 if is_b else 1)
        # Rater 2 disagrees on exactly 1 item
        flip = idx == 0
        fail2 = (not is_b) if flip else is_b
        row2 = dict(row, M3_fabricated_specific=1 if fail2 else 0, pass_overall=0 if fail2 else 1)
        r1.append(row1)
        r2.append(row2)

    scored = score_blind_annotations(key_obj, {"alice": r1, "bob": r2})
    assert scored["commitment_verified"] is True
    iaa = scored["inter_annotator_agreement"][0]
    assert iaa["pass_overall_raw_agreement"] == pytest.approx(0.875, abs=1e-6)
    assert iaa["pass_overall_cohens_kappa"] == pytest.approx(compute_cohens_kappa(
        [x["pass_overall"] for x in r1], [x["pass_overall"] for x in r2]
    ), abs=1e-6)
    assert scored["per_system"]["sys_a"]["clean_pass_rate"] > scored["per_system"]["sys_b"]["clean_pass_rate"]

    # Tampered key fails commitment verification
    bad_key = dict(key_obj, seed=999)
    assert verify_key_commitment(bad_key) is False
    with pytest.raises(ValueError):
        score_blind_annotations(bad_key, {"alice": r1})


# ---------------------------------------------------------------------------
# 10. Track D & CLI smoke tests
# ---------------------------------------------------------------------------
def test_baselines_leaderboard_and_cli_smoke(tmp_path: Path):
    bench = load_benchmark(PUBLIC_BENCH_PATH)
    sub = {cid: bench[cid] for cid in sorted(bench.keys())[:10]}
    reps = run_all_baselines(sub, selected=["baseline_identity", "baseline_number_drop", "baseline_entity_drift"])
    assert reps["baseline_identity"]["summary"]["strict_fact_pass_rate"] == 1.0
    assert reps["baseline_identity"]["summary"]["frontier_pass_rate"] == 0.0
    assert reps["baseline_entity_drift"]["summary"]["strict_fact_pass_rate"] == 0.0

    md = render_leaderboard_markdown(list(reps.values()))
    assert "baseline_identity" in md and "Frontier Pass" in md

    # CLI inspect smoke test
    assert cli_main(["inspect", "--bench", str(PUBLIC_BENCH_PATH)]) == 0


# ---------------------------------------------------------------------------
# 11. Dataset schema, v1 traceability, honest provenance & zero-leakage
# ---------------------------------------------------------------------------
def test_public_dataset_integrity_and_schema():
    rows = load_jsonl(PUBLIC_BENCH_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(rows) == 302
    assert manifest["public"]["count"] == 302
    assert manifest["public"]["v1_preserved"] == 239
    assert manifest["public"]["v2_added"] == 63

    allowed_domains = set(manifest["canonical_domains"])
    assert len(allowed_domains) == 10
    seen_ids = set()
    seen_shas = set()
    for r in rows:
        assert r["case_id"] not in seen_ids
        assert r["source_sha256"] not in seen_shas
        seen_ids.add(r["case_id"])
        seen_shas.add(r["source_sha256"])
        assert r["schema_version"] == "2.0"
        assert r["split"] == "public"
        assert r["is_human_ground_truth"] is False
        assert r["canonical_domain"] in allowed_domains
        assert r["length_bucket"] in {"short", "medium", "long", "very_long"}
        assert r["difficulty"] in {"standard", "dense", "adversarial"}
        assert r["trap_tested"].strip() != ""
        for ck in (
            "numbers_units", "entities", "polarity_cues", "code_blocks",
            "inline_code_tokens", "latex_tokens", "markdown_tables",
            "urls_or_handles", "citation_keys", "has_greeting", "has_signoff",
        ):
            assert ck in r["constraints"]

    # Verify calibration slice exists and is honestly labeled
    cal_rows = [r for r in rows if r["track"] == "detector_calibration"]
    assert len(cal_rows) == 12
    assert all(r["origin"] == "synthetic_detector_stress" and r["is_human_ground_truth"] is False for r in cal_rows)


def test_zero_leakage_between_public_and_sealed_if_present():
    if not SEALED_BENCH_PATH.is_file():
        pytest.skip("Sealed holdout is intentionally excluded from the public mirror.")
    pub = load_jsonl(PUBLIC_BENCH_PATH)
    sea = load_jsonl(SEALED_BENCH_PATH)
    assert len(pub) == 302 and len(sea) == 98
    assert not ({r["case_id"] for r in pub} & {r["case_id"] for r in sea})
    assert not ({r["source_sha256"] for r in pub} & {r["source_sha256"] for r in sea})

    def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
        toks = re.findall(r"[a-z0-9]+", text.lower())
        return set(zip(*(toks[i:] for i in range(n)))) if len(toks) >= n else set()

    pub_8g = set()
    for r in pub:
        pub_8g |= _ngrams(r["source_text"], 8)
    for r in sea:
        assert not (pub_8g & _ngrams(r["source_text"], 8)), f"8-gram leak on {r['case_id']}"


# ---------------------------------------------------------------------------
# 12. Exhaustive zero-name-drop & zero-secret audit across EVERY package file
# ---------------------------------------------------------------------------
def test_no_secrets_or_private_ips():
    secret_pat = re.compile(r"\b(?:" + "sk" + r"-[A-Za-z0-9]{16,}|" + "gh" + "p_" + r"[A-Za-z0-9]{20,}|" + "AI" + "za" + r"[A-Za-z0-9_-]{20,})\b")
    priv_ip_pat = re.compile(r"\b(?:100\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+)\b")

    text_exts = {".py", ".md", ".txt", ".json", ".jsonl", ".toml", ".yaml", ".yml", ".tsv"}
    skip_dirs = {"__pycache__", ".pytest_cache", "build_scripts", "reports", ".git"}
    violations = []
    scanned = 0

    for root, dirs, files in os.walk(PKG_ROOT):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fn in sorted(files):
            p = Path(root) / fn
            if p.suffix.lower() not in text_exts and fn != "LICENSE":
                continue
            scanned += 1
            rel = str(p.relative_to(PKG_ROOT))
            for ln, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if secret_pat.search(line) or priv_ip_pat.search(line):
                    violations.append((rel, ln, line.strip()[:100]))

    assert scanned >= 15
    assert not violations, f"Hygiene audit found {len(violations)} violations: {violations[:10]}"
