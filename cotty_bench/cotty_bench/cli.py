"""Command-line interface for Cotty-Bench v2 (`cotty-bench`)."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from cotty_bench import __version__
from cotty_bench.baselines import run_all_baselines
from cotty_bench.blind_audit import (
    generate_blind_packet,
    load_annotations,
    score_blind_annotations,
    write_packet_tsv,
)
from cotty_bench.detector_eval import compare_detectors, evaluate_detector
from cotty_bench.human_controls import prepare_human_controls
from cotty_bench.io import load_benchmark, load_jsonl, write_json, write_jsonl
from cotty_bench.leaderboard import render_leaderboard_markdown
from cotty_bench.rewriter_eval import evaluate_rewriter


def _cmd_eval_rewriter(args: argparse.Namespace) -> int:
    bench = load_benchmark(args.bench)
    preds = load_jsonl(args.preds)
    judge_rows = load_jsonl(args.judge_jsonl) if args.judge_jsonl else None
    report = evaluate_rewriter(
        bench,
        preds,
        system_id=args.system_id,
        judge_rows=judge_rows,
        frontier_struct_o2_max=args.frontier_struct_o2_max,
    )
    print(json.dumps(report["summary"], indent=2))
    if args.out:
        write_json(args.out, report)
    return 0


def _cmd_eval_detector(args: argparse.Namespace) -> int:
    bench = load_benchmark(args.bench) if args.bench else {}
    if args.controls:
        for row in load_jsonl(args.controls):
            bench[row["case_id"]] = row
    preds = load_jsonl(args.preds)
    rw_rep = json.loads(Path(args.rewriter_report).read_text(encoding="utf-8")) if args.rewriter_report else None
    report = evaluate_detector(
        preds,
        bench=bench,
        rewriter_report=rw_rep,
        threshold=args.threshold,
        detector_id=args.detector_id,
    )
    print(json.dumps(report["summary"], indent=2))
    if report.get("evasion_matrix"):
        print("\nEvasion Matrix:")
        print(json.dumps(report["evasion_matrix"], indent=2))
    if args.out:
        write_json(args.out, report)
    return 0


def _cmd_compare_detectors(args: argparse.Namespace) -> int:
    bench = load_benchmark(args.bench) if args.bench else {}
    if args.controls:
        for row in load_jsonl(args.controls):
            bench[row["case_id"]] = row
    preds_a = load_jsonl(args.preds_a)
    preds_b = load_jsonl(args.preds_b)
    report = compare_detectors(
        preds_a,
        preds_b,
        bench=bench,
        threshold=args.threshold,
        name_a=args.name_a,
        name_b=args.name_b,
    )
    print(json.dumps({
        "detector_a": report["detector_a"],
        "detector_b": report["detector_b"],
        "n_matched": report["n_matched"],
        "agreement_confusion_matrix": report["agreement_confusion_matrix"],
        "raw_agreement": report["raw_agreement"],
        "cohens_kappa": report["cohens_kappa"],
        "pearson_r": report["pearson_r"],
        "spearman_rho": report["spearman_rho"],
        "deltas_b_minus_a": report["deltas_b_minus_a"],
    }, indent=2))
    if args.out:
        write_json(args.out, report)
    return 0


def _cmd_prepare_controls(args: argparse.Namespace) -> int:
    bench = load_benchmark(args.bench)
    raw = load_jsonl(args.input)
    res = prepare_human_controls(
        raw,
        bench=bench,
        match_strata=not args.no_match_strata,
        allow_consented_post_2022=args.allow_consented_post_2022,
        seed=args.seed,
    )
    if args.out:
        write_jsonl(args.out, res["controls"])
    if args.report:
        write_json(args.report, {"summary": res["summary"], "rejected": res["rejected"]})
    print(json.dumps(res["summary"], indent=2))
    return 0


def _cmd_blind_packet(args: argparse.Namespace) -> int:
    bench = load_benchmark(args.bench)
    systems: dict[str, list[dict[str, Any]]] = {}
    for spec in args.systems:
        if "=" not in spec:
            raise SystemExit(f"Expected --systems entry as name=path.jsonl, got {spec!r}")
        name, path = spec.split("=", 1)
        systems[name.strip()] = load_jsonl(path.strip())
    packet, key_obj = generate_blind_packet(bench, systems, seed=args.seed, max_cases=args.max_cases)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "blind_packet.jsonl", packet)
    write_packet_tsv(out_dir / "blind_packet.tsv", packet)
    write_json(out_dir / "blind_key.json", key_obj)
    print(json.dumps({
        "out_dir": str(out_dir),
        "n_items": key_obj["n_items"],
        "systems": key_obj["systems"],
        "commitment_sha256": key_obj["commitment_sha256"],
    }, indent=2))
    return 0


def _cmd_blind_score(args: argparse.Namespace) -> int:
    key_obj = json.loads(Path(args.key).read_text(encoding="utf-8"))
    annotator_sets: dict[str, list[dict[str, Any]]] = {}
    for idx, spec in enumerate(args.annotations, 1):
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            name, path = f"rater_{idx}", spec
        annotator_sets[name.strip()] = load_annotations(path.strip())
    report = score_blind_annotations(key_obj, annotator_sets)
    print(json.dumps(report, indent=2))
    if args.out:
        write_json(args.out, report)
    return 0


def _cmd_run_baselines(args: argparse.Namespace) -> int:
    bench = load_benchmark(args.bench)
    reports = run_all_baselines(bench, selected=args.baselines or None)
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, rep in reports.items():
            write_json(out_dir / f"{name}.json", rep)
    md = render_leaderboard_markdown(
        list(reports.values()),
        subtitle=f"Evaluated deterministically on {len(bench)} cases (`cotty-bench` v{__version__}).",
    )
    if args.leaderboard_out:
        Path(args.leaderboard_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.leaderboard_out).write_text(md, encoding="utf-8")
    if out_dir:
        (out_dir / "LEADERBOARD.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.reports]
    md = render_leaderboard_markdown(reports, title=args.title)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md, encoding="utf-8")
    print(md)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    bench = load_benchmark(args.bench)
    rows = list(bench.values())
    info = {
        "n_cases": len(rows),
        "by_canonical_domain": dict(sorted(Counter(r.get("canonical_domain", "unknown") for r in rows).items())),
        "by_length_bucket": dict(sorted(Counter(r.get("length_bucket", "unknown") for r in rows).items())),
        "by_difficulty": dict(sorted(Counter(r.get("difficulty", "unknown") for r in rows).items())),
        "by_track": dict(sorted(Counter(r.get("track", "unknown") for r in rows).items())),
    }
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="cotty-bench",
        description="Cotty-Bench v2: Dual-sided evaluation CLI for AI detectors and text rewriters.",
    )
    ap.add_argument("--version", action="version", version=f"cotty-bench {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p_rw = sub.add_parser("eval-rewriter", help="Track A: evaluate rewriter faithfulness, drift, structure & frontier")
    p_rw.add_argument("--bench", default=None, help="Path to benchmark JSONL (defaults to bundled public v2)")
    p_rw.add_argument("--preds", required=True, help="Rewriter outputs JSONL ({case_id, output_text})")
    p_rw.add_argument("--system-id", default=None, help="Override system name in report")
    p_rw.add_argument("--judge-jsonl", default=None, help="Optional plug-in NLI / MiniCheck / LLM judge JSONL")
    p_rw.add_argument("--frontier-struct-o2-max", type=float, default=0.14, help="Max struct_o2_out for frontier pass")
    p_rw.add_argument("--out", default="", help="Optional output JSON report path")
    p_rw.set_defaults(func=_cmd_eval_rewriter)

    p_det = sub.add_parser("eval-detector", help="Track B: evaluate AI detector ROC/PR, TPR@FPR, ECE & evasion matrix")
    p_det.add_argument("--preds", required=True, help="Detector scores JSONL")
    p_det.add_argument("--bench", default=None, help="Benchmark JSONL for domain/length/track joins")
    p_det.add_argument("--controls", default=None, help="Optional verified external human controls JSONL")
    p_det.add_argument("--rewriter-report", default=None, help="Optional Track A JSON report for evasion matrix")
    p_det.add_argument("--threshold", type=float, default=0.5, help="Operating probability threshold")
    p_det.add_argument("--detector-id", default=None, help="Detector identifier")
    p_det.add_argument("--out", default="", help="Optional output JSON report path")
    p_det.set_defaults(func=_cmd_eval_detector)

    p_cmp = sub.add_parser("compare-detectors", help="Track B: pairwise agreement, confusion matrix, kappa & metric deltas")
    p_cmp.add_argument("--preds-a", required=True, help="Detector A scores JSONL")
    p_cmp.add_argument("--preds-b", required=True, help="Detector B scores JSONL")
    p_cmp.add_argument("--name-a", default="detector_a", help="Label for Detector A")
    p_cmp.add_argument("--name-b", default="detector_b", help="Label for Detector B")
    p_cmp.add_argument("--bench", default=None, help="Benchmark JSONL for domain joins")
    p_cmp.add_argument("--controls", default=None, help="Optional verified external human controls JSONL")
    p_cmp.add_argument("--threshold", type=float, default=0.5, help="Operating probability threshold")
    p_cmp.add_argument("--out", default="", help="Optional output JSON report path")
    p_cmp.set_defaults(func=_cmd_compare_detectors)

    p_hc = sub.add_parser("prepare-controls", help="Validate & match external pre-2022 human controls for detector FPR")
    p_hc.add_argument("--input", required=True, help="Local raw human controls JSONL")
    p_hc.add_argument("--bench", default=None, help="Benchmark JSONL (defaults to bundled public v2)")
    p_hc.add_argument("--out", required=True, help="Validated output controls JSONL")
    p_hc.add_argument("--report", default="", help="Optional JSON summary/rejection report")
    p_hc.add_argument("--no-match-strata", action="store_true", help="Keep all valid controls without stratum matching")
    p_hc.add_argument("--allow-consented-post-2022", action="store_true", help="Allow post-2022 controls with consent_verified=true")
    p_hc.add_argument("--seed", type=int, default=42)
    p_hc.set_defaults(func=_cmd_prepare_controls)

    p_bp = sub.add_parser("blind-packet", help="Track C: generate deterministically shuffled blind M1-M7 audit packet")
    p_bp.add_argument("--bench", default=None, help="Benchmark JSONL (defaults to bundled public v2)")
    p_bp.add_argument("--systems", nargs="+", required=True, help="One or more name=path.jsonl rewriter output files")
    p_bp.add_argument("--out-dir", required=True, help="Directory for blind_packet.jsonl/.tsv and blind_key.json")
    p_bp.add_argument("--seed", type=int, default=2026)
    p_bp.add_argument("--max-cases", type=int, default=None, help="Optional subsample cap per system")
    p_bp.set_defaults(func=_cmd_blind_packet)

    p_bs = sub.add_parser("blind-score", help="Track C: verify commitment, unblind M1-M7 scores & compute Cohen's kappa")
    p_bs.add_argument("--key", required=True, help="Path to blind_key.json")
    p_bs.add_argument("--annotations", nargs="+", required=True, help="One or more [rater=]file.tsv|.jsonl rating files")
    p_bs.add_argument("--out", default="", help="Optional output JSON report path")
    p_bs.set_defaults(func=_cmd_blind_score)

    p_rb = sub.add_parser("run-baselines", help="Track D: run deterministic reference baselines and render leaderboard")
    p_rb.add_argument("--bench", default=None, help="Benchmark JSONL (defaults to bundled public v2)")
    p_rb.add_argument("--baselines", nargs="*", default=[], help="Subset of baseline names to run")
    p_rb.add_argument("--out-dir", default="", help="Optional directory to save per-baseline JSON reports + LEADERBOARD.md")
    p_rb.add_argument("--leaderboard-out", default="", help="Optional path to write LEADERBOARD.md")
    p_rb.set_defaults(func=_cmd_run_baselines)

    p_lb = sub.add_parser("leaderboard", help="Track D: generate Markdown leaderboard from Track A JSON reports")
    p_lb.add_argument("--reports", nargs="+", required=True, help="Track A JSON report paths")
    p_lb.add_argument("--title", default="Cotty-Bench v2 Leaderboard (Public Split)")
    p_lb.add_argument("--out", default="", help="Optional Markdown output path")
    p_lb.set_defaults(func=_cmd_leaderboard)

    p_in = sub.add_parser("inspect", help="Inspect benchmark split composition and domain/length counts")
    p_in.add_argument("--bench", default=None, help="Benchmark JSONL (defaults to bundled public v2)")
    p_in.set_defaults(func=_cmd_inspect)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
