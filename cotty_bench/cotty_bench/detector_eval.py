"""Track B: AI Detector Evaluation, Calibration, Evasion Matrix & Pairwise Comparison Suite."""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any


def _parse_binary_label(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        if val in (0, 1):
            return int(val)
        return None
    s = str(val).strip().lower()
    if s in {"1", "ai", "synthetic", "generated", "machine", "ai_generated", "ai_draft", "rewritten"}:
        return 1
    if s in {"0", "human", "human_written", "real", "control_human"}:
        return 0
    return None


def compute_roc_auc(y_true: list[int], y_score: list[float]) -> float | None:
    """Exact ROC-AUC via Mann-Whitney U statistic with proper average-rank tie handling."""
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return None
    paired = sorted(zip(y_score, y_true), key=lambda x: x[0])
    n = len(paired)
    rank_sum_pos = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and paired[j + 1][0] == paired[i][0]:
            j += 1
        avg_rank = (i + j + 2) / 2.0  # 1-indexed average rank
        for k in range(i, j + 1):
            if paired[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j + 1
    n_pos = len(pos)
    n_neg = len(neg)
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return round(u / (n_pos * n_neg), 6)


def compute_pr_auc(y_true: list[int], y_score: list[float]) -> float | None:
    """Exact Average Precision (PR-AUC) with tie-group handling."""
    n_pos = sum(1 for y in y_true if y == 1)
    if n_pos == 0 or n_pos == len(y_true):
        return None
    order = sorted(range(len(y_score)), key=lambda i: y_score[i], reverse=True)
    tp = 0
    fp = 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and y_score[order[j + 1]] == y_score[order[i]]:
            j += 1
        for k in range(i, j + 1):
            if y_true[order[k]] == 1:
                tp += 1
            else:
                fp += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j + 1
    return round(ap, 6)


def compute_tpr_at_fpr(y_true: list[int], y_score: list[float], max_fpr: float) -> dict[str, float] | None:
    """Compute highest achievable TPR at operating threshold with FPR <= max_fpr (plus linear interpolation)."""
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = sum(1 for y in y_true if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None

    # Group by unique descending score thresholds
    uniq_scores = sorted(set(y_score), reverse=True)
    points: list[tuple[float, float, float]] = [(0.0, 0.0, float("inf"))]
    tp = 0
    fp = 0
    by_score: dict[float, list[int]] = defaultdict(list)
    for y, s in zip(y_true, y_score):
        by_score[s].append(y)

    for s in uniq_scores:
        for y in by_score[s]:
            if y == 1:
                tp += 1
            else:
                fp += 1
        points.append((fp / n_neg, tp / n_pos, s))

    # Conservative step operating point (strictly FPR <= max_fpr)
    valid = [pt for pt in points if pt[0] <= max_fpr + 1e-12]
    best_step = max(valid, key=lambda pt: pt[1])

    # Interpolated ROC TPR at exact max_fpr
    interp_tpr = best_step[1]
    for idx in range(1, len(points)):
        fpr0, tpr0, _ = points[idx - 1]
        fpr1, tpr1, _ = points[idx]
        if fpr0 <= max_fpr <= fpr1:
            if fpr1 == fpr0:
                interp_tpr = max(tpr0, tpr1)
            else:
                frac = (max_fpr - fpr0) / (fpr1 - fpr0)
                interp_tpr = tpr0 + frac * (tpr1 - tpr0)
            break

    return {
        "tpr": round(best_step[1], 6),
        "tpr_interpolated": round(interp_tpr, 6),
        "achieved_fpr": round(best_step[0], 6),
        "threshold": None if math.isinf(best_step[2]) else round(best_step[2], 6),
    }


def compute_brier_and_ece(y_true: list[int], y_score: list[float], n_bins: int = 10) -> dict[str, float]:
    """Compute Brier score and Expected Calibration Error (ECE) over equal-width bins."""
    n = len(y_true)
    if n == 0:
        return {"brier_score": 0.0, "ece": 0.0}
    brier = sum((p - y) ** 2 for y, p in zip(y_true, y_score)) / n
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        if b == n_bins - 1:
            idxs = [i for i, p in enumerate(y_score) if lo <= p <= hi]
        else:
            idxs = [i for i, p in enumerate(y_score) if lo <= p < hi]
        if not idxs:
            continue
        acc = sum(y_true[i] for i in idxs) / len(idxs)
        conf = sum(y_score[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return {
        "brier_score": round(brier, 6),
        "ece": round(ece, 6),
    }


def compute_cohens_kappa(a_bin: list[int], b_bin: list[int]) -> float | None:
    n = len(a_bin)
    if n == 0:
        return None
    po = sum(1 for a, b in zip(a_bin, b_bin) if a == b) / n
    pa1 = sum(a_bin) / n
    pb1 = sum(b_bin) / n
    pe = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 6)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx < 1e-12 or deny < 1e-12:
        return None
    return round(num / (denx * deny), 6)


def _rank(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _summarize_slice(items: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"n": 0}
    ys = [r["label"] for r in items]
    ps = [r["ai_probability"] for r in items]
    pos = [r for r in items if r["label"] == 1]
    neg = [r for r in items if r["label"] == 0]
    cal = compute_brier_and_ece(ys, ps)
    out: dict[str, Any] = {
        "n": n,
        "n_ai": len(pos),
        "n_human": len(neg),
        "mean_ai_probability": round(statistics.mean(ps), 4),
        "tpr_at_threshold": round(sum(1 for r in pos if r["ai_probability"] >= threshold) / len(pos), 4) if pos else None,
        "fpr_at_threshold": round(sum(1 for r in neg if r["ai_probability"] >= threshold) / len(neg), 4) if neg else None,
        "tpr_at_0_95": round(sum(1 for r in pos if r["ai_probability"] >= 0.95) / len(pos), 4) if pos else None,
        "brier_score": cal["brier_score"],
        "ece": cal["ece"],
    }
    if pos and neg:
        out["roc_auc"] = compute_roc_auc(ys, ps)
        out["pr_auc"] = compute_pr_auc(ys, ps)
        out["tpr_at_1pct_fpr"] = compute_tpr_at_fpr(ys, ps, 0.01)
        out["tpr_at_5pct_fpr"] = compute_tpr_at_fpr(ys, ps, 0.05)
    return out


def evaluate_detector(
    preds: list[dict[str, Any]],
    bench: dict[str, dict[str, Any]] | None = None,
    rewriter_report: dict[str, Any] | None = None,
    threshold: float = 0.5,
    detector_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate AI detector predictions across calibration, ROC/PR, domains, lengths, and rewriter evasion frontier."""
    enriched: list[dict[str, Any]] = []
    for p in preds:
        cid = str(p["case_id"])
        meta = (bench or {}).get(cid, {})
        ai_prob = p.get("ai_probability")
        if ai_prob is None and p.get("human_probability") is not None:
            ai_prob = 1.0 - float(p["human_probability"])
        if ai_prob is None:
            raise ValueError(f"Prediction for {cid} missing ai_probability / human_probability")
        ai_prob = max(0.0, min(1.0, float(ai_prob)))

        lbl = _parse_binary_label(p.get("label"))
        if lbl is None:
            # Infer honest ground truth from benchmark metadata if available:
            # All bundled Cotty-Bench v2 texts are synthetic (is_human_ground_truth == False -> label 1).
            # External verified human controls carry is_human_ground_truth == True -> label 0.
            if "is_human_ground_truth" in meta:
                lbl = 0 if meta["is_human_ground_truth"] else 1
            else:
                raise ValueError(f"Prediction for {cid} missing binary label ('ai'/'human' or 1/0)")

        enriched.append({
            "case_id": cid,
            "system_id": str(p.get("system_id", "source")),
            "label": lbl,
            "ai_probability": ai_prob,
            "human_probability": round(1.0 - ai_prob, 6),
            "verdict": str(p.get("verdict", "ai" if ai_prob >= threshold else "human")),
            "confidence": p.get("confidence"),
            "canonical_domain": str(p.get("canonical_domain") or meta.get("canonical_domain", "unknown")),
            "length_bucket": str(p.get("length_bucket") or meta.get("length_bucket", "unknown")),
            "difficulty": str(p.get("difficulty") or meta.get("difficulty", "standard")),
            "track": str(p.get("track") or meta.get("track", "rewriter_and_detector")),
            "stress_archetype": str(p.get("stress_archetype") or meta.get("stress_archetype", "")),
        })

    if not enriched:
        raise ValueError("No detector predictions provided.")

    summary = _summarize_slice(enriched, threshold=threshold)
    summary["detector_id"] = detector_id or str(preds[0].get("detector_id", "unnamed_detector"))
    summary["operating_threshold"] = threshold
    summary["has_human_controls"] = summary["n_human"] > 0

    def _group(field: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in enriched:
            val = r[field]
            if val:
                buckets[val].append(r)
        return {k: _summarize_slice(v, threshold=threshold) for k, v in sorted(buckets.items())}

    # Humanizer Evasion Matrix: join with Track A rewriter report if supplied!
    evasion_matrix: dict[str, Any] | None = None
    if rewriter_report is not None:
        rw_map = {r["case_id"]: r for r in rewriter_report.get("per_case", [])}
        joined = [(r, rw_map[r["case_id"]]) for r in enriched if r["case_id"] in rw_map and r["label"] == 1]
        if joined:
            def _slice_ev(subset: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
                if not subset:
                    return {"n": 0}
                det_caught = sum(1 for d, _ in subset if d["ai_probability"] >= threshold)
                det_high = sum(1 for d, _ in subset if d["ai_probability"] >= 0.95)
                evaded = len(subset) - det_caught
                return {
                    "n": len(subset),
                    "detector_recall": round(det_caught / len(subset), 4),
                    "detector_recall_at_0_95": round(det_high / len(subset), 4),
                    "rewriter_evasion_rate": round(evaded / len(subset), 4),
                    "mean_ai_probability": round(statistics.mean(d["ai_probability"] for d, _ in subset), 4),
                }

            frontier_sub = [(d, rw) for d, rw in joined if rw.get("frontier_pass")]
            strict_sub = [(d, rw) for d, rw in joined if rw.get("strict_fact_pass")]
            lazy_copy_sub = [(d, rw) for d, rw in joined if rw.get("struct_o2_out", 0.0) > 0.30]
            drifted_sub = [(d, rw) for d, rw in joined if not rw.get("strict_fact_pass")]

            joint_faithful_evasion = sum(
                1 for d, rw in joined if rw.get("frontier_pass") and d["ai_probability"] < threshold
            )
            evasion_matrix = {
                "rewriter_system_id": rewriter_report.get("system_id", "unknown"),
                "n_joined_ai_cases": len(joined),
                "joint_faithful_evasion_frontier_rate": round(joint_faithful_evasion / len(joined), 4),
                "slices": {
                    "all_rewrites": _slice_ev(joined),
                    "frontier_faithful_noncopy": _slice_ev(frontier_sub),
                    "strict_fact_pass": _slice_ev(strict_sub),
                    "lazy_copies_struct_o2_gt_0_30": _slice_ev(lazy_copy_sub),
                    "drifted_fact_fail": _slice_ev(drifted_sub),
                },
            }

    return {
        "schema_version": "2.0",
        "track": "detector_eval",
        "detector_id": summary["detector_id"],
        "summary": summary,
        "by_canonical_domain": _group("canonical_domain"),
        "by_length_bucket": _group("length_bucket"),
        "by_difficulty": _group("difficulty"),
        "by_track": _group("track"),
        "by_stress_archetype": _group("stress_archetype"),
        "evasion_matrix": evasion_matrix,
    }


def compare_detectors(
    preds_a: list[dict[str, Any]],
    preds_b: list[dict[str, Any]],
    bench: dict[str, dict[str, Any]] | None = None,
    threshold: float = 0.5,
    name_a: str = "detector_a",
    name_b: str = "detector_b",
) -> dict[str, Any]:
    """Compare two detectors on matched (case_id, system_id) pairs with confusion matrix, kappa, and deltas."""
    def _key(p: dict[str, Any]) -> tuple[str, str]:
        return (str(p["case_id"]), str(p.get("system_id", "source")))

    map_a = {_key(p): p for p in preds_a}
    map_b = {_key(p): p for p in preds_b}
    shared_keys = sorted(set(map_a) & set(map_b))
    if not shared_keys:
        raise ValueError("No overlapping (case_id, system_id) pairs between the two detector prediction files.")

    matched_a = [map_a[k] for k in shared_keys]
    matched_b = [map_b[k] for k in shared_keys]

    eval_a = evaluate_detector(matched_a, bench=bench, threshold=threshold, detector_id=name_a)
    eval_b = evaluate_detector(matched_b, bench=bench, threshold=threshold, detector_id=name_b)

    probs_a = [float(p["ai_probability"]) for p in matched_a]
    probs_b = [float(p["ai_probability"]) for p in matched_b]
    bin_a = [1 if p >= threshold else 0 for p in probs_a]
    bin_b = [1 if p >= threshold else 0 for p in probs_b]

    both_ai = sum(1 for a, b in zip(bin_a, bin_b) if a == 1 and b == 1)
    a_only = sum(1 for a, b in zip(bin_a, bin_b) if a == 1 and b == 0)
    b_only = sum(1 for a, b in zip(bin_a, bin_b) if a == 0 and b == 1)
    both_human = sum(1 for a, b in zip(bin_a, bin_b) if a == 0 and b == 0)
    n = len(shared_keys)

    # Per-domain disagreement rates
    dom_agree: dict[str, list[int]] = defaultdict(list)
    for k, a, b in zip(shared_keys, bin_a, bin_b):
        dom = str((bench or {}).get(k[0], {}).get("canonical_domain", "unknown"))
        dom_agree[dom].append(1 if a == b else 0)

    def _diff(ka: Any, kb: Any) -> float | None:
        if ka is None or kb is None:
            return None
        return round(float(kb) - float(ka), 6)

    sa, sb = eval_a["summary"], eval_b["summary"]
    t1_a = (sa.get("tpr_at_1pct_fpr") or {}).get("tpr")
    t1_b = (sb.get("tpr_at_1pct_fpr") or {}).get("tpr")

    return {
        "schema_version": "2.0",
        "track": "detector_comparison",
        "detector_a": name_a,
        "detector_b": name_b,
        "n_matched": n,
        "operating_threshold": threshold,
        "agreement_confusion_matrix": {
            "both_ai": both_ai,
            "a_only_ai": a_only,
            "b_only_ai": b_only,
            "both_human": both_human,
        },
        "raw_agreement": round((both_ai + both_human) / n, 6),
        "cohens_kappa": compute_cohens_kappa(bin_a, bin_b),
        "pearson_r": _pearson(probs_a, probs_b),
        "spearman_rho": _pearson(_rank(probs_a), _rank(probs_b)),
        "mean_abs_prob_diff": round(statistics.mean(abs(a - b) for a, b in zip(probs_a, probs_b)), 6),
        "deltas_b_minus_a": {
            "roc_auc": _diff(sa.get("roc_auc"), sb.get("roc_auc")),
            "pr_auc": _diff(sa.get("pr_auc"), sb.get("pr_auc")),
            "tpr_at_1pct_fpr": _diff(t1_a, t1_b),
            "brier_score": _diff(sa.get("brier_score"), sb.get("brier_score")),
            "ece": _diff(sa.get("ece"), sb.get("ece")),
        },
        "agreement_by_domain": {
            dom: round(sum(vals) / len(vals), 4) for dom, vals in sorted(dom_agree.items())
        },
        "summary_a": sa,
        "summary_b": sb,
    }
