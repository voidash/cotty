# Cotty-Bench v2

**An open, Apache-2.0, dual-sided evaluation benchmark and CLI suite built for BOTH AI detector builders and text rewriter / humanizer builders.**

- **302 public synthetic cases** (`data/cotty_bench_public_v2.jsonl`, 100% traceable to 239 v1 cases + 63 new adversarial v2 cases) + **98 sealed holdout cases** (400 total; sealed split kept private to prevent contamination).
- **Zero heavy dependencies** (`Python >= 3.10` standard library; optional `numpy`/`scipy`).
- **Four integrated evaluation tracks:**
  - **Track A (`eval-rewriter`)** — Deterministic faithfulness, number-entity binding, polarity & role-swap checks, code/LaTeX/Markdown structure preservation, split phrasing-vs-term overlap (`struct_o2_out`, `term_o2_out`, `o4_out`), non-gameable **Composite Frontier Score**, and plug-in NLI / judge hook (`--judge-jsonl`).
  - **Track B (`eval-detector` & `compare-detectors`)** — Standardized detector scoring with exact **ROC-AUC**, **PR-AUC**, **TPR@1%FPR**, **TPR@5%FPR**, **Brier score**, **ECE**, per-domain & per-length recall, **Humanizer Evasion Matrix** (separating faithful non-copying rewrites from lazy copies and drifted outputs), and pairwise detector confusion/kappa comparison.
  - **Track C (`blind-packet` & `blind-score`)** — Deterministically shuffled, SHA-256-committed blind human **M1–M7** audit packets with per-system unblinded error rates and inter-annotator **Cohen's kappa**.
  - **Track D (`run-baselines` & `leaderboard`)** — Deterministic reference baselines proving every evaluator gate and generating sortable Markdown leaderboards.

---

## Why Both Sides Adopt Cotty-Bench v2

### For AI Detector Builders
- **Evaluate evasion where it actually matters:** Join your detector scores with Track A (`--rewriter-report`) to generate the **Humanizer Evasion Matrix**—distinguishing recall on *faithful, structurally rewritten* frontier outputs (`strict_fact_pass == True` and `struct_o2_out <= 0.14`) from lazy near-copies or hallucinated drift.
- **Diagnose calibration and slice weaknesses:** Get exact ROC-AUC, PR-AUC, TPR@1%FPR, TPR@5%FPR, Brier score, and ECE broken down across **10 canonical domains**, **4 length buckets (`short` through `600+w` `very_long`)**, and a dedicated **`detector_calibration` stress slice** (formal rubrics, concise L2-style formal English, procedural memos, compliance templates).
- **Honest FPR controls without licensing risk:** Bundled synthetic texts are honestly labeled (`is_human_ground_truth: false`). Plug in your own verified pre-2022 CC-BY / CC0 / public-domain / consented human corpus with `cotty-bench prepare-controls` to enforce pre-2022 provenance, zero 6-gram benchmark overlap, and domain/length stratum matching.
- **Head-to-head model iteration:** Use `cotty-bench compare-detectors` to compare detector versions or architectures on matched pairs with confusion matrices, Cohen's kappa, Spearman/Pearson correlation, and per-domain disagreement hotspots.

### For Rewriter & Humanizer Builders
- **Impossible to game by copying OR drifting:** `baseline_identity` (verbatim copy) achieves `100.0%` on `strict_fact_pass` yet **`0.0%`** on the **Composite Frontier** (`strict_fact_pass == True` AND `struct_o2_out <= 0.14` AND `0.75 <= word_ratio <= 1.35`).
- **Catches subtle real-world regressions automatically:** Handles `1,500` vs `1500`, `$4.2M` vs `$4.2 million`, `2.5%` vs `2.5 percent`, `1990s`, `v3.1`, `3x`, number-entity swaps (`Q2` vs `Q3`, `p50` vs `p99`, `Cohort A` vs `Cohort B`), polarity/negation/role inversions (`shall not exceed`, `failed to reject the null`, `A acquired B`), novel entities/citations, leaked sign-offs, and fenced code / CLI flags / LaTeX / Markdown tables.
- **Audit-ready human evaluation:** Spin up SHA-256-committed blind **M1–M7** rating packets in one command (`cotty-bench blind-packet`) and verify inter-annotator Cohen's kappa (`cotty-bench blind-score`).

---

## Installation

```bash
pip install -e .
# With pytest for running the verification suite:
pip install -e ".[dev]"
```

---

## Quickstart CLI Examples

### 1. Inspect the Public Benchmark (302 cases)
```bash
cotty-bench inspect
```

### 2. Track A — Evaluate a Rewriter (`eval-rewriter`)
Produce a JSONL matching [`schemas/rewriter_output.schema.json`](schemas/rewriter_output.schema.json) (`{"case_id": "ub_0005", "output_text": "..."}`):
```bash
cotty-bench eval-rewriter \
  --preds my_rewriter_outputs.jsonl \
  --system-id my_rewriter_v1 \
  --out reports/my_rewriter_v1.json

# Optional: merge external NLI / MiniCheck / LLM faithfulness judge scores
cotty-bench eval-rewriter \
  --preds my_rewriter_outputs.jsonl \
  --judge-jsonl my_nli_scores.jsonl \
  --out reports/my_rewriter_v1_judged.json
```

### 3. Track B — Evaluate & Compare AI Detectors (`eval-detector` / `compare-detectors`)
Produce a JSONL matching [`schemas/detector_score.schema.json`](schemas/detector_score.schema.json):
```json
{"case_id": "ub_0005", "system_id": "my_rewriter_v1", "label": "ai", "ai_probability": 0.91, "human_probability": 0.09, "verdict": "ai", "confidence": "high"}
```

```bash
# Optional: validate & domain/length-match your verified pre-2022 human controls
cotty-bench prepare-controls \
  --input my_pre2022_human_raw.jsonl \
  --out controls_matched.jsonl

# Evaluate detector ROC-AUC, PR-AUC, TPR@1%/5% FPR, Brier, ECE & Humanizer Evasion Matrix
cotty-bench eval-detector \
  --preds detector_scores.jsonl \
  --bench data/cotty_bench_public_v2.jsonl \
  --controls controls_matched.jsonl \
  --rewriter-report reports/my_rewriter_v1.json \
  --detector-id my_detector_v2 \
  --out reports/detector_v2.json

# Compare two detectors head-to-head
cotty-bench compare-detectors \
  --preds-a det_v1.jsonl --name-a det_v1 \
  --preds-b det_v2.jsonl --name-b det_v2 \
  --bench data/cotty_bench_public_v2.jsonl \
  --out reports/det_v1_vs_v2.json
```

### 4. Track C — Blind Human M1–M7 Faithfulness Audit (`blind-packet` / `blind-score`)
See [`RUBRIC_M1_M7.md`](RUBRIC_M1_M7.md) for full annotation guidelines.
```bash
cotty-bench blind-packet \
  --systems sys_a=outputs_a.jsonl sys_b=outputs_b.jsonl \
  --out-dir blind_audit/ \
  --seed 2026

cotty-bench blind-score \
  --key blind_audit/blind_key.json \
  --annotations rater1=blind_audit/rater1.tsv rater2=blind_audit/rater2.tsv \
  --out blind_audit/unblinded_report.json
```

### 5. Track D — Run Reference Baselines & Generate Leaderboard
```bash
cotty-bench run-baselines --out-dir reports/baselines --leaderboard-out LEADERBOARD.md
cotty-bench leaderboard --reports reports/my_rewriter_v1.json reports/baselines/baseline_identity.json --out LEADERBOARD.md
```

---

## Documentation & Schemas

- [`BENCHMARK_CARD.md`](BENCHMARK_CARD.md) — Full Datasheet, domain/length composition, honest provenance policy, and calibration protocol.
- [`RUBRIC_M1_M7.md`](RUBRIC_M1_M7.md) — Blind human faithfulness evaluation rubric (`M1`–`M7`).
- [`LEADERBOARD.md`](LEADERBOARD.md) — Reference baseline results on the 302-case public split.
- [`schemas/`](schemas/) — JSON Schemas for benchmark cases, rewriter outputs, and detector score records.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
