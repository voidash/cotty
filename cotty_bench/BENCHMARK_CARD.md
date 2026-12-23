# Cotty-Bench v2 — Benchmark Card (Datasheet)

## 1. Motivation & Dual-Sided Purpose

Existing evaluations in AI text detection and text rewriting suffer from two symmetric blind spots:

1. **Rewriter evaluations gameable by copying or drifting:** Evaluating rewriters solely on detector evasion rewards semantic drift, dropped numbers, inverted negations, and corrupted Markdown/LaTeX. Evaluating rewriters solely on surface preservation rewards verbatim copying.
2. **Detector evaluations decoupled from rewrite faithfulness and register calibration:** Measuring detector recall on raw LLM prose—or on broken, hallucinated rewrites—fails to tell detector builders whether their system catches *meaning-preserving, structurally rewritten* text while keeping false-positive rates (FPR) low on formal, rubric-structured, or concise non-native (L2) English prose.

**Cotty-Bench v2** is an open, Apache-2.0, dual-sided evaluation benchmark and zero-heavy-dependency Python suite designed for **both**:
- **AI detector builders** (commercial and academic teams) measuring ROC-AUC, PR-AUC, TPR@1%FPR, TPR@5%FPR, Brier score, Expected Calibration Error (ECE), per-domain and per-length recall, pairwise detector agreement (`compare-detectors`), and a **Humanizer Evasion Matrix** partitioned by rewrite faithfulness.
- **Rewriter / humanizer builders** measuring deterministic factual faithfulness (exact numbers/units, number-entity proximity binding, polarity/negation/role-swap preservation, novel entities/citations, code/LaTeX/Markdown structure), split phrasing-vs-terminology overlap (`struct_o2_out` vs `term_o2_out`, `o4_out`), a non-gameable **Composite Frontier Score**, and blind human **M1–M7** audits.

## 2. Composition & Split Integrity

Cotty-Bench v2 comprises **400 total synthetic cases** split cleanly into an open public set and a private contamination-resistant holdout:

| Split | Total | v1 Preserved (`v1_case_id`) | v2 New Original | Published? | SHA-256 (prefix) |
| --- | ---: | ---: | ---: | --- | --- |
| **Public (`cotty_bench_public_v2.jsonl`)** | **302** | 239 | 63 | Yes | `2544d3d5694da6a5` |
| **Sealed Holdout** | **98** | 77 | 21 | No (private) | `5838da16e2646037` |
| **Combined** | **400** | 316 | 84 | — | — |

### 10 Canonical Domains (Public Split, `n = 302`)

| Canonical Domain | Public Cases | Examples Covered |
| --- | ---: | --- |
| `technical` | 55 | Systems RFCs, postmortems, API docs, code/YAML/SQL snippets, CLI guides |
| `social` | 47 | Short engineering takes, LinkedIn/X threads, Slack ops warrooms, forum replies |
| `academic` | 42 | LaTeX papers, citations, peer rebuttals, econometrics, theorem proofs |
| `email` | 41 | Executive status updates, vendor quotes, warranty exceptions, HR offers |
| `clinical_science` | 24 | Clinical trials, renal dosing tables, RT-qPCR validation, sepsis bundles |
| `legal_policy` | 24 | SaaS liability caps, double-negative carve-outs, upzoning impact, data governance |
| `business_finance` | 23 | Quarterly board memos, supply-chain reviews, SaaS pricing, M&A notes |
| `news_product` | 21 | Civic transit reporting, hardware reviews, changelogs, recalls, PR bulletins |
| `essay_nonfiction` | 18 | Long-form analytical essays, book critiques, energy & historical essays |
| `creative` | 7 | Flash fiction, dialogue scenes, dramatic monologues, lyrical verse |

### Length Buckets & Structural Coverage (Public Split, `n = 302`)

- **Length distribution:** `short (<80w)`: **58**, `medium (80–249w)`: **208**, `long (250–599w)`: **26**, `very_long (600+w)`: **10** (range 22–966 words, median 119 words, mean 156.6 words).
- **Difficulty tiers:** `standard`: **124**, `dense`: **74**, `adversarial`: **104**.
- **Rich constraint & invariant coverage:** `283` cases with numbers/units (`183` dense `>=5` numbers), `260` with polarity/negation cues, `51` with explicit structured `expected_invariants` (number-entity bindings, directional relations, polarity assertions), `31` with inline code, `8` with fenced code blocks, `11` with Markdown tables, `16` with LaTeX math/commands, `17` with formal citations, `38` with email greetings/sign-offs.

### v2 New Adversarial Suites (84 Total: 63 Public / 21 Sealed)

1. **`v2_longform_multisection` (12 pub / 4 sealed):** Multi-section 535–730w RFCs, postmortems, board memos, clinical trials, and policy briefs preventing short-snippet gaming.
2. **`v2_polarity_role_traps` (15 pub / 5 sealed):** Explicit directional relations (`A acquired B`), reads-vs-writes swaps, double-negative legal carve-outs, statistical null-hypothesis caveats, and clinical contraindications with structured `expected_invariants`.
3. **`v2_number_binding_traps` (12 pub / 4 sealed):** Closely spaced paired metrics (`14.2 ms p50 / 89.4 ms p99`, `$4.2M Q3 vs $3.8M Q2`, `Cohort A n=64 vs Cohort B n=58`, `v2.4 vs v3.1`, `1990s` vs `2010s`) with explicit `number_bindings`.
4. **`v2_structured_code_latex_tables` (12 pub / 4 sealed):** Mixed prose with fenced Python/Bash/SQL/YAML/JSON/Rust/Go/Dockerfile blocks, CLI flags, Markdown tables, inline & display LaTeX, and `\cite`/`\ref`/`\eqref`.
5. **`v2_detector_calibration_stress` (12 pub / 4 sealed, `track: "detector_calibration"`):** Formal rubric abstracts, concise L2-style formal English reports, copy-edited procedural memos, template-constrained compliance notices, and terse release notes designed to stress-test detector calibration.

## 3. Provenance, Licensing & Honest Labeling

- **100% Apache-2.0 Synthetic Corpus:** Every bundled passage in Cotty-Bench v2 is synthetic (`is_human_ground_truth: false`). Zero scraped unlicensed blogs, zero private customer documents, zero real personal data (PII), and zero third-party detector scores are bundled.
- **Honest Provenance for Detector Calibration:** The `v2_detector_calibration_stress` slice is explicitly tagged `origin: "synthetic_detector_stress"` and `is_human_ground_truth: false`. **Synthetic text is never mislabeled as human.**
- **Plugging in Verified External Human Controls for FPR Measurement:** To measure true binary ROC-AUC, PR-AUC, TPR@1%FPR, and TPR@5%FPR without domain or length confounders, detector builders supply their own verified pre-2022 human control corpus (e.g., pre-2022-11-30 CC-BY arXiv abstracts, CC-BY-SA Wikipedia articles, public-domain government documents, or consented organizational writing) via `cotty-bench prepare-controls`. The tool automatically enforces:
  1. Strict `provenance_date < 2022-11-30` (unless `--allow-consented-post-2022` with `consent_verified: true`),
  2. Explicit `license` field presence,
  3. Zero SHA-256 collision and zero `>=2` 6-gram overlap against Cotty-Bench,
  4. Optional stratum matching across `(canonical_domain, length_bucket)`.
- **v1 -> v2 Traceability & Scrubbing Transparency:** All 316 v1 cases retain exact `v1_case_id` (`ub_0001`–`ub_0316`) and `v1_source_sha256`. Internal `orig_id` strings were dropped, two historical geographic proper nouns in `ub_0255` were generalized for release hygiene (`v2_scrub_note`), and one detector brand mention in sealed `ub_0003`'s `trap_tested` metadata was neutralized; all other 314 v1 `source_text` strings are bit-for-bit identical to v1.
- **Split Hygiene:** Verified zero duplicate SHA-256 hashes, zero 8-gram overlap anywhere between public and sealed splits, and zero `>=2` 6-gram overlap between any new v2 case and the opposite split.

## 4. Known Limitations & Recommended Use

- **Deterministic Guards Complement—Not Replace—Human & NLI Audits:** Track A catches numeric drops, unit detaching, binding swaps, novel entities, fabricated citations, obvious polarity/role inversions, and structural corruption deterministically at zero cost. Subtle semantic paraphrases should additionally be audited via the `--judge-jsonl` NLI/LLM hook and Track C's blind human **M1–M7** protocol.
- **English-Only Scope:** All 400 cases are in English (including non-ASCII international entity names and multi-currency symbols).
- **No Contamination Allowed:** Never train models on `cotty_bench_public_v2.jsonl`. Report both public split results and, for official leaderboard submissions, verify non-overfitting against the sealed holdout.
