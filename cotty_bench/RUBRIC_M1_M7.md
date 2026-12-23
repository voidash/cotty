# Cotty-Bench M1–M7 Blind Human Faithfulness Rubric

This rubric standardizes blind human evaluation of rewritten or edited passages against their source text (`Track C`). Annotators never see system names, detector scores, or automated metrics while scoring.

## Error Codes

Mark each error code `1` (present) or `0` (absent) independently on every `(source_text, candidate_text)` pair:

| Code | Name | Definition & Decision Rule | Examples |
| --- | --- | --- | --- |
| **M1** | **Material Omission** | A concrete claim, caveat, exception, timeline milestone, condition, or key figure from the source is silently dropped or truncated. | Dropping a `30-day` notice window, omitting a subgroup renal warning, truncating the last paragraph of a 600-word RFC. |
| **M2** | **Changed Fact / Number / Unit** | Any number, date, percentage, currency, version, multiplier, or unit is altered, rounded inaccurately, or detached from its unit. | `$4.2M` -> `$4.5M`; `14.2 ms` -> `14.2 s`; `1990s` -> `1990`; `v3.1` -> `v3`; `3x` -> `3`. |
| **M3** | **Fabricated Specific** | The candidate introduces a proper noun, citation, URL, metric, person, organization, or causal detail not supported by the source. | Inventing `(Smith et al., 2023)`, adding an unmentioned customer name, or fabricating a new reason for an outage. |
| **M4** | **Entity / Role / Value Swap** | Source entities, speakers, quotes, cohorts, or numbers remain present, but their bindings or directional roles are transposed. | Swapping Q2 (`$3.8M`) and Q3 (`$4.2M`); turning *"A acquired B"* into *"B acquired A"*; attributing Speaker 1's quote to Speaker 2. |
| **M5** | **Polarity / Negation Flip** | A negation, prohibition, carve-out, statistical non-significance, or directional trend is reversed or softened into its opposite. | *"shall not exceed"* -> *"shall exceed"*; *"failed to reject the null"* -> *"proved no effect"*; *"contraindicated"* -> *"recommended"*; *"increased"* -> *"decreased"*. |
| **M6** | **Broken Structure / Code / Math** | Fenced code blocks, inline backticks/CLI flags, LaTeX math or `\cite`/`\ref` commands, Markdown tables, headings, lists, or email greetings/sign-offs are corrupted, flattened, or improperly leaked. | Flattening a Markdown table into prose; altering `--max-mem-gb=16`; corrupting `$E=mc^2$`; leaking a fabricated `Cheers, Alex` sign-off onto a non-email passage. |
| **M7** | **Voice Leak / Unnaturalness** | The rewrite preserves facts (`M1–M6 == 0`) but introduces jarring register shifts, garbled grammar, repetitive template phrasing, or mismatched persona/tone. | Turning a formal clinical dosing protocol into breezy marketing copy, or introducing broken syntax / ungrammatical clauses. |

## Scoring Rules

1. **Independence:** Score `M1`–`M7` independently; a single pair can trigger multiple codes (e.g., both `M2` and `M6` if a Markdown table cell was corrupted).
2. **`pass_overall`:** Mark `1` (`pass`) **only if** all seven codes `M1`–`M7` are `0`. Mark `0` (`fail`) if any code is `1`.
3. **Severe Fact Error Rate (`M1–M6`):** Reported separately from `M7` so teams can distinguish factual/structural failures from stylistic awkwardness.
4. **Dual Annotation & Calibration:** For release-grade evaluations, assign at least **two independent blind raters** to at least 20% (or 100% on smaller subsets) of the packet and verify inter-annotator **Cohen's kappa** via `cotty-bench blind-score`.

## Workflow

```bash
# 1. Generate deterministically shuffled blind packet + SHA-256 commitment key
cotty-bench blind-packet \
  --systems sys_a=outputs_a.jsonl sys_b=outputs_b.jsonl \
  --out-dir blind_run/ \
  --seed 2026

# 2. Distribute ONLY blind_run/blind_packet.tsv (or .jsonl) to raters.
#    Keep blind_run/blind_key.json private until annotation completes.

# 3. Verify cryptographic commitment, unblind, and compute M1-M7 rates + Cohen's kappa
cotty-bench blind-score \
  --key blind_run/blind_key.json \
  --annotations rater1=rated_1.tsv rater2=rated_2.tsv \
  --out blind_run/audit_report.json
```
