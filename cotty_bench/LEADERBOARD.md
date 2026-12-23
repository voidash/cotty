# Cotty-Bench v2 Leaderboard (Public Split)

Evaluated deterministically on 302 cases (`cotty-bench` v2.0.0).

**Composite Frontier Pass** requires simultaneous `strict_fact_pass == True` (zero dropped/added/detached numbers, zero binding swaps, zero novel entities/citations, zero polarity inversions, preserved code/LaTeX/tables/structure, and `0.75 <= word_ratio <= 1.35`) **AND** genuine syntactic rewriting (`struct_o2_out <= 0.14`). Verbatim copying scores `100%` on fact checks but `0.0%` on the Frontier.

| System | N | Struct-O2 (↓) | Term-O2 | O4 Copy (↓) | Word Ratio | Num Recall | Binding OK | Polarity OK | Format OK | Strict Fact Pass | Frontier Pass (↑) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_identity` | 302 | 0.565 | 0.435 | 1.000 | 1.000 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | **0.0%** |
| `baseline_polarity_flip` | 302 | 0.545 | 0.424 | 0.958 | 1.000 | 100.0% | 100.0% | 74.5% | 97.0% | 71.5% | **0.0%** |
| `baseline_number_swap` | 302 | 0.550 | 0.417 | 0.938 | 1.000 | 99.9% | 86.1% | 100.0% | 93.4% | 67.9% | **0.0%** |
| `baseline_format_flatten` | 302 | 0.566 | 0.434 | 1.000 | 1.000 | 90.3% | 100.0% | 100.0% | 68.9% | 50.3% | **0.0%** |
| `baseline_entity_drift` | 302 | 0.508 | 0.387 | 0.902 | 1.101 | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | **0.0%** |
| `baseline_truncation_drift` | 302 | 0.551 | 0.445 | 1.000 | 0.447 | 54.2% | 100.0% | 64.9% | 67.2% | 0.0% | **0.0%** |
| `baseline_number_drop` | 302 | 0.559 | 0.424 | 0.964 | 1.000 | 77.8% | 100.0% | 100.0% | 92.4% | 0.0% | **0.0%** |

## Reference Baseline Notes

- **`baseline_identity`**: Verbatim copy (100% fact retention, 1.00 struct_o2, 0% frontier — proves copying cannot game the frontier)
- **`baseline_polarity_flip`**: Flips negation/prohibition/direction cues (proves polarity_ok catches semantic inversion)
- **`baseline_number_swap`**: Swaps two nearby numbers in-place without dropping digits (proves number-entity proximity binding catches swaps)
- **`baseline_format_flatten`**: Flattens code blocks, tables, headings, lists, and LaTeX (proves format_ok catches structure corruption)
- **`baseline_entity_drift`**: Appends fabricated entity + citation (proves novel_entity & fabricated_citation guards)
- **`baseline_truncation_drift`**: Truncates output to 45% of source length (proves word_ratio & recall gates catch silent truncation)
- **`baseline_number_drop`**: Drops all occurrences of first numeric value (proves exact_num_recall & unit guards catch numeric loss)

---

## Exploratory Commercial Tool Spot-Check (`N = 1`, 194-word structured 8-point list)

> **Honesty & scope note:** This is a **single-passage (`N = 1`) exploratory check** run on December 19, 2026 on one 194-word draft containing an intro plus 8 short bulleted definitions (`Desire`, `Judgment`, `Taste`, `Volition`, `Conviction`, `Responsibility`, `Lived experience`, `Metacognition`). **It is NOT a statistically representative benchmark** and cannot establish general pass rates across domains or lengths. Full multi-domain comparisons require running all 302 public cases above.

Each saved output was evaluated deterministically with `cotty-bench` alongside a single external web-detector check:

| Tool | Words | Word Ratio | Struct-O2 (↓) | Term-O2 | O4 Copy (↓) | Points Kept | Format OK | Novel Ent. | Strict Fact Pass | Frontier Pass | External Detector (N=1) | Observed Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: | :---: | --- |
| `Phrasly` | 195 | 1.01 | 0.032 | 0.000 | 0.005 | 8/8 | Yes | 0 | Yes | **Yes** | 100% Human | Complete 8/8 points |
| `WriteHuman` | 204 | 1.05 | 0.146 | 0.015 | 0.036 | 8/8 | No | 0 | No | No | 100% Human | Complete 8/8 points; flattened bullet markers |
| `Walter Writes` | 202 | 1.04 | 0.239 | 0.074 | 0.145 | 8/8 | Yes | 0 | Yes | No | 0% Human | Complete 8/8 points; high phrasing overlap |
| `StealthWriter (Ghost 5.2 mini)` | 194 | 1.00 | 0.183 | 0.042 | 0.042 | 8/8 | Yes | 2 | No | No | 0% Human | Complete 8/8 points; 2 novel capitalized terms |
| `Grubby AI` | 165 | 0.85 | 0.158 | 0.067 | 0.043 | 8/8* | No | 0 | No | No | 0% Human | Raw output duplicated the list 2× (scored 1 copy) |
| `GPTinf` | 156 | 0.80 | 0.207 | 0.047 | 0.061 | 6/8 | Yes | 2 | No | No | 0% Human | Truncated mid-sentence at point 6 |
| `Humbot` | 120 | 0.62 | 0.277 | 0.050 | 0.120 | 2/8 | No | 0 | No | No | 0% Human | Truncated after point 2 |

**Coverage gaps (stated explicitly):**
- `Cotty v1` has not yet been evaluated on the full 302-case `Cotty-Bench v2` public split (`0/302`).
- No commercial humanizer (`WriteHuman`, `Phrasly`, `Walter Writes`, `StealthWriter`, `Grubby AI`, `GPTinf`, `Humbot`, `StealthGPT`, `Verva`, `Emulate`, `Undetectable`, etc.) has been evaluated across the 302-case `Cotty-Bench v2` split (`0/302`). Community PRs submitting reproducible `eval-rewriter` JSON reports on the 302 public cases are welcome.
