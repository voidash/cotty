"""Render sorted Markdown and JSON leaderboards from Track A rewriter evaluation reports."""
from __future__ import annotations

from typing import Any


def _pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def _f3(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.3f}"


def render_leaderboard_markdown(
    reports: list[dict[str, Any]],
    title: str = "Cotty-Bench v2 Leaderboard (Public Split)",
    subtitle: str | None = None,
) -> str:
    """Format a clean GitHub-Flavored Markdown leaderboard sorted by Composite Frontier Pass."""
    ordered = sorted(
        reports,
        key=lambda r: (
            r["summary"].get("frontier_pass_rate", 0.0),
            r["summary"].get("strict_fact_pass_rate", 0.0),
            -r["summary"].get("median_struct_o2_out", 1.0),
        ),
        reverse=True,
    )

    lines = [f"# {title}", ""]
    if subtitle:
        lines.extend([subtitle, ""])
    lines.extend([
        "**Composite Frontier Pass** requires simultaneous `strict_fact_pass == True` (zero dropped/added/detached numbers, zero binding swaps, zero novel entities/citations, zero polarity inversions, preserved code/LaTeX/tables/structure, and `0.75 <= word_ratio <= 1.35`) **AND** genuine syntactic rewriting (`struct_o2_out <= 0.14`). Verbatim copying scores `100%` on fact checks but `0.0%` on the Frontier.",
        "",
        "| System | N | Struct-O2 (↓) | Term-O2 | O4 Copy (↓) | Word Ratio | Num Recall | Binding OK | Polarity OK | Format OK | Strict Fact Pass | Frontier Pass (↑) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for rep in ordered:
        s = rep["summary"]
        sid = s.get("system_id", rep.get("system_id", "unknown"))
        lines.append(
            f"| `{sid}` | {s.get('n', 0)} | {_f3(s.get('median_struct_o2_out'))} | {_f3(s.get('median_term_o2_out'))} "
            f"| {_f3(s.get('median_o4_out'))} | {_f3(s.get('median_word_ratio'))} | {_pct(s.get('mean_exact_num_recall'))} "
            f"| {_pct(s.get('zero_binding_swap_rate'))} | {_pct(s.get('polarity_ok_rate'))} | {_pct(s.get('format_ok_rate'))} "
            f"| {_pct(s.get('strict_fact_pass_rate'))} | **{_pct(s.get('frontier_pass_rate'))}** |"
        )

    notes = [(r["summary"].get("system_id", ""), r.get("baseline_description", "")) for r in ordered if r.get("baseline_description")]
    if notes:
        lines.extend(["", "## Reference Baseline Notes", ""])
        for sid, desc in notes:
            lines.append(f"- **`{sid}`**: {desc}")

    lines.append("")
    return "\n".join(lines)
