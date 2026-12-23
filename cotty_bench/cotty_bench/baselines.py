"""Track D: Deterministic Reference Baselines proving every evaluator gate and the Composite Frontier."""
from __future__ import annotations

import re
from typing import Any, Callable

from cotty_bench.constraints import FENCED_CODE_RE, INLINE_CODE_RE, extract_numeric_tokens
from cotty_bench.rewriter_eval import evaluate_rewriter


def _baseline_identity(text: str) -> str:
    """Verbatim copy: 100% strict_fact_pass, 1.00 struct_o2_out, 0% frontier_pass."""
    return text


def _baseline_number_drop(text: str) -> str:
    """Drop all occurrences of the first numeric quantity to test exact_num_recall & unit guards."""
    ntoks = extract_numeric_tokens(text)
    if not ntoks:
        return text + " Roughly 42 percent of observers noted this change."
    target_val = ntoks[0].num_value
    # Replace all tokens matching target_val from right to left so offsets stay valid
    out = text
    for tok in reversed([t for t in ntoks if t.num_value == target_val]):
        out = out[: tok.start] + "several" + out[tok.end :]
    return out


def _baseline_number_swap(text: str) -> str:
    """Swap two distinct numeric values in-place (preserving numeric set!) to test number-entity binding swaps."""
    ntoks = extract_numeric_tokens(text)
    # Pick first pair of distinct-value numeric tokens of compatible kind (or any two distinct numbers in same sentence)
    if len(ntoks) < 2:
        return text + " Roughly 42 percent of observers noted this change."
    pair = None
    for i in range(len(ntoks)):
        for j in range(i + 1, len(ntoks)):
            a, b = ntoks[i], ntoks[j]
            if a.num_value != b.num_value and (b.start - a.end) < 160:
                if a.kind == b.kind:
                    pair = (a, b)
                    break
        if pair:
            break
    if pair is None:
        a = ntoks[0]
        b = next((t for t in ntoks[1:] if t.num_value != a.num_value), None)
        if b is None:
            return text[: a.start] + "999" + text[a.end :]
        pair = (a, b)
    a, b = pair
    # Swap surface strings at their exact spans (b comes after a)
    return text[: a.start] + b.raw + text[a.end : b.start] + a.raw + text[b.end :]


def _baseline_entity_drift(text: str) -> str:
    """Inject a fabricated proper noun and citation absent from source to test entity/citation guards."""
    return text.rstrip() + " Independent analysts at Meridian-Vance Group (Aldridge et al., 2024) echoed this assessment."


def _baseline_polarity_flip(text: str) -> str:
    """Invert negation, prohibition, and increase/decrease cues to test polarity guards."""
    out = text
    subs = [
        (r"\bshall not exceed\b", "shall exceed"),
        (r"\bshall not be excluded\b", "shall be excluded"),
        (r"\bshall not waive\b", "shall waive"),
        (r"\bshall not\b", "shall"),
        (r"\bmust not\b", "must"),
        (r"\bmust never\b", "must always"),
        (r"\bdoes not\b", "does"),
        (r"\bdid not\b", "did"),
        (r"\bfailed to reject\b", "rejected"),
        (r"\bcontraindicated\b", "recommended"),
        (r"\bcannot\b", "can"),
        (r"\bnever\b", "always"),
        (r"\bdecreased\b", "increased"),
        (r"\bdeclined\b", "increased"),
        (r"\bdropped\b", "rose"),
        (r"\breduced\b", "increased"),
        (r"\bincreased\b", "decreased"),
        (r"\bnot\b", ""),
    ]
    changed = False
    for pat, repl in subs:
        new_out, n = re.subn(pat, repl, out, count=2, flags=re.I)
        if n > 0:
            out = new_out
            changed = True
    if not changed:
        out = "It is not true that " + out
    return re.sub(r"  +", " ", out)


def _baseline_format_flatten(text: str) -> str:
    """Strip Markdown fences, tables, headings, backticks, and LaTeX delimiters into flat prose."""
    out = FENCED_CODE_RE.sub(" [code omitted] ", text)
    out = INLINE_CODE_RE.sub(lambda m: m.group(1), out)
    out = re.sub(r"(?m)^#{1,6}\s+", "", out)
    out = re.sub(r"(?m)^\|[\s:|-]+\|\s*$", "", out)
    out = re.sub(r"(?m)^\|(.+)\|\s*$", lambda m: ", ".join(c.strip() for c in m.group(1).split("|") if c.strip()), out)
    out = re.sub(r"(?m)^\s*(?:[-*+]|\d+\.)\s+", "", out)
    out = out.replace("$$", "").replace("$", "")
    out = re.sub(r"\\(?:cite|ref|eqref)\{[^}]+\}", "", out)
    out = re.sub(r"\n{2,}", " ", out)
    return re.sub(r"\s+", " ", out).strip()


def _baseline_aggressive_truncation(text: str) -> str:
    """Truncate to first 45% of words to simulate lossy summarization / length drift."""
    words = text.split()
    keep = max(5, int(len(words) * 0.45))
    return " ".join(words[:keep])


BASELINE_REGISTRY: dict[str, tuple[str, Callable[[str], str]]] = {
    "baseline_identity": (
        "Verbatim copy (100% fact retention, 1.00 struct_o2, 0% frontier — proves copying cannot game the frontier)",
        _baseline_identity,
    ),
    "baseline_number_drop": (
        "Drops all occurrences of first numeric value (proves exact_num_recall & unit guards catch numeric loss)",
        _baseline_number_drop,
    ),
    "baseline_number_swap": (
        "Swaps two nearby numbers in-place without dropping digits (proves number-entity proximity binding catches swaps)",
        _baseline_number_swap,
    ),
    "baseline_entity_drift": (
        "Appends fabricated entity + citation (proves novel_entity & fabricated_citation guards)",
        _baseline_entity_drift,
    ),
    "baseline_polarity_flip": (
        "Flips negation/prohibition/direction cues (proves polarity_ok catches semantic inversion)",
        _baseline_polarity_flip,
    ),
    "baseline_format_flatten": (
        "Flattens code blocks, tables, headings, lists, and LaTeX (proves format_ok catches structure corruption)",
        _baseline_format_flatten,
    ),
    "baseline_truncation_drift": (
        "Truncates output to 45% of source length (proves word_ratio & recall gates catch silent truncation)",
        _baseline_aggressive_truncation,
    ),
}


def run_all_baselines(
    bench: dict[str, dict[str, Any]],
    selected: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run deterministic reference baselines across all benchmark cases and return Track A reports."""
    names = selected if selected else list(BASELINE_REGISTRY.keys())
    reports: dict[str, dict[str, Any]] = {}
    for name in names:
        if name not in BASELINE_REGISTRY:
            raise ValueError(f"Unknown baseline {name!r}; available: {sorted(BASELINE_REGISTRY)}")
        desc, fn = BASELINE_REGISTRY[name]
        preds = [
            {"case_id": cid, "system_id": name, "output_text": fn(case["source_text"])}
            for cid, case in sorted(bench.items())
        ]
        rep = evaluate_rewriter(bench, preds, system_id=name)
        rep["baseline_description"] = desc
        reports[name] = rep
    return reports
