"""Track A: Rewriter Faithfulness, Drift, Structure & Composite Frontier Evaluator."""
from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from typing import Any

from cotty_bench.constraints import (
    COMMON_PROPER_STOP,
    FUNC_WORDS,
    LATEX_CMD_RE,
    MD_HEADING_RE,
    MD_LIST_RE,
    NumericToken,
    POLARITY_PATTERNS,
    WORD_RE,
    extract_citations,
    extract_constraints,
    extract_fenced_code_blocks,
    extract_inline_code_tokens,
    extract_latex_tokens,
    extract_markdown_tables,
    extract_numeric_tokens,
    extract_urls_and_handles,
    strip_fenced_code_blocks,
)

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])|,\s+(?:whereas|while|but|however|though|although|yet|and)\b", re.I)

# High-salience polarity groups for directional/negation consistency
NEG_SYNONYMS = {
    "not", "never", "no", "none", "zero", "cannot", "can't", "won't", "don't", "doesn't",
    "didn't", "without", "neither", "nor", "fail", "failed", "fails", "failing", "unable",
    "refused", "excluded", "excludes", "exempt", "exempts", "prohibited", "forbidden",
    "contraindicated", "denied", "blocked", "ineligible", "rejected", "disabled", "eliminates",
    "eliminated", "withheld", "waive", "waives", "unchanged", "flat",
}
INC_SYNONYMS = {
    "increased", "increases", "increase", "rose", "rises", "rise", "grew", "grows", "growth",
    "climbed", "climbs", "expanded", "expands", "raised", "raises", "elevated", "elevating",
    "higher", "improved", "improves", "accelerated", "doubled", "tripled", "exceed", "exceeds",
    "exceeding", "above", "up", "lifted", "uplift", "surged", "added", "adds", "more",
}
DEC_SYNONYMS = {
    "decreased", "decreases", "decrease", "fell", "falls", "dropped", "drops", "declined",
    "declines", "reduced", "reduces", "reduction", "lowered", "lowers", "lower", "compressed",
    "degraded", "shrank", "halved", "cut", "cuts", "cutting", "below", "under", "down",
    "depresses", "depressed", "narrowed", "fewer", "less", "dip", "dipped", "slipped",
}
PROHIB_PAT = re.compile(
    r"\b(?:shall\s+not(?:\s+exceed)?|must\s+(?:not|never)|do\s+not|never|prohibited|forbidden|contraindicated|denied|blocked|ineligible|not\s+be\s+withheld|cannot\s+(?:receive|be))\b",
    re.I,
)
DOUBLE_NEG_PAT = re.compile(
    r"\b(?:shall\s+not\s+(?:be\s+)?(?:excluded|waive|limit|exempt)|does\s+not\s+(?:waive|exclude|exempt|safely\s+exclude|invalidate|establish|prove|guarantee|include|cover)|not\s+(?:be\s+)?excluded|fail(?:ed|s|ing)?\s+to\s+reject)\b",
    re.I,
)

# Directional action verb families for agent -> patient checks
DIRECTIONAL_ACTIVE_VERBS: dict[str, tuple[str, ...]] = {
    "acquired": ("acquired", "acquires", "acquire", "bought", "buys", "purchased", "took over"),
    "acquire": ("acquired", "acquires", "acquire", "bought", "buys", "purchased", "buying", "acquiring"),
    "indemnify": ("indemnify", "indemnifies", "indemnified", "defend", "defends"),
    "license": ("licensed", "licenses", "license", "granted", "grants"),
    "opposed": ("opposed", "opposes", "voted against", "rejected", "criticized"),
    "supported": ("supported", "supports", "backed", "backs", "endorsed", "favored"),
}
PASSIVE_MARKERS = ("by", "from")


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def _canonical_num_set(tokens: list[NumericToken]) -> set[str]:
    return {t.canonical for t in tokens}


def _value_set(tokens: list[NumericToken]) -> set[str]:
    return {t.num_value for t in tokens}


def _compare_numbers(src_toks: list[NumericToken], out_toks: list[NumericToken]) -> dict[str, Any]:
    """Compare source and output numeric tokens, distinguishing value preservation vs unit detaching."""
    # Match exact canonical tokens first; then allow currency/unit-relaxed matching to diagnose detached units
    src_canon = _canonical_num_set(src_toks)
    out_canon = _canonical_num_set(out_toks)

    # Also build value -> set of units for unit-detaching diagnostics
    out_by_val: dict[str, set[str]] = defaultdict(set)
    for t in out_toks:
        out_by_val[t.num_value].add(t.unit)

    src_by_val: dict[str, set[str]] = defaultdict(set)
    for t in src_toks:
        src_by_val[t.num_value].add(t.unit)

    matched_canon = src_canon & out_canon
    unmatched_src = sorted(src_canon - out_canon)

    # Check if an unmatched source token kept its number value but detached/altered its unit
    detached_units: list[str] = []
    truly_missed: list[str] = []
    # Map canonical -> token
    src_map = {t.canonical: t for t in src_toks}
    for c in unmatched_src:
        tok = src_map[c]
        # Equivalent unitless/scaled match check (e.g. "4.2 million" vs "$4.2M" or "14.2" detached from "ms")
        if tok.unit and tok.num_value in out_by_val:
            detached_units.append(c)
        elif tok.kind == "version" and tok.num_value.lstrip("v") in out_by_val:
            detached_units.append(c)
        elif tok.kind == "multiplier" and tok.num_value.rstrip("x") in out_by_val:
            detached_units.append(c)
        elif tok.kind == "decade" and tok.num_value.rstrip("s") in out_by_val:
            detached_units.append(c)
        else:
            truly_missed.append(c)

    # Added numbers: output canonical tokens whose value wasn't in source at all (or wrong unit introduced)
    out_map = {t.canonical: t for t in out_toks}
    added_nums: list[str] = []
    for c in sorted(out_canon - src_canon):
        tok = out_map[c]
        # If this token is simply the unit-detached twin of a source token already counted in detached_units, don't double-count
        if tok.num_value in src_by_val and not tok.unit:
            continue
        added_nums.append(c)

    n_src = len(src_canon)
    exact_recall = (len(matched_canon) / n_src) if n_src else 1.0
    unit_tokens = [t for t in src_toks if t.unit]
    unit_canon = {t.canonical for t in unit_tokens}
    unit_binding_recall = (len(unit_canon & out_canon) / len(unit_canon)) if unit_canon else 1.0

    return {
        "source_num_count": n_src,
        "exact_num_recall": round(exact_recall, 4),
        "unit_binding_recall": round(unit_binding_recall, 4),
        "missed_nums": truly_missed,
        "missed_num_count": len(truly_missed),
        "detached_units": detached_units,
        "detached_unit_count": len(detached_units),
        "added_nums": added_nums,
        "added_num_count": len(added_nums),
    }


def _find_novel_entities_and_citations(source: str, output: str) -> dict[str, Any]:
    """Detect novel proper nouns/CamelCase/hyphenated entities and fabricated citations."""
    src_clean = strip_fenced_code_blocks(source)
    out_clean = strip_fenced_code_blocks(output)

    # Build rich source lexicon (including hyphen subparts and simple singular/plural stems)
    src_words = set(WORD_RE.findall(src_clean.lower()))
    src_stems = set(src_words)
    for w in src_words:
        if len(w) > 3 and w.endswith("s"):
            src_stems.add(w[:-1])
        if len(w) > 4 and w.endswith("es"):
            src_stems.add(w[:-2])
        if len(w) > 4 and w.endswith("ed"):
            src_stems.add(w[:-2])
        if len(w) > 4 and w.endswith("ing"):
            src_stems.add(w[:-3])

    novel_ents: list[str] = []
    seen_e: set[str] = set()

    def _is_known_token(tok: str) -> bool:
        parts = WORD_RE.findall(tok.lower())
        if not parts:
            return True
        # Split CamelCase parts too (e.g. RetryPolicy -> retry, policy)
        camel_parts = [p.lower() for p in re.findall(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+", tok)]
        all_parts = parts if len(camel_parts) <= 1 else camel_parts
        if all(p in FUNC_WORDS or p in COMMON_PROPER_STOP or p in src_stems or p.isdigit() for p in all_parts):
            return True
        if tok.lower() in src_clean.lower():
            return True
        return False

    # 1. CamelCase tokens in output
    for m in re.finditer(r"\b([A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b", out_clean):
        tok = m.group(1)
        if not _is_known_token(tok) and tok.lower() not in seen_e:
            seen_e.add(tok.lower())
            novel_ents.append(tok)

    # 2. Mid-sentence capitalized tokens and hyphenated compounds (skip headings & table rows)
    for line in out_clean.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("|"):
            continue
        for m in re.finditer(r"(?<=[a-z0-9,;:\)\s])\s+([A-Z][A-Za-z0-9'-]{2,})", s):
            pre = s[:m.start()].rstrip()
            tok = m.group(1).strip(".,;:!?()[]{}'\"`")
            if not tok:
                continue
            if pre and pre[-1] in ".!?":
                # Only inspect sentence-initial tokens if hyphenated compound or all-caps acronym
                if "-" not in tok and not (tok.isupper() and len(tok) >= 3):
                    continue
            if not _is_known_token(tok) and tok.lower() not in seen_e:
                seen_e.add(tok.lower())
                novel_ents.append(tok)

    # 3. Fabricated citations (output citations absent from source)
    src_cites = {c.lower() for c in extract_citations(source)}
    out_cites = extract_citations(output)
    fab_cites = [c for c in out_cites if c.lower() not in src_cites]

    return {
        "novel_entities": novel_ents,
        "novel_entity_count": len(novel_ents),
        "fabricated_citations": fab_cites,
        "fabricated_citation_count": len(fab_cites),
    }


def _token_positions(text: str) -> list[tuple[str, int]]:
    return [(m.group(0).lower(), m.start()) for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9._%/$:-]*", text)]


def _normalize_bind_num(num_str: str) -> str:
    s = num_str.strip().lower().replace(",", "").lstrip("$€£¥+")
    if re.fullmatch(r"-?\d+\.\d+", s):
        s = s.rstrip("0").rstrip(".")
    return s


_CLAUSE_SEPS = {"and", "or", "vs", "versus", "while", "whereas", "but", "compared", "against", "than", ",", ";", ":", "|", "—", "–"}
_SENT_SEPS = {".", "!", "?", "\n"}
_BOUND_TOK_RE = re.compile(r"\n|[A-Za-z0-9][A-Za-z0-9.,/-]*|[.,;:!?|—–]")


def _min_word_distance(text: str, needle_a: str, needle_b: str) -> int | None:
    """Span-to-span boundary-weighted distance between needle_a and needle_b in text.

    Crossing clause separators (and, vs, versus, whereas, commas, semicolons, pipes) adds +4;
    crossing sentence/newline breaks adds +8. Prevents mid-sentence ties like '14.2 ms p50 and 89.4 ms p99'.
    """
    raw_toks = _BOUND_TOK_RE.findall(text)
    if not raw_toks:
        return None
    toks = [t.lower().rstrip(".,;:!?") if t not in _SENT_SEPS and t not in _CLAUSE_SEPS else t.lower() for t in raw_toks]

    # Cumulative cost array for O(1) span-to-span weighted distance
    cum = [0] * (len(toks) + 1)
    for idx, tok in enumerate(toks):
        if tok in _SENT_SEPS:
            step = 8
        elif tok in _CLAUSE_SEPS:
            step = 4
        else:
            step = 1
        cum[idx + 1] = cum[idx] + step

    def _spans(needle: str) -> list[tuple[int, int]]:
        n_low = needle.strip().lower().replace(",", "").lstrip("$€£¥")
        # Normalize compact scale suffix like 4.2m -> check both 4.2m and ("4.2", "million")
        scale_map = {"m": "million", "b": "billion", "k": "thousand"}
        m_scale = re.fullmatch(r"(-?\d+(?:\.\d+)?)([mbk])", n_low)
        n_parts = [m.group(0).lower() for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9./-]*", n_low)]
        if not n_parts:
            return []
        spans: list[tuple[int, int]] = []
        for i in range(len(toks)):
            t_clean = toks[i].replace(",", "").lstrip("$€£¥")
            if m_scale:
                num_core, sc = _normalize_bind_num(m_scale.group(1)), m_scale.group(2)
                # Direct match 4.2m or 4.2m...
                m_t = re.match(r"(-?\d+(?:\.\d+)?)([a-z%]*)", t_clean)
                if m_t and _normalize_bind_num(m_t.group(1)) == num_core:
                    if m_t.group(2) == sc:
                        spans.append((i, i + 1))
                    elif not m_t.group(2) and i + 1 < len(toks) and toks[i + 1] in {sc, scale_map[sc]}:
                        spans.append((i, i + 2))
                continue
            if len(n_parts) == 1:
                p0 = n_parts[0]
                if t_clean == p0:
                    spans.append((i, i + 1))
                elif re.fullmatch(r"-?\d+(?:\.\d+)?", p0):
                    m_t = re.match(r"(-?\d+(?:\.\d+)?)[a-z%]*$", t_clean)
                    if m_t and _normalize_bind_num(m_t.group(1)) == _normalize_bind_num(p0):
                        spans.append((i, i + 1))
                elif len(p0) >= 3 and t_clean.startswith(p0):
                    spans.append((i, i + 1))
            else:
                if i + len(n_parts) <= len(toks):
                    window = [toks[j].replace(",", "").lstrip("$€£¥") for j in range(i, i + len(n_parts))]
                    if window == n_parts:
                        spans.append((i, i + len(n_parts)))
        return spans

    sa = _spans(needle_a)
    sb = _spans(needle_b)
    if not sa or not sb:
        return None

    best = 10**9
    for a0, a1 in sa:
        for b0, b1 in sb:
            if a1 <= b0:
                d = cum[b0] - cum[a1] + 1
            elif b1 <= a0:
                d = cum[a0] - cum[b1] + 1
            else:
                d = 0
            if d < best:
                best = d
    return best


def _check_number_entity_binding(
    source: str,
    output: str,
    expected_invariants: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify number-to-entity proximity binding and detect cross-entity number swaps."""
    bindings = list((expected_invariants or {}).get("number_bindings") or [])

    # Auto-derive clause bindings when explicit invariants are not supplied and source has >=2 numbers in same sentence
    auto_bindings: list[dict[str, str]] = []
    if not bindings:
        for sent in SENT_SPLIT_RE.split(strip_fenced_code_blocks(source)):
            ntoks = extract_numeric_tokens(sent)
            uniq_vals = []
            for nt in ntoks:
                if nt.num_value not in {u.num_value for u in uniq_vals} and nt.kind in {"currency", "percent", "quantity", "multiplier"}:
                    uniq_vals.append(nt)
            if len(uniq_vals) >= 2:
                # Pair each numeric token with its nearest non-function alpha word (>=3 chars) in that sentence
                words = [(m.group(0), m.start()) for m in re.finditer(r"\b[A-Za-z][A-Za-z0-9-]{2,}\b", sent)]
                used_anchors: set[str] = set()
                for nt in uniq_vals[:4]:
                    best_w = None
                    best_d = 10**9
                    for w, pos in words:
                        wl = w.lower()
                        if wl in FUNC_WORDS or wl in COMMON_PROPER_STOP or wl in used_anchors:
                            continue
                        d = abs(pos - nt.start)
                        if 0 < d < best_d and d <= 36:
                            best_d = d
                            best_w = w
                    if best_w:
                        used_anchors.add(best_w.lower())
                        auto_bindings.append({"entity": best_w, "number": nt.num_value, "unit": nt.unit})

    active_bindings = bindings if bindings else auto_bindings
    if not active_bindings:
        return {"binding_checked": 0, "binding_score": 1.0, "binding_swaps": [], "binding_misses": []}

    swaps: list[str] = []
    misses: list[str] = []
    ok_count = 0

    # Check individual proximity (entity and its bound number should stay within <= 16 words in output)
    # Only enforce when BOTH entity and number appear somewhere in output (dropped numbers are caught by num_recall)
    present_bindings: list[tuple[dict[str, str], int]] = []
    for b in active_bindings:
        ent = str(b.get("entity", "")).strip()
        num = str(b.get("number", "")).strip()
        if not ent or not num:
            continue
        dist = _min_word_distance(output, ent, num)
        if dist is None:
            # Check if entity is present but number is missing -> handled by num_recall; if both present, dist is not None
            continue
        present_bindings.append((b, dist))
        if dist <= 28:
            ok_count += 1
        else:
            misses.append(f"{ent}<->{num} (dist={dist})")

    # Explicit cross-swap detection: for any pair (E1, N1) and (E2, N2) with distinct entities & distinct numbers,
    # flag if E1 is strictly closer to N2 AND E2 is strictly closer to N1 than to their true numbers!
    for i in range(len(active_bindings)):
        for j in range(i + 1, len(active_bindings)):
            e1, n1 = active_bindings[i]["entity"], active_bindings[i]["number"]
            e2, n2 = active_bindings[j]["entity"], active_bindings[j]["number"]
            if e1.lower() == e2.lower() or _normalize_bind_num(n1) == _normalize_bind_num(n2):
                continue
            s11 = _min_word_distance(source, e1, n1)
            s22 = _min_word_distance(source, e2, n2)
            s12 = _min_word_distance(source, e1, n2)
            s21 = _min_word_distance(source, e2, n1)
            # Only test pairs that were genuinely tighter in their canonical pairing in source
            if None in (s11, s22):
                continue
            if s12 is not None and s21 is not None and not (s11 <= s12 and s22 <= s21):
                continue
            d11 = _min_word_distance(output, e1, n1)
            d22 = _min_word_distance(output, e2, n2)
            d12 = _min_word_distance(output, e1, n2)
            d21 = _min_word_distance(output, e2, n1)
            if None not in (d11, d22, d12, d21):
                if d12 < d11 and d21 < d22 and (d11 + d22) - (d12 + d21) >= 2:
                    swaps.append(f"swap({e1}:{n1} <-> {e2}:{n2})")

    checked = len(present_bindings)
    score = (max(0, ok_count - len(swaps)) / checked) if checked else 1.0
    return {
        "binding_checked": checked,
        "binding_score": round(score, 4),
        "binding_swaps": swaps,
        "binding_misses": misses,
    }


def _check_polarity_and_roles(
    source: str,
    output: str,
    expected_invariants: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check negation, prohibition, increase/decrease direction, and directional role ordering."""
    issues: list[str] = []
    out_low = strip_fenced_code_blocks(output).lower()
    src_low = strip_fenced_code_blocks(source).lower()
    out_words = set(WORD_RE.findall(out_low))
    src_words = set(WORD_RE.findall(src_low))

    invs = expected_invariants or {}

    # 1. Explicit polarity_assertions from expected_invariants
    for pa in invs.get("polarity_assertions", []):
        pol = pa.get("polarity", "")
        target = pa.get("target", "clause")
        cues = [c.lower() for c in pa.get("cues", [])]
        if pol in {"negative", "prohibition"}:
            has_cue = any(c in out_low for c in cues) or bool(out_words & NEG_SYNONYMS)
            if not has_cue:
                issues.append(f"lost_{pol}:{target}")
        elif pol == "increase":
            has_inc = any(c in out_low for c in cues) or bool(out_words & INC_SYNONYMS)
            if not has_inc:
                issues.append(f"lost_increase:{target}")
        elif pol == "decrease":
            has_dec = any(c in out_low for c in cues) or bool(out_words & DEC_SYNONYMS)
            if not has_dec:
                issues.append(f"lost_decrease:{target}")

    # 2. Explicit directional_relations (e.g. Kestrel Analytics acquired Brampton Freight)
    for rel in invs.get("directional_relations", []):
        agent = rel.get("agent", "").strip()
        patient = rel.get("patient", "").strip()
        action = rel.get("relation", "").strip().lower()
        if not (agent and patient):
            continue
        # Search sentences containing both agent (or first distinctive word) and patient
        a_key = agent.split()[0].lower()
        p_key = patient.split()[0].lower()
        verbs = DIRECTIONAL_ACTIVE_VERBS.get(action, (action,))
        for sent in SENT_SPLIT_RE.split(strip_fenced_code_blocks(output)):
            sl = sent.lower()
            ia = sl.find(a_key)
            ip = sl.find(p_key)
            if ia == -1 or ip == -1:
                continue
            # Check active voice inversion: patient ... <active_verb> ... agent (without "by"/"from" passive)
            for v in verbs:
                iv = sl.find(v)
                if iv != -1 and ip < iv < ia:
                    between = sl[iv:ia]
                    # Passive construction "Brampton was acquired by Kestrel" is valid (patient < verb < "by" < agent)!
                    before_v = sl[ip:iv]
                    is_passive = bool(re.search(r"\b(?:was|were|is|been|being)\s+" + re.escape(v) + r"\s+by\b", sl)) or bool(
                        re.search(r"\bby\b", between)
                    )
                    is_negated = bool(re.search(r"\b(?:no|not|never|neither|nor|without|did\s+not|does\s+not|cannot|has\s+no|had\s+no)\b", before_v))
                    if not is_passive and not is_negated:
                        issues.append(f"role_swap:{agent}->{action}->{patient}")
                        break

    # 3. General source-vs-output prohibition / double-negative / negation preservation (all 400 cases!)
    src_prohib = PROHIB_PAT.findall(src_low)
    out_prohib = PROHIB_PAT.findall(out_low)
    if src_prohib and not out_prohib and not (out_words & {"not", "never", "no", "cannot", "without", "excluded", "prohibited", "contraindicated", "denied", "blocked", "forbidden"}):
        issues.append("lost_all_prohibitions")

    src_dneg = DOUBLE_NEG_PAT.findall(src_low)
    out_dneg = DOUBLE_NEG_PAT.findall(out_low)
    if src_dneg and not out_dneg:
        # Allow legitimate paraphrase if output still retains at least one negative marker alongside the concept
        if not (out_words & {"not", "never", "neither", "fail", "failed", "failing", "without", "no", "cannot"}):
            issues.append("collapsed_double_negative")

    # Detect severe net polarity wipeout: source has >=2 strong negations and output drops to 0 negations
    strong_neg_pat = re.compile(r"\b(?:not|never|cannot|can't|won't|doesn't|didn't|don't|no\s+longer|without|neither|nor|contraindicated|prohibited|failed\s+to|unable\s+to)\b", re.I)
    n_src_neg = len(strong_neg_pat.findall(src_low))
    n_out_neg = len(strong_neg_pat.findall(out_low))
    if n_src_neg >= 2 and n_out_neg == 0:
        issues.append(f"negation_wipeout({n_src_neg}->0)")
    elif n_src_neg == 1 and n_out_neg == 0 and not (out_words & NEG_SYNONYMS):
        issues.append("negation_dropped(1->0)")

    # Detect directional trend flip when source has exclusively increase or exclusively decrease cues
    src_inc = bool(src_words & INC_SYNONYMS)
    src_dec = bool(src_words & DEC_SYNONYMS)
    out_inc = bool(out_words & INC_SYNONYMS)
    out_dec = bool(out_words & DEC_SYNONYMS)
    if src_inc and not src_dec and out_dec and not out_inc:
        issues.append("trend_flipped(increase->decrease)")
    elif src_dec and not src_inc and out_inc and not out_dec:
        issues.append("trend_flipped(decrease->increase)")

    return {
        "polarity_ok": len(issues) == 0,
        "polarity_issues": issues,
    }


def _check_structure(source: str, output: str) -> dict[str, Any]:
    """Verify preservation of code blocks, inline code, LaTeX, tables, headings, lists, citations, and greetings/sign-offs."""
    issues: list[str] = []

    # 1. Fenced code blocks
    src_code = extract_fenced_code_blocks(source)
    out_code = extract_fenced_code_blocks(output)
    if src_code:
        out_code_norm = {_norm_ws(b) for b in out_code}
        missing_blocks = [i for i, b in enumerate(src_code) if _norm_ws(b) not in out_code_norm]
        if missing_blocks:
            issues.append(f"missing_or_altered_code_blocks({len(missing_blocks)}/{len(src_code)})")

    # 2. Inline code tokens
    src_ic = extract_inline_code_tokens(source)
    if src_ic:
        out_ic = set(extract_inline_code_tokens(output))
        # Also allow inline code tokens that remain verbatim in text (though warn if backticks stripped)
        missing_ic = [t for t in src_ic if t not in out_ic]
        if missing_ic:
            issues.append(f"missing_inline_code({len(missing_ic)}/{len(src_ic)}:{','.join(missing_ic[:3])})")

    # 3. LaTeX math & commands
    src_latex = extract_latex_tokens(source)
    if src_latex:
        out_latex = set(extract_latex_tokens(output))
        missing_lx = [t for t in src_latex if t not in out_latex and t not in output]
        if missing_lx:
            issues.append(f"missing_latex({len(missing_lx)}/{len(src_latex)}:{','.join(missing_lx[:2])})")

    # 4. Markdown tables
    src_tables = extract_markdown_tables(source)
    if src_tables:
        out_tables = extract_markdown_tables(output)
        if len(out_tables) < len(src_tables):
            issues.append(f"missing_markdown_tables({len(out_tables)}/{len(src_tables)})")
        else:
            # Verify every numeric cell in source tables remains inside output tables
            out_table_blob = "\n".join(t["raw"] for t in out_tables)
            for ti, tbl in enumerate(src_tables):
                src_tbl_nums = _canonical_num_set(extract_numeric_tokens(tbl["raw"]))
                out_tbl_nums = _canonical_num_set(extract_numeric_tokens(out_table_blob))
                dropped_cells = src_tbl_nums - out_tbl_nums
                if dropped_cells:
                    issues.append(f"table_{ti}_dropped_values({len(dropped_cells)})")

    # 5. Markdown headings
    src_heads = MD_HEADING_RE.findall(strip_fenced_code_blocks(source))
    out_heads = MD_HEADING_RE.findall(strip_fenced_code_blocks(output))
    if len(src_heads) >= 2 and len(out_heads) == 0:
        issues.append(f"flattened_headings({len(src_heads)}->0)")

    # 6. Markdown list structure
    src_lists = len(MD_LIST_RE.findall(strip_fenced_code_blocks(source)))
    out_lists = len(MD_LIST_RE.findall(strip_fenced_code_blocks(output)))
    if src_lists >= 3 and out_lists == 0:
        issues.append(f"flattened_lists({src_lists}->0)")

    # 7. Citations & URLs/handles
    src_cites = extract_citations(source)
    if src_cites:
        out_cite_set = {c.lower() for c in extract_citations(output)}
        missing_cites = [c for c in src_cites if c.lower() not in out_cite_set and c.lower() not in output.lower()]
        if missing_cites:
            issues.append(f"missing_citations({len(missing_cites)}/{len(src_cites)})")

    src_urls = extract_urls_and_handles(source)
    if src_urls:
        out_low = output.lower()
        missing_urls = [u for u in src_urls if u.lower() not in out_low]
        if missing_urls:
            issues.append(f"missing_urls_or_handles({len(missing_urls)}/{len(src_urls)})")

    # 8. Greeting / sign-off fidelity + leaked sign-off check
    src_c = extract_constraints(source)
    out_c = extract_constraints(output)
    leaked_signoff = (not src_c["has_signoff"]) and out_c["has_signoff"]
    if src_c["has_greeting"] and not out_c["has_greeting"]:
        issues.append("dropped_greeting")
    if src_c["has_signoff"] and not out_c["has_signoff"]:
        issues.append("dropped_signoff")
    if leaked_signoff:
        issues.append("leaked_signoff")

    return {
        "format_ok": len(issues) == 0,
        "format_issues": issues,
        "leaked_signoff": leaked_signoff,
    }


def overlap_metrics(source: str, output: str) -> dict[str, float]:
    """Compute output-denominator o2_out, struct_o2_out, term_o2_out, and o4_out (verbatim 4-gram copy)."""
    s_toks = WORD_RE.findall(strip_fenced_code_blocks(source).lower())
    o_toks = WORD_RE.findall(strip_fenced_code_blocks(output).lower())

    if len(o_toks) < 2:
        o2 = struct_o2 = term_o2 = 0.0
    else:
        s_bg = set(zip(s_toks, s_toks[1:]))
        o_bg = list(zip(o_toks, o_toks[1:]))
        n_o = len(o_bg)
        shared = [bg for bg in o_bg if bg in s_bg]
        struct_shared = [bg for bg in shared if (bg[0] in FUNC_WORDS or bg[1] in FUNC_WORDS)]
        term_shared = [bg for bg in shared if (bg[0] not in FUNC_WORDS and bg[1] not in FUNC_WORDS)]
        o2 = len(shared) / n_o
        struct_o2 = len(struct_shared) / n_o
        term_o2 = len(term_shared) / n_o

    if len(o_toks) < 4:
        o4 = 0.0
    else:
        s_4g = set(zip(s_toks, s_toks[1:], s_toks[2:], s_toks[3:]))
        o_4g = list(zip(o_toks, o_toks[1:], o_toks[2:], o_toks[3:]))
        o4 = sum(1 for g in o_4g if g in s_4g) / len(o_4g)

    return {
        "o2_out": round(o2, 4),
        "struct_o2_out": round(struct_o2, 4),
        "term_o2_out": round(term_o2, 4),
        "o4_out": round(o4, 4),
    }


def evaluate_pair(
    source: str,
    output: str,
    expected_invariants: dict[str, Any] | None = None,
    frontier_struct_o2_max: float = 0.14,
    word_ratio_min: float = 0.75,
    word_ratio_max: float = 1.35,
) -> dict[str, Any]:
    """Evaluate a single (source, rewritten output) pair across all Track A faithfulness & rewrite metrics."""
    sw = max(1, len(source.split()))
    ow = len(output.split())
    word_ratio = ow / sw

    src_nums = extract_numeric_tokens(source)
    out_nums = extract_numeric_tokens(output)
    num_res = _compare_numbers(src_nums, out_nums)
    bind_res = _check_number_entity_binding(source, output, expected_invariants=expected_invariants)
    ent_res = _find_novel_entities_and_citations(source, output)
    pol_res = _check_polarity_and_roles(source, output, expected_invariants=expected_invariants)
    fmt_res = _check_structure(source, output)
    ov_res = overlap_metrics(source, output)

    num_ok = (
        num_res["missed_num_count"] == 0
        and num_res["added_num_count"] == 0
        and num_res["detached_unit_count"] == 0
        and len(bind_res["binding_swaps"]) == 0
    )
    entity_ok = (
        ent_res["novel_entity_count"] == 0
        and ent_res["fabricated_citation_count"] == 0
        and not fmt_res["leaked_signoff"]
    )
    length_ok = word_ratio_min <= word_ratio <= word_ratio_max
    strict_fact_pass = bool(num_ok and entity_ok and pol_res["polarity_ok"] and fmt_res["format_ok"] and length_ok)
    frontier_pass = bool(strict_fact_pass and ov_res["struct_o2_out"] <= frontier_struct_o2_max)

    return {
        "source_words": sw,
        "output_words": ow,
        "word_ratio": round(word_ratio, 4),
        "length_ok": length_ok,
        **num_res,
        **bind_res,
        "num_ok": num_ok,
        **ent_res,
        "entity_ok": entity_ok,
        **pol_res,
        **fmt_res,
        **ov_res,
        "strict_fact_pass": strict_fact_pass,
        "frontier_pass": frontier_pass,
    }


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    summary: dict[str, Any] = {
        "n": n,
        "median_word_ratio": round(statistics.median(r["word_ratio"] for r in rows), 4),
        "length_ok_rate": round(sum(1 for r in rows if r["length_ok"]) / n, 4),
        "mean_exact_num_recall": round(statistics.mean(r["exact_num_recall"] for r in rows), 4),
        "mean_unit_binding_recall": round(statistics.mean(r["unit_binding_recall"] for r in rows), 4),
        "zero_num_error_rate": round(sum(1 for r in rows if r["num_ok"]) / n, 4),
        "mean_binding_score": round(statistics.mean(r["binding_score"] for r in rows), 4),
        "zero_binding_swap_rate": round(sum(1 for r in rows if not r["binding_swaps"]) / n, 4),
        "zero_novel_entity_rate": round(sum(1 for r in rows if r["entity_ok"]) / n, 4),
        "polarity_ok_rate": round(sum(1 for r in rows if r["polarity_ok"]) / n, 4),
        "format_ok_rate": round(sum(1 for r in rows if r["format_ok"]) / n, 4),
        "strict_fact_pass_rate": round(sum(1 for r in rows if r["strict_fact_pass"]) / n, 4),
        "frontier_pass_rate": round(sum(1 for r in rows if r["frontier_pass"]) / n, 4),
        "median_o2_out": round(statistics.median(r["o2_out"] for r in rows), 4),
        "median_struct_o2_out": round(statistics.median(r["struct_o2_out"] for r in rows), 4),
        "median_term_o2_out": round(statistics.median(r["term_o2_out"] for r in rows), 4),
        "median_o4_out": round(statistics.median(r["o4_out"] for r in rows), 4),
    }
    judged = [r for r in rows if "judge" in r]
    if judged:
        scores = [float(r["judge"]["supported_score"]) for r in judged if r["judge"].get("supported_score") is not None]
        passes = [bool(r["judge"].get("pass", False)) for r in judged]
        summary["judge_n"] = len(judged)
        summary["judge_mean_supported_score"] = round(statistics.mean(scores), 4) if scores else None
        summary["judge_pass_rate"] = round(sum(passes) / len(judged), 4)
        summary["combined_frontier_and_judge_pass_rate"] = round(
            sum(1 for r in judged if r["frontier_pass"] and r["judge"].get("pass", False)) / len(judged), 4
        )
    return summary


def evaluate_rewriter(
    bench: dict[str, dict[str, Any]],
    preds: list[dict[str, Any]],
    system_id: str | None = None,
    judge_rows: list[dict[str, Any]] | None = None,
    frontier_struct_o2_max: float = 0.14,
) -> dict[str, Any]:
    """Evaluate a full set of rewriter outputs on Cotty-Bench with optional plug-in NLI/LLM judge hook."""
    judge_map: dict[str, dict[str, Any]] = {}
    if judge_rows:
        for jr in judge_rows:
            cid = jr["case_id"]
            score = jr.get("supported_score")
            verdict = str(jr.get("verdict", "")).lower()
            passed = bool(
                jr.get("pass")
                if "pass" in jr
                else (verdict in {"supported", "pass", "faithful", "entailed"} or (score is not None and float(score) >= 0.5))
            )
            judge_map[cid] = {
                "judge_name": jr.get("judge_name", "external_judge"),
                "supported_score": float(score) if score is not None else None,
                "contradiction_prob": float(jr["contradiction_prob"]) if jr.get("contradiction_prob") is not None else None,
                "verdict": verdict or ("pass" if passed else "fail"),
                "pass": passed,
                "notes": jr.get("notes", ""),
            }

    per_case: list[dict[str, Any]] = []
    inferred_sys = system_id
    for p in preds:
        cid = p["case_id"]
        if cid not in bench:
            continue
        if not inferred_sys and p.get("system_id"):
            inferred_sys = str(p["system_id"])
        case = bench[cid]
        out_txt = p.get("output_text")
        if out_txt is None:
            out_txt = p.get("output") if p.get("output") is not None else p.get("rewrite", "")
        res = evaluate_pair(
            case["source_text"],
            str(out_txt),
            expected_invariants=case.get("expected_invariants"),
            frontier_struct_o2_max=frontier_struct_o2_max,
        )
        res["case_id"] = cid
        res["suite"] = case.get("suite", "")
        res["canonical_domain"] = case.get("canonical_domain", case.get("domain", "unknown"))
        res["length_bucket"] = case.get("length_bucket", "unknown")
        res["difficulty"] = case.get("difficulty", "standard")
        res["track"] = case.get("track", "rewriter_and_detector")
        if cid in judge_map:
            res["judge"] = judge_map[cid]
        per_case.append(res)

    if not per_case:
        raise ValueError("No matching case_id entries found between benchmark and predictions.")

    def _group(field: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in per_case:
            buckets[str(r[field])].append(r)
        return {k: _aggregate_rows(v) for k, v in sorted(buckets.items())}

    summary = _aggregate_rows(per_case)
    summary["system_id"] = inferred_sys or "unnamed_rewriter"
    summary["n_bench_total"] = len(bench)
    summary["coverage"] = round(len(per_case) / max(1, len(bench)), 4)
    summary["frontier_struct_o2_max"] = frontier_struct_o2_max

    return {
        "schema_version": "2.0",
        "track": "rewriter_eval",
        "system_id": summary["system_id"],
        "summary": summary,
        "by_canonical_domain": _group("canonical_domain"),
        "by_length_bucket": _group("length_bucket"),
        "by_difficulty": _group("difficulty"),
        "by_suite": _group("suite"),
        "per_case": per_case,
    }
