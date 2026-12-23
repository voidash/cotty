"""Deterministic extraction of factual, numeric, entity, polarity, and structural constraints."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

WORD_RE = re.compile(r"[A-Za-z0-9]+")

# Function words excluded from novel-entity detection and used for struct_o2 vs term_o2 split
FUNC_WORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "while", "as", "of",
    "in", "on", "at", "to", "for", "from", "by", "with", "about", "into", "through", "during",
    "before", "after", "above", "below", "between", "under", "over", "again", "further", "once",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "shall", "should", "can", "could", "may", "might", "must", "that",
    "this", "these", "those", "it", "its", "they", "them", "their", "we", "us", "our", "you",
    "your", "he", "him", "his", "she", "her", "i", "me", "my", "not", "no", "nor", "so", "too",
    "very", "just", "only", "also", "than", "more", "most", "such", "which", "who", "whom",
    "what", "where", "why", "how", "all", "any", "both", "each", "few", "some", "other", "there",
    "here", "up", "down", "out", "off", "own", "same", "now", "because", "until", "against",
    "however", "therefore", "moreover", "furthermore", "nevertheless", "nonetheless", "whereas",
    "although", "though", "unless", "whether", "within", "without", "across", "along", "around",
    "per", "via", "vs", "versus", "etc", "eg", "ie",
}

COMMON_PROPER_STOP = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "section", "table", "figure", "equation", "theorem", "article",
    "clause", "exhibit", "phase", "week", "weeks", "month", "months", "year", "years", "day",
    "days", "quarter", "subject", "dear", "hello", "hi", "hey", "best", "regards", "thanks",
    "warmly", "sincerely", "cheers", "note", "notes", "summary", "background", "methods",
    "results", "conclusion", "first", "second", "third", "fourth", "finally", "overall",
    "total", "mean", "median", "metric", "cohort", "tier", "flag", "default", "status",
    "utc", "gmt", "est", "pst", "am", "pm",
}

# Structural regexes
FENCED_CODE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n([\s\S]*?)```")
INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
DISPLAY_LATEX_RE = re.compile(r"\$\$([\s\S]*?)\$\$")
# Inline LaTeX: must not span paragraphs or look like two currency amounts ($4.2M ... $3.8M)
INLINE_LATEX_RAW_RE = re.compile(r"(?<!\$)\$(?!\$|\s)([^$\n]{1,120}?)(?<!\s)\$(?!\$)")
LATEX_CMD_RE = re.compile(r"\\(?:cite|ref|eqref|label)\{[^}]+\}")
MD_HEADING_RE = re.compile(r"(?m)^(#{1,6})\s+(.+?)\s*$")
MD_LIST_RE = re.compile(r"(?m)^(?:\s*[-*+]|\s*\d+\.)\s+\S")
URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
HANDLE_TAG_RE = re.compile(r"(?<![A-Za-z0-9_])(?:@[A-Za-z0-9_]{2,}|#[A-Za-z][A-Za-z0-9_-]{1,})")
APA_CITE_RE = re.compile(r"\([A-Z][A-Za-z'-]+(?:\s+(?:&|and)\s+[A-Z][A-Za-z'-]+|\s+et\s+al\.?)?,?\s*(?:19|20)\d{2}[a-z]?\)")
NUM_CITE_RE = re.compile(r"(?<![A-Za-z0-9])\[(\d+(?:\s*[-,]\s*\d+)*)\](?!\()")
GREETING_RE = re.compile(r"(?mi)^(?:subject:\s*\S|hi\s+[A-Z]|hello\s+[A-Z]|dear\s+[A-Z]|hey\s+[A-Z]|good\s+(?:morning|afternoon|evening))")
SIGNOFF_RE = re.compile(r"(?mi)^(?:best(?:\s+regards)?|kind\s+regards|regards|thanks|thank\s+you|cheers|sincerely|warmly|respectfully)[,!\s]*(?:\n|$)")

# Unit canonicalization map
UNIT_ALIASES: dict[str, str] = {
    "%": "%",
    "percent": "%",
    "pct": "%",
    "bps": "bps",
    "basis points": "bps",
    "basis point": "bps",
    "pp": "pp",
    "percentage points": "pp",
    "percentage point": "pp",
    "ms": "ms",
    "msec": "ms",
    "millisecond": "ms",
    "milliseconds": "ms",
    "s": "s",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "min": "min",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "h": "h",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    "day": "days",
    "days": "days",
    "week": "weeks",
    "weeks": "weeks",
    "month": "months",
    "months": "months",
    "year": "years",
    "years": "years",
    "kb": "kb",
    "mb": "mb",
    "gb": "gb",
    "tb": "tb",
    "ki": "ki",
    "mi": "mi",
    "gi": "gi",
    "ti": "ti",
    "kbps": "kbps",
    "mbps": "mbps",
    "gbps": "gbps",
    "mb/s": "mb/s",
    "gb/s": "gb/s",
    "kb/s": "kb/s",
    "iops": "iops",
    "req/s": "req/s",
    "ops/s": "ops/s",
    "tokens/s": "tokens/s",
    "t/s": "tokens/s",
    "mg": "mg",
    "g": "g",
    "kg": "kg",
    "mg/dl": "mg/dl",
    "mg/kg": "mg/kg",
    "mg/kg/day": "mg/kg/day",
    "mg/ml": "mg/ml",
    "mg/l": "mg/l",
    "mg/day": "mg/day",
    "ug/m3": "ug/m3",
    "ng/ml": "ng/ml",
    "mmol/l": "mmol/l",
    "mmhg": "mmhg",
    "ml": "ml",
    "ml/min": "ml/min",
    "ml/kg": "ml/kg",
    "ul": "ul",
    "copies/ml": "copies/ml",
    "kwh": "kwh",
    "mwh": "mwh",
    "kw": "kw",
    "wh": "wh",
    "km": "km",
    "cm": "cm",
    "mm": "mm",
    "nm": "nm",
    "meter": "meters",
    "meters": "meters",
    "miles": "miles",
    "mph": "mph",
    "ghz": "ghz",
    "mhz": "mhz",
    "hz": "hz",
    "mev": "mev",
    "k": "k_kelvin",
    "nits": "nits",
    "v": "v",
    "mah": "mah",
    "sd": "sd",
    "ppb": "ppb",
    "ppm": "ppm",
    "pallets": "pallets",
    "stories": "stories",
    "containers": "containers",
    "celsius": "c",
    "°c": "c",
    "degrees celsius": "c",
}

SCALE_ALIASES: dict[str, str] = {
    "k": "k",
    "thousand": "k",
    "m": "m",
    "million": "m",
    "b": "b",
    "billion": "b",
    "t": "t",
    "trillion": "t",
}

CURRENCY_ALIASES: dict[str, str] = {
    "$": "usd",
    "usd": "usd",
    "€": "eur",
    "eur": "eur",
    "£": "gbp",
    "gbp": "gbp",
    "¥": "jpy",
    "jpy": "jpy",
}

# Ordered token patterns for accurate non-overlapping numeric extraction
DECADE_RE = re.compile(r"\b((?:1[5-9]|20)\d0s)\b")
VERSION_RE = re.compile(r"\b(v\d+(?:\.\d+)+(?:[a-z0-9._-]*)?|v\d+)\b", re.I)
# Version prose like "version 4.2"
VERSION_PROSE_RE = re.compile(r"\bversion\s+(\d+(?:\.\d+)*)\b", re.I)
MULTIPLIER_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:,\d{3})*(?:\.\d+)?)(x)\b", re.I)
CURRENCY_RE = re.compile(
    r"(?<![A-Za-z])(\$|€|£|¥|\b(?:USD|EUR|GBP|JPY)\b)\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)(?:\s*(k|m|b|t|thousand|million|billion|trillion)\b)?(?:/(GB|unit|year|month|day|kWh|MWh|ton|credit|hour))?",
    re.I,
)
PERCENT_RE = re.compile(
    r"(?<![A-Za-z0-9])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|percent\b|pct\b)",
    re.I,
)
_UNIT_ALT = "|".join(
    sorted(
        (re.escape(k) for k in UNIT_ALIASES if k not in {"%", "percent", "pct", "k", "s", "g", "h", "v"}),
        key=len,
        reverse=True,
    )
)
# Short single-letter units only when unambiguous (attached or spaced carefully)
UNIT_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)\s*("
    + _UNIT_ALT
    + r"|(?:s|g|h|v)(?![A-Za-z0-9]))\b",
    re.I,
)
# General numeric token (ratios, times, dates, decimals, integers, scientific notation)
PLAIN_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9^_])(\d+(?:,\d{3})*(?:\.\d+)?(?:e[+-]?\d+)?(?:[/:]\d+(?:\.\d+)?)*)\b",
    re.I,
)

# Polarity cue patterns
POLARITY_PATTERNS: dict[str, re.Pattern[str]] = {
    "double_negative": re.compile(
        r"\b(?:shall\s+not\s+(?:be\s+)?(?:excluded|waive|limit|exempt)|does\s+not\s+(?:waive|exclude|exempt)|not\s+(?:be\s+)?excluded|not\s+insignificant|fail(?:ed|s|ing)?\s+to\s+reject)\b",
        re.I,
    ),
    "prohibition": re.compile(
        r"\b(?:shall\s+not(?:\s+exceed)?|must\s+(?:not|never)|do\s+not|never|prohibited|forbidden|contraindicated|denied|blocked|ineligible|must\s+be\s+rejected)\b",
        re.I,
    ),
    "negation": re.compile(
        r"\b(?:not|no\s+longer|cannot|can't|won't|don't|doesn't|didn't|without|neither|nor|none|zero|fail(?:ed|s)?\s+to|unable\s+to|refused\s+to|excluded|excludes|exempt|exempts|no\s+(?:reciprocal|statistically|material|measurable|evidence|obligation|right|increase|change|cost|downtime))\b",
        re.I,
    ),
    "increase": re.compile(
        r"(?<!not\s)(?<!never\s)\b(?:increased|increases|increase|rose|rises|grew|grows|climbed|climbs|expanded|raised|raises|elevated|elevating|higher|improved|accelerated|doubled|tripled|exceed|exceeds|exceeding|above|more\s+than|up\s+from)\b",
        re.I,
    ),
    "decrease": re.compile(
        r"\b(?:decreased|decreases|decrease|fell|falls|dropped|drops|declined|declines|reduced|reduces|reduction|lowered|lower|compressed|degraded|shrank|halved|cut|cutting|below|under|fewer\s+than|less\s+than|down\s+from|depress(?:es|ed)?)\b",
        re.I,
    ),
}


@dataclass(frozen=True)
class NumericToken:
    kind: str          # decade | version | multiplier | currency | percent | quantity | plain
    raw: str           # original surface text
    canonical: str     # normalized form for exact comparison (e.g. "1500", "usd4.2m", "14.2 ms", "1990s", "v3.1", "3x")
    num_value: str     # normalized numeric core (e.g. "14.2", "1500", "1990s", "v3.1")
    unit: str          # normalized unit or ""
    start: int
    end: int


def _strip_commas_and_trailing_zero(num_str: str) -> str:
    s = num_str.replace(",", "").lstrip("+").lower()
    if re.fullmatch(r"-?\d+\.\d+", s):
        # Preserve significant decimals, strip redundant trailing .0 only (94.0 -> 94, 14.20 -> 14.2)
        stripped = s.rstrip("0").rstrip(".")
        return stripped if stripped not in {"", "-"} else "0"
    return s


def _looks_like_latex_math(body: str) -> bool:
    """Distinguish true inline LaTeX ($E=mc^2$, $\\lambda=0.05$) from prose between two $ currency values."""
    b = body.strip()
    if not b:
        return False
    # If it contains LaTeX commands, caret/underscore math, or explicit math operators, it is math
    if "\\" in b or "^" in b or "_" in b:
        return True
    # Short mathematical expressions like E=mc^2, n = 8192, p < 0.001, m = 64, L, d, p, 3.53
    if len(b) <= 32 and re.search(r"[=<>±×·/+\-]", b) and not re.search(r"\b(?:and|the|for|with|from|in|to|of|was|were|are|is)\b", b, re.I):
        return True
    # Single variable or short symbol like $p$-value, $L$-smooth, $f$, $g$, $3.53$
    if re.fullmatch(r"[A-Za-z](?:_[A-Za-z0-9]+)?|\d+(?:\.\d+)?", b):
        return True
    return False


def extract_fenced_code_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    for m in FENCED_CODE_RE.finditer(text):
        lang = m.group(1).strip().lower()
        body = m.group(2).strip()
        blocks.append(f"{lang}\n{body}" if lang else body)
    return blocks


def strip_fenced_code_blocks(text: str) -> str:
    return FENCED_CODE_RE.sub(" ", text)


def extract_inline_code_tokens(text: str) -> list[str]:
    clean = strip_fenced_code_blocks(text)
    seen: set[str] = set()
    out: list[str] = []
    for m in INLINE_CODE_RE.finditer(clean):
        tok = m.group(1).strip()
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def extract_latex_tokens(text: str) -> list[str]:
    clean = strip_fenced_code_blocks(text)
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(t: str) -> None:
        norm = re.sub(r"\s+", " ", t.strip())
        if norm and norm not in seen:
            seen.add(norm)
            tokens.append(norm)

    for m in DISPLAY_LATEX_RE.finditer(clean):
        _add("$$" + m.group(1).strip() + "$$")
    no_disp = DISPLAY_LATEX_RE.sub(" ", clean)
    for m in INLINE_LATEX_RAW_RE.finditer(no_disp):
        body = m.group(1)
        if _looks_like_latex_math(body):
            _add("$" + body.strip() + "$")
    for m in LATEX_CMD_RE.finditer(no_disp):
        _add(m.group(0))
    return tokens


def extract_markdown_tables(text: str) -> list[dict[str, Any]]:
    """Extract Markdown pipe tables as structured {headers, rows, raw} dicts."""
    lines = text.splitlines()
    tables: list[dict[str, Any]] = []
    i = 0
    sep_re = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")

    def _split_row(line: str) -> list[str]:
        s = line.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        return [c.strip() for c in s.split("|")]

    while i + 1 < len(lines):
        if "|" in lines[i] and sep_re.match(lines[i + 1]):
            headers = _split_row(lines[i])
            raw_lines = [lines[i], lines[i + 1]]
            rows: list[list[str]] = []
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                rows.append(_split_row(lines[j]))
                raw_lines.append(lines[j])
                j += 1
            if headers and rows:
                tables.append({"headers": headers, "rows": rows, "raw": "\n".join(raw_lines)})
            i = j
        else:
            i += 1
    return tables


def extract_numeric_tokens(text: str) -> list[NumericToken]:
    """Extract normalized numeric tokens without double-counting overlapping spans."""
    # Exclude fenced code blocks? No, keep full text EXCEPT URLs/emails/hex hashes so numbers inside tables/prose count cleanly!
    # Mask URLs and hex literals (0x4A9C11) so their digits aren't misread as quantities
    masked = URL_RE.sub(lambda m: " " * len(m.group(0)), text)
    masked = re.sub(r"\b0x[0-9a-fA-F]+\b", lambda m: " " * len(m.group(0)), masked)
    # Mask identifier suffixes like utf-8, sha256, arm64, e4m3, s3, v1/v2 inside code identifiers? Keep v2/v3.1!

    occupied = [False] * len(masked)
    found: list[NumericToken] = []

    def _claim(start: int, end: int) -> bool:
        if any(occupied[start:end]):
            return False
        for idx in range(start, end):
            occupied[idx] = True
        return True

    # 1. Decades (1990s, 2010s)
    for m in DECADE_RE.finditer(masked):
        if _claim(m.start(), m.end()):
            val = m.group(1).lower()
            found.append(NumericToken("decade", m.group(0), val, val, "decade", m.start(), m.end()))

    # 2. Explicit version tokens (v2, v3.1, v4.8.2) & "version 4.2"
    for m in VERSION_RE.finditer(masked):
        if _claim(m.start(), m.end()):
            val = m.group(1).lower()
            found.append(NumericToken("version", m.group(0), val, val, "version", m.start(), m.end()))
    for m in VERSION_PROSE_RE.finditer(masked):
        if _claim(m.start(1), m.end(1)):
            val = "v" + m.group(1).lower()
            found.append(NumericToken("version", m.group(0), val, val, "version", m.start(1), m.end(1)))

    # 3. Multipliers (3x, 2.62x)
    for m in MULTIPLIER_RE.finditer(masked):
        if _claim(m.start(), m.end()):
            num = _strip_commas_and_trailing_zero(m.group(1))
            val = f"{num}x"
            found.append(NumericToken("multiplier", m.group(0), val, val, "x", m.start(), m.end()))

    # 4. Currency + number + optional scale + optional per-unit
    for m in CURRENCY_RE.finditer(masked):
        if _claim(m.start(), m.end()):
            cur = CURRENCY_ALIASES[m.group(1).lower()]
            num = _strip_commas_and_trailing_zero(m.group(2))
            scale = SCALE_ALIASES.get((m.group(3) or "").lower(), "")
            per_u = (m.group(4) or "").lower()
            unit = f"{cur}{scale}" + (f"/{per_u}" if per_u else "")
            canon = f"{cur}{num}{scale}" + (f"/{per_u}" if per_u else "")
            found.append(NumericToken("currency", m.group(0), canon, f"{num}{scale}", unit, m.start(), m.end()))

    # 5. Percentages (2.5%, 14 percent)
    for m in PERCENT_RE.finditer(masked):
        if _claim(m.start(), m.end()):
            num = _strip_commas_and_trailing_zero(m.group(1))
            canon = f"{num}%"
            found.append(NumericToken("percent", m.group(0), canon, num, "%", m.start(), m.end()))

    # 6. Quantities with explicit units (14.2 ms, 64 MB, 1,500 req/s)
    for m in UNIT_NUM_RE.finditer(masked):
        if _claim(m.start(), m.end()):
            num = _strip_commas_and_trailing_zero(m.group(1))
            raw_u = re.sub(r"\s+", " ", m.group(2).lower().strip())
            unit = UNIT_ALIASES.get(raw_u, raw_u)
            canon = f"{num} {unit}"
            found.append(NumericToken("quantity", m.group(0), canon, num, unit, m.start(), m.end()))

    # 7. Remaining plain numbers (dates, counts, ratios, IDs, decimals)
    for m in PLAIN_NUM_RE.finditer(masked):
        if _claim(m.start(), m.end()):
            raw = m.group(1)
            if "/" in raw or ":" in raw:
                num = raw.replace(",", "")
            else:
                num = _strip_commas_and_trailing_zero(raw)
            found.append(NumericToken("plain", raw, num, num, "", m.start(), m.end()))

    found.sort(key=lambda t: t.start)
    return found


def extract_entities(text: str) -> list[str]:
    """Extract proper nouns, CamelCase terms, and hyphenated capitalized compounds."""
    clean = strip_fenced_code_blocks(text)
    clean = URL_RE.sub(" ", clean)
    clean = EMAIL_RE.sub(" ", clean)
    clean = LATEX_CMD_RE.sub(" ", clean)
    clean = DISPLAY_LATEX_RE.sub(" ", clean)

    entities: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip(".,;:!?()[]{}'\"`")
        if len(t) < 2:
            return
        low = t.lower()
        if low in FUNC_WORDS or low in COMMON_PROPER_STOP:
            return
        if low not in seen:
            seen.add(low)
            entities.append(t)

    # 1. Explicit CamelCase identifiers anywhere (RetryPolicy, AirBook, LayerNorm)
    for m in re.finditer(r"\b([A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b", clean):
        _add(m.group(1))

    # 2. Multi-word or single non-sentence-initial capitalized tokens (including hyphenated compounds)
    # Split into sentences carefully so sentence-initial words aren't miscounted unless multi-word proper phrase
    for line in clean.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("|"):
            continue
        # Find mid-sentence capitalized phrases (1 to 3 words, allowing hyphenated compounds like Mei-Ling or Callaway-Sant'Anna)
        for m in re.finditer(
            r"(?<=[a-z0-9,;:\)\s])\s+([A-Z][A-Za-z0-9'-]{1,}(?:\s+[A-Z][A-Za-z0-9'-]{1,}){0,2})",
            s,
        ):
            # Ignore immediately after sentence-ending punctuation
            pre_idx = m.start()
            before = s[:pre_idx].rstrip()
            if before and before[-1] in ".!?":
                # Still keep multi-word proper names like "Kestrel Analytics" or acronyms like "EBITDA"
                cand = m.group(1)
                words = cand.split()
                if len(words) == 1 and not cand.isupper() and "-" not in cand:
                    continue
            cand = m.group(1).strip()
            # Filter out single capitalized common words
            parts = WORD_RE.findall(cand.lower())
            if not parts:
                continue
            if all(p in FUNC_WORDS or p in COMMON_PROPER_STOP for p in parts):
                continue
            _add(cand)

    return entities


def extract_polarity_cues(text: str) -> list[str]:
    clean = strip_fenced_code_blocks(text)
    cues: list[str] = []
    seen: set[str] = set()
    for kind, pat in POLARITY_PATTERNS.items():
        for m in pat.finditer(clean):
            norm_m = re.sub(r'\s+', ' ', m.group(0).lower().strip())
            tag = f'{kind}:{norm_m}'
            if tag not in seen:
                seen.add(tag)
                cues.append(tag)
    return cues


def extract_citations(text: str) -> list[str]:
    clean = strip_fenced_code_blocks(text)
    cites: list[str] = []
    seen: set[str] = set()

    def _add(c: str) -> None:
        k = re.sub(r"\s+", " ", c.strip())
        if k and k not in seen:
            seen.add(k)
            cites.append(k)

    for m in re.finditer(r"\\cite\{([^}]+)\}", clean):
        _add(m.group(0))
    for m in APA_CITE_RE.finditer(clean):
        _add(m.group(0))
    for m in NUM_CITE_RE.finditer(clean):
        _add(m.group(0))
    return cites


def extract_urls_and_handles(text: str) -> list[str]:
    clean = strip_fenced_code_blocks(text)
    out: list[str] = []
    seen: set[str] = set()
    for pat in (URL_RE, EMAIL_RE, HANDLE_TAG_RE):
        for m in pat.finditer(clean):
            tok = m.group(0).rstrip(".,;:!?")
            if tok.lower() not in seen:
                seen.add(tok.lower())
                out.append(tok)
    return out


def extract_constraints(text: str) -> dict[str, Any]:
    """Extract the full canonical constraint bundle stored on every Cotty-Bench v2 case."""
    num_toks = extract_numeric_tokens(text)
    numbers_units: list[str] = []
    seen_n: set[str] = set()
    for nt in num_toks:
        if nt.canonical not in seen_n:
            seen_n.add(nt.canonical)
            numbers_units.append(nt.canonical)

    tables = extract_markdown_tables(text)
    headings = [m.group(2).strip() for m in MD_HEADING_RE.finditer(strip_fenced_code_blocks(text))]
    list_items = len(MD_LIST_RE.findall(strip_fenced_code_blocks(text)))

    return {
        "numbers_units": numbers_units,
        "entities": extract_entities(text),
        "polarity_cues": extract_polarity_cues(text),
        "code_blocks": extract_fenced_code_blocks(text),
        "inline_code_tokens": extract_inline_code_tokens(text),
        "latex_tokens": extract_latex_tokens(text),
        "markdown_tables": [t["raw"] for t in tables],
        "urls_or_handles": extract_urls_and_handles(text),
        "citation_keys": extract_citations(text),
        "has_greeting": bool(GREETING_RE.search(text)),
        "has_signoff": bool(SIGNOFF_RE.search(text)),
        "markdown_headings": headings,
        "markdown_list_items": list_items,
    }
