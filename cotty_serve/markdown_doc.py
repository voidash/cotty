"""Automatic Structured Markdown / Technical Blog Document Engine for Cotty.

Detects whether user input is structured Markdown (frontmatter, headings, tables,
fenced code, images, raw HTML, bullet lists, italic captions) vs plain prose.
For structured documents:
  1. Locks non-prose blocks 100% untouched (frontmatter, headings, tables, code, HTML, images, HR).
  2. Protects inline markdown links [label](url) and parenthetical non-ASCII scripts (e.g. नेपाल भाषा).
  3. Groups prose & bullets *within* each section into optimal 135-240w units (never mashing
     unrelated sections across ## Headings, keeping tiny <25w captions standalone).
  4. Deterministically aligns multi-block rewrites back to their exact original slots via
     monotonic DP sentence alignment (zero LLM post-editing!).
"""
from __future__ import annotations

import math
import re
from typing import Any

MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
PAREN_NON_ASCII_RE = re.compile(r"(\b[A-Za-z][A-Za-z0-9_-]*)\s*\(([^()]*[^\x00-\x7F][^()]*)\)")
WORD_RE = re.compile(r"[a-z0-9]+")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)?%?")
IDENT_RE = re.compile(r"\b(?:[A-Z]{2,}[A-Z0-9_-]*|[A-Za-z]+[-_][A-Za-z0-9_-]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "at", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that", "these",
    "those", "as", "not", "no", "but", "we", "our", "you", "your", "they", "their", "has",
    "have", "had", "do", "does", "did", "can", "will", "would", "all", "one", "same", "than",
    "more", "most", "also", "still", "only", "just", "here", "there", "when", "where", "which",
}


LATEX_ENV_NAMES = (
    "equation", "equation*", "align", "align*", "gather", "gather*",
    "multline", "multline*", "eqnarray", "eqnarray*", "flalign", "flalign*",
    "tabular", "tabular*", "table", "table*", "figure", "figure*", "subfigure",
    "algorithm", "algorithmic", "lstlisting", "minted", "verbatim",
    "theorem", "lemma", "proof", "proposition", "corollary", "definition", "remark",
    "minipage", "center", "tikzpicture", "pgfpicture", "thebibliography", "IEEEkeywords",
)
LATEX_BEGIN_RE = re.compile(r"^\\begin\{(" + "|".join(re.escape(e) for e in LATEX_ENV_NAMES) + r")\}")
LATEX_SECTION_RE = re.compile(
    r"^(?:\\(?:part|chapter|section|subsection|subsubsection)\*?\{.+\}|\\paragraph\*?\{[^}\n]+\}\s*)$"
)
LATEX_PARA_RUNIN_RE = re.compile(r"^(\\paragraph\*?\{[^}\n]+\}(?:\s*\\label\{[^}\n]+\})?\s+)")
LATEX_CMD_LINE_RE = re.compile(
    r"^\\(?:documentclass|usepackage|title|author|affiliation|email|date|maketitle|tableofcontents|appendix|"
    r"bibliography|bibliographystyle|printbibliography|newcommand|renewcommand|DeclareMathOperator|newtheorem|"
    r"label|caption|centering|includegraphics|vspace|hspace|noindent|newpage|clearpage|pagebreak|"
    r"input|include|graphicspath|hypersetup|keywords|IEEEkeywords|IEEEtriggeratref|"
    r"begin\{(?:document|abstract|itemize|enumerate|description|quote|quotation)\}|"
    r"end\{(?:document|abstract|itemize|enumerate|description|quote|quotation)\})(?:\[[^\]]*\])?(?:\{.*\})?\s*$"
)
INLINE_LATEX_REF_RE = re.compile(r"(?:(?:Table|Figure|Fig\.|Section|Sec\.|Equation|Eq\.|Algorithm|Appendix)~)?\\(?:cite[pt]?|ref|eqref|autoref|cref|Cref|label)(?:\[[^\]]*\])?\{[^}\n]{1,80}\}")
INLINE_BACKTICK_RE = re.compile(r"`([^`\n]{2,120})`")


def _restore_inline_backticks(text: str, orig_text: str) -> str:
    """Re-wrap exact inline code spans (`mimalloc`, `--target ...`) if the rewrite kept the text but dropped backticks."""
    if not orig_text or "`" not in orig_text:
        return text
    out = text
    seen: set[str] = set()
    for m in INLINE_BACKTICK_RE.finditer(orig_text):
        inner = m.group(1)
        if not inner or inner in seen:
            continue
        seen.add(inner)
        wrapped = f"`{inner}`"
        if wrapped in out:
            continue
        # Only re-wrap when exact token appears outside backticks
        if inner in out:
            out = re.sub(rf"(?<!`){re.escape(inner)}(?!`)", lambda _: wrapped, out, count=1)
    return out


def is_poetry_text(text: str) -> bool:
    """Detect stanzaic poetry (multiple short lines separated by blank lines) so line breaks are never collapsed."""
    stanzas = [s.strip().splitlines() for s in re.split(r"\n\s*\n", text.strip()) if s.strip()]
    if len(stanzas) < 2:
        return False
    all_lines = [ln.strip() for st in stanzas for ln in st if ln.strip()]
    if len(all_lines) < 6:
        return False
    # Exclude markdown/lists/headings/code/emails/tweets
    if any(re.match(r"^(?:#|[-*+•→]\s|\d+\.\s|\d+/|```|\||Subject:|Hi\s|Dear\s|\\)", ln) for ln in all_lines):
        return False
    short_ratio = sum(1 for ln in all_lines if 2 <= len(ln.split()) <= 11) / len(all_lines)
    multi_line_stanzas = sum(1 for st in stanzas if len(st) >= 3)
    return short_ratio >= 0.85 and multi_line_stanzas >= 2


def is_latex_document(text: str) -> bool:
    """Return True if the document contains structural LaTeX commands or environments."""
    s = text.strip()
    if re.search(LATEX_BEGIN_RE.pattern, s, flags=re.M):
        return True
    if re.search(LATEX_SECTION_RE.pattern, s, flags=re.M):
        return True
    if re.search(LATEX_CMD_LINE_RE.pattern, s, flags=re.M):
        return True
    if re.search(r"^\s*\\item\s+", s, flags=re.M):
        return True
    if re.search(r"\\(?:cite[pt]?|ref|eqref|textbf|emph|frac|mathcal|mathbb)\{", s):
        return True
    return False


def _sanitize_latex_prose(text: str, orig_text: str = "") -> str:
    """Ensure rewritten LaTeX prose compiles cleanly in Overleaf/pdflatex."""
    # Split around inline math ($...$, \(...\)) and path/ref/cite commands so their internals stay untouched
    parts = re.split(
        r"((?<!\\)\$[^$\n]+\$|\\\([^)\n]+\\\)|\\(?:cite[pt]?|ref|eqref|autoref|cref|Cref|label|rec|path|url|href)(?:\[[^\]]*\])?\{[^}\n]*\})",
        text,
    )
    cleaned: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            cleaned.append(part)
            continue
        # Escape bare % and bare _ outside math/commands so pdflatex never comments lines or throws Missing $
        p = re.sub(r"(?<!\\)%", r"\\%", part)
        p = re.sub(r"(?<!\\)_", r"\\_", p)
        # Convert curly Unicode quotes/dashes to idiomatic LaTeX ASCII
        p = p.replace("\u201c", "``").replace("\u201d", "''").replace("\u2018", "`").replace("\u2019", "'")
        p = p.replace("\u2014", "---").replace("\u2013", "--")
        cleaned.append(p)
    out = "".join(cleaned)
    # Restore any dropped \cite{...} / \ref{...} / \eqref{...} / \label{...} from original block
    if orig_text:
        orig_refs = INLINE_LATEX_REF_RE.findall(orig_text)
        missing = [ref for ref in orig_refs if ref not in out]
        if missing:
            # Attach missing citations/refs cleanly before final period
            suffix = " " + " ".join(missing)
            if out.endswith("."):
                out = out[:-1] + suffix + "."
            else:
                out = out + suffix
    return out


def is_structured_markdown(text: str) -> bool:
    """Return True if text contains structural Markdown/LaTeX/HTML that must be preserved untouched."""
    s = text.strip()
    if s.startswith("---\n") and "\n---\n" in s:
        return True
    if re.search(r"^#{1,6}\s+\S", s, flags=re.M):
        return True
    if re.search(r"^```", s, flags=re.M):
        return True
    if re.search(r"^\$\$", s, flags=re.M) or re.search(r"^\\\[", s, flags=re.M):
        return True
    if re.search(LATEX_BEGIN_RE.pattern, s, flags=re.M) or re.search(LATEX_SECTION_RE.pattern, s, flags=re.M) or re.search(LATEX_CMD_LINE_RE.pattern, s, flags=re.M):
        return True
    if re.search(r"^\s*\\item\s+", s, flags=re.M):
        return True
    if re.search(r"^\|.+\|\s*$", s, flags=re.M) and re.search(r"^\|?[\s:-]+\|[\s|:-]*$", s, flags=re.M):
        return True
    if re.search(r"^!\[.*\]\(.*\)\s*$", s, flags=re.M):
        return True
    if MD_LINK_RE.search(s):
        return True
    if re.search(r"^<(?:figure|table|div|details|audio|video)\b", s, flags=re.M | re.I):
        return True
    # Multiple bullet items (standard Markdown or LinkedIn emoji/arrow bullets)
    bullets = re.findall(r"^(?:[-*+•→▸▪]\s+|\d+\.\s+|(?:✅|🔹|🔸|💡|🚀|📌)\s+)", s, flags=re.M)
    if len(bullets) >= 2:
        return True
    # X / Twitter numbered threads (1/ ..., 2/ ... or 1/5 ..., 2/5 ...)
    tweets = re.findall(r"^(?:\d{1,2}/(?:\d{1,2})?|\(\d{1,2}/\d{1,2}\))\s+\S", s, flags=re.M)
    if len(tweets) >= 2:
        return True
    # LinkedIn / X trailing pure hashtag footer line (#AI #ML #Startups)
    if re.search(r"^#[A-Za-z0-9_]{2,}(?:\s+#[A-Za-z0-9_]{2,})+\s*$", s, flags=re.M):
        return True
    # Structured email envelope (Subject: header, or greeting + sign-off)
    if re.search(r"^(?:Subject|To|From|Cc):\s+\S", s, flags=re.M | re.I):
        return True
    if re.search(r"^(?:Hi|Hey|Hello|Dear)\s+[A-Z][^\n]{0,40}[,:!]\s*$", s, flags=re.M) and re.search(
        r"^(?:Best|Best regards|Kind regards|Warm regards|Regards|Thanks|Thank you|Sincerely|Cheers|Warmly),?\s*$",
        s,
        flags=re.M | re.I,
    ):
        return True
    return False


def strip_md_links(text: str) -> tuple[str, list[tuple[str, str]]]:
    links: list[tuple[str, str]] = []
    def _sub(m: re.Match) -> str:
        lbl, url = m.group(1), m.group(2)
        links.append((lbl, url))
        return lbl
    return MD_LINK_RE.sub(_sub, text), links


def reattach_md_links(text: str, links: list[tuple[str, str]]) -> str:
    seen: set[str] = set()
    unplaced_external: list[tuple[str, str]] = []
    for lbl, url in links:
        if url in seen or not lbl or len(lbl) < 2:
            continue
        if url in text:
            seen.add(url)
            continue
        # Tier 1: exact case-insensitive label match
        idx = text.lower().find(lbl.lower())
        if idx != -1:
            matched = text[idx : idx + len(lbl)]
            text = text[:idx] + f"[{matched}]({url})" + text[idx + len(lbl) :]
            seen.add(url)
            continue
        # Tier 2: distinctive content words/stems from label AND URL slug outside existing markdown links
        lbl_tokens = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]{3,}", lbl) if w.lower() not in STOPWORDS]
        url_slug_tokens = [
            w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]{3,}", re.sub(r"^https?://[^/]+/", "", url))
            if w.lower() not in STOPWORDS and w.lower() not in {"blog", "posts", "blob", "main", "tree", "datasets", "models", "https", "http", "index", "html"}
        ]
        candidates: list[str] = []
        for tok in sorted(lbl_tokens, key=len, reverse=True) + sorted(url_slug_tokens, key=len, reverse=True):
            base = re.sub(r"\.(?:md|json|py|txt|html|pdf)$", "", tok, flags=re.I)
            if len(base) >= 4 and base not in candidates:
                candidates.append(base)
                if base.lower().endswith("ing") and len(base) >= 7:
                    candidates.append(base[:-3])  # licensing -> licens (matches license)
        placed = False
        # Split on existing markdown links so we never nest links inside links
        parts = re.split(r"(\[[^\]]+\]\([^)]+\))", text)
        for cand in candidates:
            pat = re.compile(rf"\b({re.escape(cand)}[A-Za-z0-9_-]*)\b", re.I)
            for pi in range(0, len(parts), 2):
                m = pat.search(parts[pi])
                if m:
                    parts[pi] = parts[pi][: m.start()] + f"[{m.group(1)}]({url})" + parts[pi][m.end() :]
                    placed = True
                    break
            if placed:
                text = "".join(parts)
                seen.add(url)
                break
        if not placed and (url.startswith("http://") or url.startswith("https://") or url.startswith("/")):
            seen.add(url)
            unplaced_external.append((lbl.strip(), url))
    # Tier 3: preserve any remaining paraphrased external/site links cleanly at paragraph end
    if unplaced_external:
        refs = ", ".join(f"[{lbl}]({url})" for lbl, url in unplaced_external)
        text = text.rstrip()
        if text and text[-1] in ".!?":
            text = f"{text[:-1]} ({refs}){text[-1]}"
        else:
            text = f"{text} ({refs})"
    return text


def mask_paren_non_ascii(text: str) -> tuple[str, list[tuple[str, str]]]:
    pairs: list[tuple[str, str]] = []
    def _sub(m: re.Match) -> str:
        anchor, non_ascii = m.group(1), m.group(2)
        pairs.append((anchor, non_ascii))
        return anchor
    return PAREN_NON_ASCII_RE.sub(_sub, text), pairs


def restore_paren_non_ascii(text: str, pairs: list[tuple[str, str]]) -> str:
    for anchor, non_ascii in pairs:
        if non_ascii in text:
            continue
        m = re.search(rf"\b{re.escape(anchor)}\b", text)
        if m:
            text = text[: m.end()] + f" ({non_ascii})" + text[m.end() :]
    return text


_INLINE_MATH_RE = re.compile(
    r"(?:"
    r"\$\$[\s\S]+?\$\$"
    r"|\\\\\[[\s\S]+?\\\\\]"
    r"|\\\[[\s\S]+?\\\]"
    r"|\\\\\([^\n]+?\\\\\)"
    r"|\\\([^\n]+?\\\)"
    r"|(?<!\\)\$(?!\s|\d+(?:[.,]\d+)?(?:\s*(?:k|m|b|bn|million|billion|/hr|/mo|\b)))(?:\\.|[^$\n])+?(?<!\s)\$"
    r")"
)


def mask_inline_math(text: str) -> tuple[str, dict[str, str]]:
    """Replace inline/display LaTeX math spans (\\(...\\), \\(...\\), \\[...\\], $...$, $$...$$)
    with stable atomic placeholders MATH1, MATH2, ... (reusing the same ID for identical spans)
    so the realizer never corrupts notation (e.g. \\mathcal{H}^k -> Churchk) or drops formulas."""
    span_to_key: dict[str, str] = {}
    key_to_span: dict[str, str] = {}

    def _sub(m: re.Match) -> str:
        raw = m.group(0)
        k = span_to_key.get(raw)
        if k is None:
            k = f"MATH{len(key_to_span) + 1}"
            span_to_key[raw] = k
            key_to_span[k] = raw
        return k

    masked = _INLINE_MATH_RE.sub(_sub, text)
    return masked, key_to_span


def restore_inline_math(text: str, math_map: dict[str, str]) -> str:
    """Restore MATH1, MATH2, ... back to their exact byte-for-byte original LaTeX expressions."""
    if not math_map:
        return text
    # Sort longest key first (MATH10 before MATH1)
    for k in sorted(math_map.keys(), key=len, reverse=True):
        orig = math_map[k]
        # Unwrap ONLY if the LLM wrapped MATH1 in $, \\(...\\), \\(...\\), or backticks (never eat surrounding spaces!)
        pat = re.compile(rf"(?:\\\\\(|\\\(|`|\$)?\b{re.escape(k)}\b(?:\\\\\)|\\\)|`|\$)?")
        text = pat.sub(lambda _m, _o=orig: _o, text)
    return text


def parse_md_blocks(md: str) -> list[dict[str, Any]]:
    """Split markdown into ordered typed blocks, keeping non-prose 100% untouched."""
    # Unwrap accidental full-document ```markdown ... ``` / ```md ... ``` wrapper from LLM copy-paste
    m_wrap = re.match(r"^\s*```(?:markdown|md)\s*\n(.*?)\n```\s*$", md, flags=re.S | re.I)
    if m_wrap:
        md = m_wrap.group(1)
    blocks: list[dict[str, Any]] = []
    lines = md.splitlines()
    i = 0
    n = len(lines)

    if n > 0 and lines[0].strip() == "---":
        j = 1
        while j < n and lines[j].strip() != "---":
            j += 1
        if j < n:
            blocks.append({"type": "frontmatter", "text": "\n".join(lines[: j + 1])})
            i = j + 1

    # Lock full LaTeX preamble (everything up through \begin{document} and \maketitle if within 45 lines after it)
    if i == 0 and any(ln.strip().startswith(r"\documentclass") for ln in lines[:15]):
        doc_idx = next((idx for idx, ln in enumerate(lines) if r"\begin{document}" in ln), -1)
        if doc_idx != -1:
            end_pre = doc_idx + 1
            mk_idx = next(
                (idx for idx in range(doc_idx + 1, min(n, doc_idx + 50)) if lines[idx].strip() == r"\maketitle"),
                -1,
            )
            if mk_idx != -1:
                end_pre = mk_idx + 1
            while end_pre < n and (not lines[end_pre].strip() or lines[end_pre].strip().startswith("%")):
                end_pre += 1
            blocks.append({"type": "latex_preamble", "text": "\n".join(lines[:end_pre]).rstrip()})
            i = end_pre

    while i < n:
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1
            continue

        if s.startswith("```"):
            j = i + 1
            while j < n and not lines[j].strip().startswith("```"):
                j += 1
            end = min(n, j + 1)
            blocks.append({"type": "code", "text": "\n".join(lines[i:end])})
            i = end
            continue

        # Display LaTeX: $$...$$ (single-line or multi-line)
        if s.startswith("$$"):
            if len(s) >= 4 and s.endswith("$$"):
                blocks.append({"type": "math", "text": ln})
                i += 1
                continue
            j = i + 1
            while j < n and not lines[j].strip().endswith("$$"):
                j += 1
            end = min(n, j + 1)
            blocks.append({"type": "math", "text": "\n".join(lines[i:end])})
            i = end
            continue

        # Display LaTeX: \[...\]
        if s.startswith(r"\["):
            if r"\]" in s:
                blocks.append({"type": "math", "text": ln})
                i += 1
                continue
            j = i + 1
            while j < n and r"\]" not in lines[j]:
                j += 1
            end = min(n, j + 1)
            blocks.append({"type": "math", "text": "\n".join(lines[i:end])})
            i = end
            continue

        # LaTeX display environments: \begin{equation|align|tabular|figure|...}...\end{...}
        m_env = LATEX_BEGIN_RE.match(s)
        if m_env:
            env_name = m_env.group(1)
            end_pat = f"\\end{{{env_name}}}"
            if end_pat in s:
                blocks.append({"type": "math", "text": ln})
                i += 1
                continue
            j = i + 1
            while j < n and end_pat not in lines[j]:
                j += 1
            end = min(n, j + 1)
            blocks.append({"type": "math", "text": "\n".join(lines[i:end])})
            i = end
            continue

        # LaTeX full-line comments (% ...) stay 100% untouched
        if s.startswith("%"):
            j = i + 1
            while j < n and lines[j].strip().startswith("%"):
                j += 1
            blocks.append({"type": "latex_comment", "text": "\n".join(lines[i:j])})
            i = j
            continue

        # LaTeX sectioning headers (\section{...}, \subsection{...}, etc.) & document/env commands
        if LATEX_SECTION_RE.match(s):
            blocks.append({"type": "heading", "text": ln})
            i += 1
            continue

        if LATEX_CMD_LINE_RE.match(s):
            blocks.append({"type": "latex_cmd", "text": ln})
            i += 1
            continue

        # LaTeX \item list entries (preserved as bullet blocks with '\item ' prefix)
        if re.match(r"^\\item\s+", s):
            j = i
            while j < n and lines[j].strip():
                b_ln = lines[j].strip()
                if b_ln.startswith(("$$", r"\[", "```")) or LATEX_BEGIN_RE.match(b_ln) or LATEX_CMD_LINE_RE.match(b_ln):
                    break
                if re.match(r"^\\item\s+", b_ln):
                    blocks.append({"type": "bullet", "text": b_ln})
                elif blocks and blocks[-1]["type"] == "bullet":
                    blocks[-1]["text"] += " " + b_ln
                else:
                    blocks.append({"type": "prose", "text": b_ln})
                j += 1
            i = j
            continue

        if s.startswith("<") and not s.startswith("<http"):
            tag_m = re.match(r"^<([a-zA-Z0-9]+)\b", s)
            tag = tag_m.group(1).lower() if tag_m else ""
            if tag in {"div", "details", "table", "figure", "style", "script", "section", "audio", "video", "svg"}:
                depth = 0
                j = i
                open_re = re.compile(rf"<{tag}\b[^>]*>", re.I)
                close_re = re.compile(rf"</{tag}>", re.I)
                while j < n:
                    depth += len(open_re.findall(lines[j]))
                    depth -= len(close_re.findall(lines[j]))
                    j += 1
                    if depth <= 0:
                        break
                blocks.append({"type": "html", "text": "\n".join(lines[i:j])})
                i = j
                continue
            j = i + 1
            while j < n and lines[j].strip():
                j += 1
            blocks.append({"type": "html", "text": "\n".join(lines[i:j])})
            i = j
            continue

        if s.startswith("|") or (i + 1 < n and re.match(r"^\s*\|?[\s:-]+\|[\s|:-]*$", lines[i + 1])):
            j = i
            while j < n and lines[j].strip() and ("|" in lines[j]):
                j += 1
            blocks.append({"type": "table", "text": "\n".join(lines[i:j])})
            i = j
            continue

        if re.match(r"^#{1,6}\s+", s):
            blocks.append({"type": "heading", "text": ln})
            i += 1
            continue

        # Standalone bold section headers (**Submission details**, **Architecture & training summary**, etc.)
        if re.match(r"^\*\*[^*\n]{2,100}\*\*\s*$", s):
            blocks.append({"type": "heading", "text": ln})
            i += 1
            continue

        # Email envelope lines (Subject/To/From/Cc, short greeting, trailing sign-off) stay verbatim
        # Normalize classic AI em-dash (" — ") inside Subject: headers to plain ASCII " - "
        if re.match(r"^(?:Subject|To|From|Cc|Bcc|Date):\s+\S", s, flags=re.I):
            clean_hdr = re.sub(r"\s+\u2014\s+", " - ", ln) if re.match(r"^Subject:", s, flags=re.I) else ln
            blocks.append({"type": "email_meta", "text": clean_hdr})
            i += 1
            continue
        if (
            i < 6
            and len(s) <= 60
            and re.match(r"^(?:Hi|Hey|Hello|Dear|Good morning|Good afternoon)\s+[^.\n]{1,45}[,:!]?\s*$", s)
            and (i + 1 >= n or not lines[i + 1].strip())
        ):
            blocks.append({"type": "email_meta", "text": ln})
            i += 1
            continue
        if (
            i >= max(1, n - 6)
            and re.match(
                r"^(?:Best|Best regards|Kind regards|Warm regards|Regards|Thanks|Thank you|Sincerely|Cheers|Warmly|Yours|All the best),?\s*$",
                s,
                flags=re.I,
            )
        ):
            j = i + 1
            while j < n and lines[j].strip() and len(lines[j].strip()) <= 60 and (j - i) <= 4:
                j += 1
            blocks.append({"type": "email_meta", "text": "\n".join(lines[i:j])})
            i = j
            continue

        if re.match(r"^!\[.*\]\(.*\)$", s):
            blocks.append({"type": "image", "text": ln})
            i += 1
            continue

        if re.match(r"^([-*_])\1{2,}$", s):
            blocks.append({"type": "hr", "text": ln})
            i += 1
            continue

        # Trailing pure hashtag footer lines (#AI #ML #Engineering) stay verbatim
        if re.match(r"^#[A-Za-z0-9_]{2,}(?:\s+#[A-Za-z0-9_]{2,})*\s*$", s):
            blocks.append({"type": "social_tags", "text": ln})
            i += 1
            continue

        # X / Twitter numbered thread items (1/ ..., 2/5 ..., (1/4) ...) stay per-tweet with locked prefix
        if re.match(r"^(?:\d{1,2}/(?:\d{1,2})?|\(\d{1,2}/\d{1,2}\))\s+\S", s):
            j = i + 1
            while j < n and lines[j].strip():
                st_j = lines[j].strip()
                if re.match(r"^(?:\d{1,2}/(?:\d{1,2})?|\(\d{1,2}/\d{1,2}\))\s+\S", st_j) or re.match(r"^#[A-Za-z0-9_]{2,}(?:\s+#[A-Za-z0-9_]{2,})*\s*$", st_j):
                    break
                j += 1
            blocks.append({"type": "tweet", "text": "\n".join(lines[i:j]).strip()})
            i = j
            continue

        if re.match(r"^([-*+•→▸▪]\s+|\d+\.\s+|(?:✅|🔹|🔸|💡|🚀|📌)\s+)", s):
            j = i
            while j < n and lines[j].strip():
                b_ln = lines[j].strip()
                if b_ln.startswith(("$$", r"\[", "```")) or LATEX_BEGIN_RE.match(b_ln) or LATEX_CMD_LINE_RE.match(b_ln):
                    break
                if re.match(r"^([-*+•→▸▪]\s+|\d+\.\s+|(?:✅|🔹|🔸|💡|🚀|📌)\s+)", b_ln):
                    blocks.append({"type": "bullet", "text": b_ln})
                elif blocks and blocks[-1]["type"] == "bullet" and lines[j].startswith((" ", "\t")):
                    blocks[-1]["text"] += " " + b_ln
                else:
                    break
                j += 1
            i = j
            continue

        prev_type = blocks[-1]["type"] if blocks else ""
        if prev_type in {"image", "table", "html"} and (
            (s.startswith("_") and s.endswith("_") and len(s) > 2)
            or (s.startswith("*") and s.endswith("*") and not s.startswith("**") and len(s) > 2)
        ):
            blocks.append({"type": "caption", "text": s})
            i += 1
            continue

        j = i
        while j < n and lines[j].strip() and not lines[j].strip().startswith(("#", "```", "|", "<", "![", "$$", r"\[", "%")):
            st_j = lines[j].strip()
            if j > i and (
                re.match(r"^([-*+]\s+|\d+\.\s+|\\item\s+)", st_j)
                or re.match(r"^\*\*[^*\n]{2,100}\*\*\s*$", st_j)
                or LATEX_BEGIN_RE.match(st_j)
                or LATEX_SECTION_RE.match(st_j)
                or LATEX_CMD_LINE_RE.match(st_j)
            ):
                break
            j += 1
        txt = "\n".join(lines[i:j]).strip()
        if prev_type in {"image", "table", "html"} and (
            (txt.startswith("_") and txt.endswith("_"))
            or (txt.startswith("*") and txt.endswith("*") and not txt.startswith("**"))
        ):
            blocks.append({"type": "caption", "text": txt})
        else:
            blocks.append({"type": "prose", "text": txt})
        i = j

    return blocks


def clean_subblock(block: dict[str, Any]) -> dict[str, Any]:
    orig_md = block["text"]
    btype = block["type"]
    is_tldr = orig_md.lstrip().startswith("**TL;DR.**")
    is_caption = btype == "caption"
    is_bullet = btype == "bullet"
    is_tweet = btype == "tweet"
    bullet_prefix = ""
    plain_src, links = strip_md_links(orig_md)
    plain_src, non_ascii_pairs = mask_paren_non_ascii(plain_src)

    if is_caption:
        plain_clean = plain_src.strip().strip("_*").strip()
    elif is_tweet:
        m_tw = re.match(r"^((?:\d{1,2}/(?:\d{1,2})?|\(\d{1,2}/\d{1,2}\))\s+)", plain_src.strip())
        if m_tw:
            bullet_prefix = m_tw.group(1)
            plain_clean = plain_src.strip()[len(bullet_prefix):].strip()
        else:
            plain_clean = plain_src.strip()
    elif is_bullet:
        # Keep ONLY the list marker ("- " / "1. " / "→ " / "✅ ") untouched; let the model rewrite bold lead-ins
        # ("**Not the best...**") so parallel LLM bullet templates don't trigger Detector AI detection!
        m_lead = re.match(r"^(\\item\s+|[-*+•→▸▪]\s+|\d+\.\s+|(?:✅|🔹|🔸|💡|🚀|📌)\s+)", plain_src.strip())
        if m_lead:
            bullet_prefix = m_lead.group(0)
            plain_clean = plain_src.strip()[len(bullet_prefix) :].strip().replace("**", "")
        else:
            bullet_prefix = "- "
            plain_clean = plain_src.strip().replace("**", "")
    elif is_tldr:
        plain_clean = plain_src.replace("**TL;DR.**", "").strip()
    else:
        m_para = LATEX_PARA_RUNIN_RE.match(plain_src.strip())
        if m_para:
            bullet_prefix = m_para.group(1)
            plain_clean = plain_src.strip()[len(bullet_prefix):].strip()
        else:
            plain_clean = plain_src.strip()

    return {
        "orig_md": orig_md,
        "type": btype,
        "plain": plain_clean,
        "words": len(plain_clean.split()),
        "links": links,
        "non_ascii_pairs": non_ascii_pairs,
        "is_tldr": is_tldr,
        "is_caption": is_caption,
        "is_bullet": is_bullet,
        "is_tweet": is_tweet,
        "bullet_prefix": bullet_prefix,
    }


def format_subblock(text: str, meta: dict[str, Any], *, is_latex_doc: bool = False) -> str:
    if not text or not text.strip():
        return ""
    t = restore_paren_non_ascii(reattach_md_links(text.strip(), meta["links"]), meta["non_ascii_pairs"])
    t = re.sub(r"\s*\n\s*", " ", t).strip()
    t = _restore_inline_backticks(t, meta.get("orig_md", ""))
    if is_latex_doc:
        t = _sanitize_latex_prose(t, orig_text=meta.get("orig_md", ""))
    if meta["is_caption"]:
        t = "_" + t.strip("_*").strip() + "_"
    elif meta.get("is_tweet"):
        t = meta["bullet_prefix"] + re.sub(r"^(?:\d{1,2}/(?:\d{1,2})?|\(\d{1,2}/\d{1,2}\))\s+", "", t).strip()
    elif meta["is_bullet"]:
        t = meta["bullet_prefix"] + t.lstrip("-*•→▸▪ ").strip()
    elif meta["is_tldr"] and not t.lstrip().startswith("**TL;DR.**"):
        t = "**TL;DR.** " + t
    elif meta.get("bullet_prefix") and meta["bullet_prefix"].startswith(r"\paragraph"):
        if not t.lstrip().startswith(r"\paragraph"):
            t = meta["bullet_prefix"] + t
    return t


def build_section_units(
    blocks: list[dict[str, Any]],
    max_words: int = 240,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """Group prose & bullets cleanly *within* each heading section (up to max_words),
    never mashing unrelated sections across headings. Short (<30w) captions stay standalone."""
    metas: dict[int, dict[str, Any]] = {}
    units: list[dict[str, Any]] = []
    cur_ids: list[int] = []
    cur_w = 0

    def _flush() -> None:
        nonlocal cur_ids, cur_w
        if cur_ids:
            units.append({"kind": "section_group", "block_ids": list(cur_ids), "words": cur_w, "is_caption": False})
            cur_ids = []
            cur_w = 0

    is_email_doc = any(b["type"] == "email_meta" for b in blocks)
    # Compact single-section social/LinkedIn/short post (<=155w, no headings/code/tables/math/tweets/email_meta):
    # keep prose + bullets + closing question as ONE coherent unit so 12-word questions are never isolated
    # into hallucinated answers while trailing #hashtags (social_tags) still remain 100% verbatim!
    non_tag_types = {b["type"] for b in blocks if b["type"] != "social_tags"}
    if (not is_email_doc) and non_tag_types and non_tag_types.issubset({"prose", "bullet", "caption"}):
        tmp_metas: dict[int, dict[str, Any]] = {}
        tmp_ids: list[int] = []
        tot_w = 0
        for bi, b in enumerate(blocks):
            if b["type"] == "social_tags":
                continue
            m = clean_subblock(b)
            tmp_metas[bi] = m
            tmp_ids.append(bi)
            tot_w += m["words"]
        if tmp_ids and 35 <= tot_w <= 155:
            return [{"kind": "section_group", "block_ids": tmp_ids, "words": tot_w, "is_caption": False}], tmp_metas

    for bi, b in enumerate(blocks):
        bt = b["type"]
        if bt not in {"prose", "bullet", "caption", "tweet"}:
            # Never bridge prose across headings, display math, tables, code blocks, images, social_tags, or HTML!
            _flush()
            continue
        meta = clean_subblock(b)
        metas[bi] = meta
        w = meta["words"]
        if bt == "tweet":
            # Rewrite every tweet in an X thread strictly independently so tweets never merge or overflow!
            _flush()
            units.append({"kind": "section_group", "block_ids": [bi], "words": w, "is_caption": False, "is_tweet": True})
            continue
        next_bt = blocks[bi + 1]["type"] if (bi + 1 < len(blocks)) else ""
        if bt == "bullet":
            # Keep structured spec/metric/hash bullets (e.g. "- ZIP SHA256: ...", "- EOT: +0 ms = 0.849")
            # 100% verbatim; inside emails, NEVER lock prose/date bullets verbatim (let the model rewrite them)!
            orig_b = b["text"]
            is_kv_spec = bool(
                re.search(r"\b[0-9a-f]{24,}\b", orig_b, re.I)
                or re.search(r"=\s*\d", orig_b)
                or (
                    not is_email_doc
                    and re.match(r"^(?:[-*+]\s+|\d+\.\s+)[A-Za-z0-9 /()_-]{2,45}:\s+", orig_b.strip())
                    and w <= 18
                )
            )
            if (not is_email_doc and w <= 8) or is_kv_spec:
                _flush()
                units.append({"kind": "skip_short", "block_ids": [bi], "words": w, "is_caption": False})
                continue
        if w < 10:
            # Inside emails, ALWAYS merge short closing/lead-in sentences ("Would this work for you?")
            # and short date bullets into the email body chunk as flowing prose so untouched AI boilerplate
            # and stray "- " bullet markers on rewritten sentences never corrupt the email!
            if is_email_doc or (bt == "prose" and next_bt == "bullet" and len(blocks[bi + 1]["text"].split()) > 10) or (bt == "bullet" and (cur_ids or next_bt == "bullet")):
                if is_email_doc and bt == "bullet":
                    meta["is_bullet"] = False
                    meta["bullet_prefix"] = ""
                    b["type"] = "prose"
                if cur_ids and cur_w + w > max_words:
                    _flush()
                cur_ids.append(bi)
                cur_w += w
                continue
            _flush()
            units.append({"kind": "skip_short", "block_ids": [bi], "words": w, "is_caption": meta["is_caption"]})
            continue
        if meta["is_caption"] and w <= 32:
            _flush()
            units.append({"kind": "caption", "block_ids": [bi], "words": w, "is_caption": True})
            continue
        # Group consecutive short bullets (<=28w each) together so 10-word bullets in Slack/LinkedIn
        # get shared list context and never expand into 60-word hallucinations; keep long bullets (>28w) standalone.
        if bt == "bullet":
            if w <= 28:
                if cur_ids and (blocks[cur_ids[-1]]["type"] != "bullet" or cur_w + w > 140):
                    _flush()
                cur_ids.append(bi)
                cur_w += w
                continue
            _flush()
            units.append({"kind": "section_group", "block_ids": [bi], "words": w, "is_caption": False})
            continue
        # Never mix a prose paragraph into an open short-bullet group
        if cur_ids and blocks[cur_ids[-1]]["type"] == "bullet":
            _flush()
        # Group adjacent section prose paragraphs together up to max_words,
        # but split earlier when a dense technical section already holds >=8 numbers
        # so the 12B realizer never drops exact benchmark/ablation numbers!
        cur_nums = sum(len(NUM_RE.findall(metas[x]["plain"])) for x in cur_ids)
        this_nums = len(NUM_RE.findall(meta["plain"]))
        if cur_ids and (cur_w + w > max_words or (cur_nums >= 6 and cur_nums + this_nums > 10 and cur_w >= 85)):
            _flush()
        cur_ids.append(bi)
        cur_w += w
    _flush()
    return units, metas


def split_sentences(text: str) -> list[str]:
    s = re.sub(r"\s+", " ", text.strip())
    if not s:
        return []
    protected = re.sub(r"\b(e\.g|i\.e|vs|Dr|Mr|Mrs|Ms|Prof|No|Fig|Eq|St)\.", r"\1<DOT>", s)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\u0900-\u097F])", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()] or [s]


def _features(text: str) -> tuple[set[str], set[str], set[str]]:
    words = {w for w in WORD_RE.findall(text.lower()) if len(w) >= 3 and w not in STOPWORDS}
    nums = {m.replace(",", "").rstrip("%") for m in NUM_RE.findall(text)}
    ids = {m.lower() for m in IDENT_RE.findall(text)}
    return words, nums, ids


def _sim(a: tuple[set[str], set[str], set[str]], b: tuple[set[str], set[str], set[str]]) -> float:
    sw, sn, si = a
    bw, bn, bi = b
    score = 0.0
    if sw and bw:
        score += 2.0 * len(sw & bw) / math.sqrt(len(sw) * len(bw))
    if sn and bn:
        score += 3.5 * len(sn & bn) / max(1, len(sn))
    if si and bi:
        score += 2.5 * len(si & bi) / max(1, len(si))
    return score


def align_rewrite_to_subblocks(rewritten: str, sub_plains: list[str]) -> list[str]:
    """Deterministically map a multi-block rewrite monotonically back to its M original blocks."""
    m = len(sub_plains)
    if m == 1:
        return [rewritten.strip()]

    paras = [p.strip() for p in re.split(r"\n\s*\n", rewritten.strip()) if p.strip()]
    blk_feats = [_features(p) for p in sub_plains]
    if len(paras) == m:
        p_feats = [_features(p) for p in paras]
        if sum(_sim(p_feats[i], blk_feats[i]) for i in range(m)) > 0.25 * m:
            return paras

    sents = split_sentences(rewritten)
    n = len(sents)
    if n < m:
        if len(paras) >= m:
            return paras[: m - 1] + [" ".join(paras[m - 1 :])]
        # NEVER chop sentences mid-sentence by raw word count!
        # Assign each complete sentence monotonically to its best-matching subblock,
        # leaving merged/redundant subblocks empty (assemble_markdown drops empty blocks).
        if len(paras) > 1 and len(paras) <= m:
            out = [""] * m
            # Spread paragraphs monotonically across slots
            step = m / len(paras)
            for pi, ptxt in enumerate(paras):
                slot = min(m - 1, int(round(pi * step)))
                while slot < m and out[slot]:
                    slot += 1
                if slot < m:
                    out[slot] = ptxt
                else:
                    out[-1] = (out[-1] + " " + ptxt).strip()
            return out
        # Monotonic assignment of n complete sentences across m slots (some slots stay "")
        out = [""] * m
        if n == 0:
            out[0] = rewritten.strip()
            return out
        s_feats_short = [_features(s) for s in sents]
        last_slot = -1
        for j, sent in enumerate(sents):
            lo = last_slot + 1
            hi = m - (n - j)
            best_i = lo
            best_sc = -1e9
            for i in range(lo, hi + 1):
                sc = _sim(s_feats_short[j], blk_feats[i])
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
            out[best_i] = sent
            last_slot = best_i
        return out

    s_feats = [_features(s) for s in sents]
    src_wc = [max(1, len(p.split())) for p in sub_plains]
    tot_src = sum(src_wc)
    sent_wc = [max(1, len(s.split())) for s in sents]
    tot_sent = sum(sent_wc)

    blk_centers, acc = [], 0.0
    for w in src_wc:
        blk_centers.append((acc + 0.5 * w) / tot_src)
        acc += w
    sent_centers, acc = [], 0.0
    for w in sent_wc:
        sent_centers.append((acc + 0.5 * w) / tot_sent)
        acc += w

    score = [[0.0] * m for _ in range(n)]
    for j in range(n):
        for i in range(m):
            pos_bonus = 0.35 * max(0.0, 1.0 - 2.0 * abs(sent_centers[j] - blk_centers[i]))
            score[j][i] = _sim(s_feats[j], blk_feats[i]) + pos_bonus

    NEG = -1e9
    dp = [[NEG] * n for _ in range(m)]
    back = [[-1] * n for _ in range(m)]
    pref = [[0.0] * (n + 1) for _ in range(m)]
    for i in range(m):
        for j in range(n):
            pref[i][j + 1] = pref[i][j] + score[j][i]

    for j in range(n - m + 1):
        dp[0][j] = pref[0][j + 1]
    for i in range(1, m):
        for j in range(i, n - (m - 1 - i)):
            best_val, best_k = NEG, -1
            for k in range(i - 1, j):
                val = dp[i - 1][k] + (pref[i][j + 1] - pref[i][k + 1])
                if val > best_val:
                    best_val, best_k = val, k
            dp[i][j] = best_val
            back[i][j] = best_k

    cuts = [0] * (m + 1)
    cuts[m] = n
    cur_j = n - 1
    for i in range(m - 1, 0, -1):
        prev_j = back[i][cur_j]
        cuts[i] = prev_j + 1
        cur_j = prev_j

    return [" ".join(sents[cuts[i] : cuts[i + 1]]).strip() for i in range(m)]


def assemble_markdown(blocks: list[dict[str, Any]], block_texts: dict[int, str]) -> str:
    out_parts: list[tuple[str, str]] = []
    for bi, b in enumerate(blocks):
        txt = (block_texts[bi] if bi in block_texts else b["text"]).strip()
        if not txt:
            continue
        out_parts.append((b["type"], txt))
    rendered: list[str] = []
    for k, (bt, txt) in enumerate(out_parts):
        prev_bt, prev_txt = out_parts[k - 1] if k > 0 else ("", "")
        join_single_nl = False
        if k > 0:
            if bt == "bullet" and prev_bt == "bullet":
                join_single_nl = True
            elif bt == "latex_cmd" and prev_bt == "latex_cmd" and not prev_txt.startswith("\\end{"):
                join_single_nl = True
            elif prev_bt == "heading" and bt == "latex_cmd" and txt.startswith("\\label{"):
                join_single_nl = True
            elif prev_bt == "latex_cmd" and prev_txt.startswith("\\begin{"):
                join_single_nl = True
            elif bt == "latex_cmd" and txt.startswith("\\end{"):
                join_single_nl = True
            elif prev_bt == "latex_comment":
                join_single_nl = True
        if join_single_nl:
            rendered[-1] = rendered[-1] + "\n" + txt
        else:
            rendered.append(txt)
    return "\n\n".join(rendered) + "\n"
