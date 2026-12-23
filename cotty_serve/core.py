"""Core pure-Python rewriting utilities for humanizer serving:
- Chunking & length/density profile routing
- Greeting/sign-off-preserving sentence deordering (fixes Slack ordering quirk)
- Deterministic det_ok quality & fidelity guards
- Strict Qwen2.5-14B-Instruct verification prompt & JSON parser
"""
from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass
from typing import Any

OPEN_TPL = "<source>\n{source}\n</source>\n<article>\n"
CLOSE_TAG = "\n</article>"


def format_rewrite_prompt(source: str, author: str = "", style_ref: str = "") -> str:
    """Build serving prompt matching Cotty SFT/DPO format (<source>...</source><article>...)."""
    parts: list[str] = []
    if author and author.strip():
        parts.append(f"<author>{author.strip()}</author>")
    if style_ref and style_ref.strip():
        parts.append(f"<style_reference>\n{style_ref.strip()}\n</style_reference>")
    parts.append(OPEN_TPL.format(source=source.strip()))
    return "\n".join(parts)


CURRENCY_DOLLAR_RE = re.compile(r"(?<!\$)\$\d[\d,.]*(?:[kKmMbB])?(?=[\s.,;:!?)}\]-]|$)")
INLINE_LATEX_DOLLAR_RE = re.compile(r"(?<!\$)\$(?!\$|\s)([^$\n]{1,260}?)(?<!\s|\$)\$(?!\$)")
INLINE_LATEX_PAREN_RE = re.compile(r"\\{1,2}\((.{1,260}?)\\{1,2}\)")
INLINE_LATEX_REF_RE = re.compile(r"(?:(?:Table|Figure|Fig\.|Section|Sec\.|Equation|Eq\.|Algorithm|Appendix)~)?\\(?:(?:[a-zA-Z]*cite[a-zA-Z*]*)|(?:[a-zA-Z]*ref)|label)(?:\[[^\]]*\])?\{[^}\n]{1,80}\}")
INLINE_CODE_RE = re.compile(r"`([^`\n]{2,120})`")
ORDERED_TEXT_RE = re.compile(
    r"(?:^\s*(?:1\.|Step\s+1|First,|Initially,)|\\(?:frac|sum|int|alpha|beta|gamma|theta|lambda|mathcal|mathbb|text)\b|"
    r"\b(?:Theorem|Lemma|Proposition|Proof|Algorithm|Equation|Figure|Table|Section)\s+\d+|\$\S+.*\$)",
    re.M,
)


def has_ordered_structure(text: str) -> bool:
    """True when prose has explicit logical/mathematical/stepwise order that must NOT be deordered."""
    return bool(ORDERED_TEXT_RE.search(text))


def _extract_inline_protected(text: str) -> list[str]:
    tokens: list[str] = []
    # Mask currency tokens like "$50" or "$1.5M" BEFORE scanning for inline $...$ math pairs!
    masked = CURRENCY_DOLLAR_RE.sub(" USD ", text)
    for m in INLINE_LATEX_DOLLAR_RE.finditer(masked):
        inner = m.group(1).strip()
        if re.search(r"[\\=^_<>+\-*/]|[A-Za-z]", inner):
            tokens.append(inner)
    for m in INLINE_LATEX_PAREN_RE.finditer(text):
        inner = m.group(1).strip()
        if inner:
            tokens.append(inner)
    for m in INLINE_LATEX_REF_RE.finditer(text):
        tokens.append(m.group(0).strip())
    for m in INLINE_CODE_RE.finditer(text):
        full_code = m.group(0).strip()
        if full_code:
            tokens.append(full_code)
    return tokens


def _norm_math_expr(s: str) -> str:
    """Normalize whitespace and markdown-escaped underscores inside LaTeX math for exact content matching."""
    s = s.replace(r"\_", "_")
    s = re.sub(r"\s+", "", s)
    return s


def latex_code_recall(src: str, cand: str) -> tuple[float, bool]:
    """Verify inline LaTeX expressions ($...$, \\(...\\), Table~\\ref{...}) and backticked code spans (`...`) survive verbatim."""
    toks = _extract_inline_protected(src)
    if not toks:
        return 1.0, True
    cand_norm = _norm_math_expr(cand)
    hits = 0
    for tok in toks:
        if tok.startswith("`") and tok.endswith("`"):
            # Require exact code content (with or without backticks, though backticks are restored downstream)
            inner = tok[1:-1].strip()
            if tok in cand or inner in cand:
                hits += 1
        elif tok in cand or _norm_math_expr(tok) in cand_norm:
            hits += 1
    rec = round(hits / len(toks), 3)
    # Also ensure balanced \( ... \) delimiters if source uses \( ... \)
    delims_ok = True
    if r"\(" in src or r"\\(" in src:
        if cand.count(r"\(") != cand.count(r"\)"):
            delims_ok = False
    return rec, (hits == len(toks) and delims_ok)

NUM_RE = re.compile(r"(?<![A-Za-z0-9,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")
EMBEDDED_NUM_RE = re.compile(r"(?<=[A-Za-z_-])\d+(?:\.\d+)?|(?<![A-Za-z0-9,])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?=[A-Za-z%])")
WORD_RE = re.compile(r"[a-z0-9']+")
IDENT_RE = re.compile(r"\b(?:[A-Z]{2,}[A-Z0-9_-]*|[A-Za-z]+_[A-Za-z0-9_]+|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b")
NON_ASCII_WORD_RE = re.compile(r"[^\x00-\x7F]{2,}")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
SOCIAL_TAG_RE = re.compile(r"(?<!\w)[@#][A-Za-z0-9_][A-Za-z0-9_.-]{1,39}(?![A-Za-z0-9_.-])")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

GREETING_RE = re.compile(r"^(?:hey|hi|hello|yo|good morning|good afternoon|welcome|congrats|thanks)\b", re.I)
ANAPHORA_START_RE = re.compile(r"^(?:he|she|they|his|her|their|it|its|this|that|these|those)\b", re.I)
FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|my|me|myself)\b", re.I)
FIRST_PERSON_PLURAL_RE = re.compile(r"\b(?:we|we're|we've|we'd|we'll|our|ours|ourselves)\b", re.I)
RFC_POLARITY_RE = re.compile(r"\b(?:MUST\s+NOT|SHALL\s+NOT|SHOULD\s+NOT|DO\s+NOT|NOT\s+be\s+co-administered|MUST|SHALL|SHOULD)\b")
REPLY_LEAK_START_RE = re.compile(r"^\s*(?:no,|yes,|so,\s+what\s+do|well,\s+no|actually,\s+no)\b", re.I)
LEGAL_COMMENTARY_RE = re.compile(
    r"\b(?:what follows is,?\s+in effect|expresses this cap|in more elaborate,?\s+conditional terms|"
    r"this clause (?:says|means|limits)|the author argues|in this contract clause)\b",
    re.I,
)
META_MEDIUM_RULES = (
    ("post", re.compile(r"\b(?:in\s+this|this|the|my|a|that|our|previous|last|next|earlier|blog|above|following)\s+posts?\b", re.I)),
    ("blog", re.compile(r"\b(?:blogs?|blogging|bloggers?)\b", re.I)),
    ("podcast", re.compile(r"\bpodcasts?\b", re.I)),
    ("newsletter", re.compile(r"\bnewsletters?\b", re.I)),
    ("subreddit", re.compile(r"\bsubreddits?\b|/r/[a-z0-9_]+", re.I)),
    ("comment", re.compile(r"\b(?:in\s+the\s+comments|commenters?|comment\s+section)\b", re.I)),
    ("tweet", re.compile(r"\b(?:your|my|this|that)\s+tweet\b", re.I)),
)


def has_meta_medium_leak(src: str, cand: str) -> bool:
    """True when cand hallucinates medium self-references ('in this post', 'my blog', 'podcast', 'your tweet')
    whose base medium word never appeared in src."""
    src_l = src.lower()
    for base_word, rx in META_MEDIUM_RULES:
        if re.search(rf"\b{base_word}s?\b", src_l):
            continue
        if rx.search(cand):
            return True
    # Block fake podcast/interview speaker-label leaks ("Speaker A: For example...", "Host: ...")
    # unless the source itself uses that exact speaker/header label.
    _ALLOWED_LABELS = {
        "subject", "from", "to", "cc", "bcc", "date", "re", "fw", "fwd", "note", "notes", "ps",
        "summary", "context", "update", "status", "result", "results", "action", "actions",
        "example", "warning", "caution", "important", "tip", "step", "next",
    }
    for m_lbl in re.finditer(r"(?:^|\n)\s*([A-Z][a-z]{2,15}):\s+", cand):
        lbl = m_lbl.group(1)
        if lbl.lower() in _ALLOWED_LABELS:
            continue
        if not re.search(rf"(?:^|\n)\s*{re.escape(lbl)}:\s+", src):
            return True
    return False
PROPER_PAIR_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+)\b")
COMMON_CAP_WORDS = {
    "the", "this", "that", "these", "those", "there", "here", "when", "where", "while", "which", "what", "who",
    "how", "why", "with", "from", "into", "over", "under", "after", "before", "during", "between", "through",
    "because", "although", "though", "since", "unless", "until", "however", "moreover", "furthermore", "therefore",
    "instead", "meanwhile", "finally", "first", "second", "third", "next", "then", "also", "still", "even", "just",
    "only", "most", "many", "some", "several", "both", "each", "every", "other", "another", "such", "much", "more",
    "very", "quite", "rather", "almost", "about", "around", "today", "tomorrow", "yesterday", "morning", "afternoon",
    "evening", "night", "week", "month", "year", "years", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "spring", "summer", "autumn", "fall", "winter", "english", "american",
    "internet", "web", "table", "figure", "section", "equation", "theorem", "lemma", "proof", "algorithm", "step",
    "chapter", "appendix", "note", "notes", "summary", "abstract", "introduction", "conclusion", "method", "methods",
    "results", "discussion", "project", "projects", "description", "subject", "dear", "hello", "hey", "hi", "thanks",
    "thank", "best", "regards", "cheers", "sincerely", "please", "sorry", "sure", "okay", "yes", "well", "good",
    "great", "nice", "new", "old", "big", "small", "high", "low", "open", "free", "public", "private", "local",
    "global", "custom", "simple", "modern", "basic", "core", "main", "full", "quick", "short", "long", "real",
    "true", "false", "none", "null", "true", "technical", "notable", "overview", "background", "details", "update",
}
SINGLE_PROPER_RE = re.compile(r"(?<![.!?\n]\s)(?<!^)(?<!\n)\b([A-Z][a-z]{2,}(?:-[A-Z0-9][a-zA-Z0-9]*)?)\b")
ALNUM_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z]*\d+[a-zA-Z0-9_-]*|[A-Z][a-z]+-[A-Za-z0-9]+|[A-Z]{3,}[0-9]*)\b")
SIGNOFF_RE = re.compile(
    r"(?:enjoy your|have a (?:great|good|nice)|let me know|shout if|ping me|feel free to|thanks!?$|cheers!?$)",
    re.I,
)

FAKE_OPENERS = (
    "previous post", "last post", "earlier post", "next post", "in this series",
    "last week", "last month", "click the image", "click to enlarge",
    "code is on github", "source code is on github", "welcome back", "stay tuned",
    "in collaboration with", "thanks also to", "thanks to all", "helpful feedback",
    "as i mentioned", "as mentioned before", "acknowledgments", "acknowledgements",
    "the next page", "the following page", "we'll discuss next time", "in the next post",
    "in a future post", "see this post", "see also this post", "in the next example",
    "consider this query", "i've written before", "i recommend reading", "title of this article",
    "see the main blog", "main blog post", "see the appendix", "see the original",
    "see the blog post", "back from vacation", "linked above", "in the next table",
    "in this post, we will", "in this post we will", "in this article, we will",
    "in this article we will", "we will explore", "we will look at the mathematics",
    "today we're excited to", "today we’re excited to", "today we are excited to",
    "today we are releasing", "today we're releasing", "today we’re releasing",
    "what i didn't mention", "in the talk", "the system you outlined",
    "answers here", "so far i'm pretty happy", "in the event you're still interested",
    "you folks", "you guys", ":)", ":-)", "iirc", "bothers to disagree",
    "this is exactly what i was hoping for", "offer for the business",
    "tables above", "section above", "figure above",
    "on this blog", "on the blog", "my blog", "this blog",
    "haven't mentioned this here yet", "haven’t mentioned this here yet",
)

ARTIFACT_RE = re.compile(r"</?(?:a|body|div|p|span|html|br|img|script|pre|code)\b|```|(?:;\s*->|\(;\)\s*$|;\s*$)", re.I)

VERIFY_SYS_PROMPT = """You are a strict technical fact-checker comparing a REWRITE against a SOURCE engineering article or workplace message.
Output ONLY a compact JSON object with keys in this exact order:
  "checks": <=12 words checking polarity/negation, numbers/IDs, invented claims.
  "hallucinations": list of <=8-word strings for invented facts/names/comparisons/links (empty if none).
  "contradictions": list of <=8-word strings for contradictions/flipped negations/wrong numbers (empty if none).
  "omissions": list of <=8-word strings ONLY for major missing facts/numbers (empty if none).
  "faithful": true or false

Set "faithful": true ONLY if hallucinations is empty, contradictions is empty, and omissions has <=1 item. Output valid minified JSON only."""

VERIFY_FAST_SYS_PROMPT = """Strict fact-checker comparing REWRITE vs SOURCE.
Output ONLY minified JSON: {"hallucinations":[],"contradictions":[],"omissions":[],"faithful":true}
Flag invented facts/names/links in hallucinations, wrong numbers/flipped negations in contradictions, major missing facts/numbers in omissions. Set faithful=true ONLY if hallucinations=[], contradictions=[], len(omissions)<=1."""

VERIFY_BALANCED_SYS_PROMPT = """Strict factual auditor comparing REWRITE vs SOURCE.
Natural rephrasing and style changes ARE ALLOWED, but meaning and numbers must stay 100% accurate.
Output ONLY minified JSON: {"hallucinations":[],"contradictions":[],"omissions":[],"faithful":true}
Flag in contradictions: ANY swapped metrics/numbers between entities (e.g. A=2.54 vs B=4.68 flipped to A=4.68 vs B=2.54), flipped polarity/negations (e.g. "hits a wall" turned into "works great"), dropped concrete numbers/metrics/benchmarks, or changed factual claims.
Flag in hallucinations: ANY invented numbers/specs/claims, gibberish phrases, or commenter/blog-reply bleed ("I like to see", "I generated this comment", "Your X number", addressing "you/your" as if replying to someone else when SOURCE is a standalone post, "in the previous article", "rest of the post").
Flag in omissions: major missing facts or numbers.
Set faithful=true ONLY if contradictions=[], hallucinations=[], and len(omissions)<=1."""

VERIFY_USR_TPL = "SOURCE:\n{source}\n\nREWRITE:\n{rewrite}\n\nReturn ONLY valid JSON:"


@dataclass
class Profile:
    name: str
    adapter_name: str  # LoRA module name: "universal" or "dense"
    k_rounds: tuple[int, ...]
    temp: float
    top_p: float
    rep_penalty: float
    dry_multiplier: float
    max_new: int
    max_lr: float
    deorder_plain: bool
    prefer_low_o4: bool
    verify_top_k: int
    early_rm: float = 0.88


def split_into_chunks(text: str, max_words: int = 450) -> list[str]:
    text = text.strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    total_nums = len(NUM_RE.findall(text))
    # For dense quantitative/benchmark prose (>=10 numbers across >=3 paragraphs),
    # split earlier so the 12B realizer keeps 100% of exact numbers without dropping/fabricating!
    dense_nums = total_nums >= 10 and len(paras) >= 3
    eff_max_w = min(max_words, 145) if dense_nums else max_words
    if len(text.split()) <= eff_max_w:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_w = 0
    cur_n = 0
    for p in paras:
        pw = len(p.split())
        pn = len(NUM_RE.findall(p))
        if cur and (cur_w + pw > eff_max_w or (dense_nums and cur_n >= 6 and cur_n + pn > 10 and cur_w >= 75)):
            chunks.append("\n\n".join(cur))
            cur = [p]
            cur_w = pw
            cur_n = pn
        else:
            cur.append(p)
            cur_w += pw
            cur_n += pn
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def choose_profile(chunk: str, mode: str = "auto", tier: str = "balanced") -> Profile:
    wc = len(chunk.split())
    num_density = len(NUM_RE.findall(chunk)) / max(1, wc)

    k_scale = max(1, int(os.getenv("HUMANIZER_GEN_K_SCALE", "1")))
    tier_cfg = {
        "fast":     {"k_rounds": (4 * k_scale, 4 * k_scale),                "vk": 2 * k_scale, "early_rm": 0.80},
        "balanced": {"k_rounds": (4 * k_scale, 4 * k_scale, 4 * k_scale) if k_scale >= 2 else (4, 4), "vk": 3 * k_scale, "early_rm": 0.88},
        "strict":   {"k_rounds": (4 * k_scale, 4 * k_scale, 4 * k_scale),   "vk": 5 * k_scale, "early_rm": 0.92},
    }.get(tier, {"k_rounds": (4 * k_scale, 4 * k_scale), "vk": 3 * k_scale, "early_rm": 0.88})

    is_casual_short = (wc <= 120) or (wc <= 165 and (GREETING_RE.search(chunk.strip()) or len(FIRST_PERSON_RE.findall(chunk)) >= 1))
    if mode == "short" or (mode == "auto" and is_casual_short):
        return Profile(
            name="short_universal",
            adapter_name="universal",
            k_rounds=tier_cfg["k_rounds"],
            temp=0.94,
            top_p=0.95,
            rep_penalty=1.0,
            dry_multiplier=1.35 if wc <= 115 else 1.20,
            max_new=min(360, max(120, int(wc * 2.6))),
            max_lr=1.65,
            deorder_plain=True,
            prefer_low_o4=True,
            verify_top_k=tier_cfg["vk"],
            early_rm=tier_cfg["early_rm"],
        )
    if mode == "dense" or (mode == "auto" and num_density >= 0.045):
        return Profile(
            name="dense_technical",
            adapter_name="dense",
            k_rounds=tier_cfg["k_rounds"],
            temp=0.88,
            top_p=0.95,
            rep_penalty=1.0,
            dry_multiplier=1.05,
            max_new=min(820, max(72, int(wc * 2.3))) if wc < 55 else min(820, max(160, int(wc * 2.8))),
            max_lr=1.50 if wc < 55 else 1.65,
            deorder_plain=False,
            prefer_low_o4=True,
            verify_top_k=tier_cfg["vk"],
            early_rm=tier_cfg["early_rm"],
        )
    return Profile(
        name="long_explainer",
        adapter_name="dense",
        k_rounds=tier_cfg["k_rounds"],
        temp=0.92,
        top_p=0.95,
        rep_penalty=1.0,
        dry_multiplier=1.15,
        max_new=min(680, max(120, int(wc * 2.6))),
        max_lr=1.65,
        deorder_plain=False,
        prefer_low_o4=True,
        verify_top_k=tier_cfg["vk"],
        early_rm=tier_cfg["early_rm"],
    )


def deorder_preserve_bookends(text: str, seed: int) -> str:
    """Shuffle body sentences while keeping natural greetings first and sign-offs last."""
    sents: list[str] = []
    for para in re.split(r"\n+", text.strip()):
        para = para.strip()
        if not para:
            continue
        for s in SENT_SPLIT_RE.split(para):
            s = s.strip()
            if s:
                sents.append(s)
    if len(sents) < 3:
        return text.strip()

    head: list[str] = []
    tail: list[str] = []
    body = list(sents)
    # Pin Sentence 1 if it's a greeting OR if later sentences rely on it via pronouns (He/She/They/It/This)
    has_anaphora = any(ANAPHORA_START_RE.search(s) for s in body[1:])
    if len(body) >= 3 and ((len(body[0].split()) <= 14 and GREETING_RE.search(body[0])) or has_anaphora):
        head.append(body.pop(0))
    if len(body) >= 3 and len(body[-1].split()) <= 16 and SIGNOFF_RE.search(body[-1]):
        tail.append(body.pop())

    if len(body) >= 2:
        rng = random.Random(seed)
        orig = list(body)
        rng.shuffle(body)
        if body == orig and len(body) >= 2:
            body = body[1:] + body[:1]
    return "\n\n".join(head + body + tail)


def _norm_nums(text: str) -> list[str]:
    # Normalize LaTeX numeric grouping ("567{,}008" -> "567,008", "24\,kHz" -> "24 kHz")
    text = re.sub(r"(?<=\d)\{,\}(?=\d)", ",", text)
    text = re.sub(r"(?<=\d)\\,(?=[A-Za-z0-9])", " ", text)
    out = []
    for rx in (NUM_RE, EMBEDDED_NUM_RE):
        for m in rx.findall(text):
            s = m.replace(",", "").rstrip("%")
            try:
                v = float(s)
                out.append(str(int(v)) if v.is_integer() else f"{v:g}")
            except ValueError:
                out.append(s)
    return out


def polarity_role_ok(src: str, cand: str) -> bool:
    """Catch critical polarity flips (RFC-2119 MUST NOT / contraindications) and reads<->writes swaps."""
    # 1. Exact RFC-2119 & clinical negation preservation
    src_modals = set(RFC_POLARITY_RE.findall(src))
    for tok in src_modals:
        if "NOT" in tok:
            # Must preserve negation polarity (exact token or explicit not/never/prohibit/must not/shall not)
            if tok not in cand and not re.search(r"\b(?:must not|shall not|should not|do not|cannot|never|contraindicated|not be co-administered)\b", cand, re.I):
                return False
        elif tok in {"MUST", "SHALL"}:
            # Never invert MUST -> MUST NOT
            if re.search(rf"\b{tok}\s+NOT\b", cand) and not re.search(rf"\b{tok}\s+NOT\b", src):
                return False
    # 2. Numeric reads <-> writes swap guard (rt11: "10,000 concurrent reads/sec" -> "10,000 writes/sec")
    s_l, c_l = src.lower(), cand.lower()
    if re.search(r"\d[\d,.]*\s+(?:[a-z-]+\s+){0,2}reads?\b", s_l) and not re.search(r"\d[\d,.]*\s+(?:[a-z-]+\s+){0,2}writes?\b", s_l):
        if re.search(r"\d[\d,.]*\s+(?:[a-z-]+\s+){0,2}writes?\b", c_l):
            return False
    if re.search(r"\d[\d,.]*\s+(?:[a-z-]+\s+){0,2}writes?\b", s_l) and not re.search(r"\d[\d,.]*\s+(?:[a-z-]+\s+){0,2}reads?\b", s_l):
        if re.search(r"\d[\d,.]*\s+(?:[a-z-]+\s+){0,2}reads?\b", c_l):
            return False
    return True



PROPER_NOUN_STOP_CAPS = {
    "I","We","You","They","He","She","It","The","A","An","In","On","At","To","For","Of","And","Or","But",
    "If","When","While","As","So","This","That","These","Those","There","Here","Most","Many","Some","All",
    "One","Two","Three","Four","Five","First","Second","Third","However","Ultimately","Notably","Finally",
    "Actually","Really","Just","Even","Still","Also","Once","Every","Never","Always","What","Why","How",
    "Where","Who","My","Our","Your","Their","His","Her","Its","Not","No","Yes","Because","Since","After",
    "Before","During","Without","With","From","By","Into","Over","Under","About","Between","Through",
    "Across","Each","Other","Another","Both","Such","More","Less","Much","Few","New","Old","Good","Bad",
    "Best","Worst","Big","Small","Long","Short","High","Low","True","False","Now","Then","Today","Last",
    "Next","Maybe","Perhaps","Instead","Rather","Unlike","Despite","Although","Though","Yet","Only",
    "Honest","Real","Quantization","Moving","Switching","Replacing","Cutting","Utility","Instant","Companies",
    "Everyone","Anyone","Someone","People","Teams","Founders","Engineers","Customers","Users","Monday",
    "Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday","January","February","March","April",
    "May","June","July","August","September","October","November","December","US","UK","EU","AI","ML",
}


def extract_proper_nouns(text: str) -> set[str]:
    acros = set(re.findall(r"\b[A-Z][A-Z0-9_-]{1,}\b|\b[A-Z]+[a-z]+[A-Z][A-Za-z0-9_-]*\b", text))
    mids = set(re.findall(r"(?<=[a-z0-9,;)\x22\x27\-]\s)[A-Z][a-zA-Z0-9_-]{2,}\b", text))
    raw = {w.rstrip("'s") for w in (acros | mids) if w not in PROPER_NOUN_STOP_CAPS and not w.isdigit()}
    return {w.lower() for w in raw if len(w) >= 2}


def extra_proper_nouns(src: str, cand: str) -> list[str]:
    src_low = src.lower()
    sp = extract_proper_nouns(src)
    cp = extract_proper_nouns(cand)
    out: list[str] = []
    for tok in sorted(cp - sp):
        if re.search(rf"\b{re.escape(tok)}\b", src_low):
            continue
        if "-" in tok and all((p in src_low or p in {"to","by","of","in","on","for","and","or","non","pre","post","sub","re","co"}) for p in tok.split("-") if p):
            continue
        if tok in {"kb","mb","gb","tb","ms","sec","min","hr","hrs","mo","bps","mrr","sla","api","cpu","gpu","ram"} and tok in src_low:
            continue
        out.append(tok)
    return out


def number_stats(src: str, cand: str) -> dict[str, Any]:
    s_set = set(_norm_nums(src))
    c_set = set(_norm_nums(cand))
    if not s_set:
        return {"num_recall": 1.0, "extra_nums": len(c_set)}
    recall = len(s_set & c_set) / len(s_set)
    return {"num_recall": round(recall, 3), "extra_nums": len(c_set - s_set)}


def identifier_recall(src: str, cand: str) -> float:
    s_ids = set(IDENT_RE.findall(src))
    if not s_ids:
        return 1.0
    c_low = cand.lower()
    hit = sum(1 for tok in s_ids if tok.lower() in c_low)
    return round(hit / len(s_ids), 3)


def extract_subject_entities(text: str) -> set[str]:
    """Extract subject entities (proper nouns, project/model IDs, acronyms) for bidirectional fidelity checks."""
    ents: set[str] = set()
    # 1. Alphanumeric/CamelCase/hyphenated identifiers & 3+ letter acronyms (At0mXploit, At0m-8, GitGudFolio, CTF, MCP, IKEA)
    for tok in IDENT_RE.findall(text):
        tl = tok.lower()
        if len(tl) >= 2 and tl not in COMMON_CAP_WORDS:
            ents.add(tl)
    for tok in ALNUM_ENTITY_RE.findall(text):
        tl = tok.lower()
        if len(tl) >= 2 and tl not in COMMON_CAP_WORDS:
            ents.add(tl)
    # 2. Multi-word proper name pairs (Jane Doe, Stanford University)
    for pair in PROPER_PAIR_RE.findall(text):
        for w in pair.split():
            wl = w.lower()
            if len(wl) >= 3 and wl not in COMMON_CAP_WORDS:
                ents.add(wl)
    # 3. Mid-sentence single capitalized proper nouns (Boston, Stripe, Acme, Trackor, Catalyst)
    for w in SINGLE_PROPER_RE.findall(text):
        wl = w.lower()
        if len(wl) >= 3 and wl not in COMMON_CAP_WORDS:
            ents.add(wl)
    return ents


def subject_entity_stats(src: str, cand: str) -> tuple[float, int]:
    """Return (entity_recall, extra_entities) to stop dropped subjects and invented entities."""
    src_ents = extract_subject_entities(src)
    cand_ents = extract_subject_entities(cand)
    src_low = src.lower()
    cand_low = cand.lower()
    if not src_ents:
        recall = 1.0
    else:
        hit = sum(1 for e in src_ents if e in cand_low)
        recall = round(hit / len(src_ents), 3)
    # Count entities introduced in cand that never appeared anywhere in src (case-insensitive substring)
    extra = sum(1 for e in cand_ents if e not in src_low)
    return recall, extra


def proper_name_stats(src: str, cand: str) -> tuple[float, bool]:
    """Check recall of multi-word proper nouns (e.g. 'Jane Doe', 'Stanford University')
    and whether the opening subject name (if any) is preserved."""
    pairs = PROPER_PAIR_RE.findall(src)
    # Deduplicate while preserving order, ignoring pure sentence-initial common phrases
    uniq_words: list[str] = []
    seen: set[str] = set()
    for p in pairs:
        for w in p.split():
            wl = w.lower()
            if wl not in seen and wl not in {"the", "in", "on", "at", "for", "and", "of", "his", "her", "this", "that"}:
                seen.add(wl)
                uniq_words.append(wl)
    if not uniq_words:
        return 1.0, True
    c_low = cand.lower()
    hit = sum(1 for w in uniq_words if w in c_low)
    recall = round(hit / len(uniq_words), 3)
    # If Sentence 1 starts with a proper name pair (e.g. "Jane Doe is..."), require its words!
    first_sent = src.strip().split(".", 1)[0]
    m_lead = re.match(r"^\s*([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b", first_sent)
    lead_ok = True
    if m_lead:
        lead_ok = (m_lead.group(1).lower() in c_low) and (m_lead.group(2).lower() in c_low)
    return recall, lead_ok


def pov_consistent(src: str, cand: str) -> bool:
    """Reject flipping a third-person or 'we'-voice source (0 first-person singular pronouns) into 'I/my/me'.
    Note: Editorial 'we/our' is allowed in general essays/comments, while strictly 3rd-person person-bios
    (e.g., 'Jane Doe is a...') still forbid introducing 'I/my/me'."""
    src_fp = len(FIRST_PERSON_RE.findall(src))
    cand_fp = len(FIRST_PERSON_RE.findall(cand))
    if src_fp == 0 and cand_fp >= 1:
        return False
    return True


def overlap_ng(src: str, cand: str, n: int = 4) -> float:
    sw = WORD_RE.findall(src.lower())
    cw = WORD_RE.findall(cand.lower())
    if len(cw) < n or len(sw) < n:
        return 0.0
    s_ng = set(tuple(sw[i : i + n]) for i in range(len(sw) - n + 1))
    c_ng = [tuple(cw[i : i + n]) for i in range(len(cw) - n + 1)]
    return round(sum(1 for g in c_ng if g in s_ng) / max(1, len(c_ng)), 3)


def repeat_3gram_rate(text: str) -> float:
    w = WORD_RE.findall(text.lower())
    if len(w) < 6:
        return 0.0
    ng = [tuple(w[i : i + 3]) for i in range(len(w) - 2)]
    return round(1.0 - len(set(ng)) / len(ng), 4)


def clean_generated_text(raw: str) -> tuple[str, bool]:
    closed = "</article>" in raw
    txt = raw.split("</article>", 1)[0].strip()
    txt = re.sub(r"</?article\b.*", "", txt, flags=re.S).strip()
    txt = re.sub(r"</?source>.*", "", txt, flags=re.S).strip()
    txt = re.sub(r"[ \t]{2,}", " ", txt)
    txt = re.sub(r"[ \t]+([.,;:!?])", r"\1", txt)
    return txt, closed


AI_OPENER_RE = re.compile(
    r"(?:^|\n\s*\n)\s*(?:more importantly|furthermore|moreover|additionally|in conclusion|in summary|"
    r"overall,|ultimately,|it is worth noting|notably,|crucially,|significantly,|importantly,|"
    r"this paper describes|they also experiment|another key|a key takeaway|taken together)\b",
    re.I,
)


def burstiness_cv(text: str) -> float:
    """Coefficient of variation (std/mean) of sentence word lengths; humans typically score >=0.35."""
    sents = [s.strip() for s in SENT_SPLIT_RE.split(re.sub(r"\s+", " ", text.strip())) if len(s.split()) >= 3]
    if len(sents) < 3:
        return 0.40
    lens = [len(s.split()) for s in sents]
    mean = sum(lens) / len(lens)
    if mean <= 0:
        return 0.0
    var = sum((x - mean) ** 2 for x in lens) / len(lens)
    return round((var ** 0.5) / mean, 3)


def score_candidate_det(orig_source: str, raw: str, max_lr: float = 1.65, max_chars: int | None = None) -> dict[str, Any]:
    txt, closed = clean_generated_text(raw)
    ns = number_stats(orig_source, txt)
    idr = identifier_recall(orig_source, txt)
    name_rec, lead_ok = proper_name_stats(orig_source, txt)
    ent_rec, extra_ents = subject_entity_stats(orig_source, txt)
    extra_pn_list = extra_proper_nouns(orig_source, txt)
    extra_pns = len(extra_pn_list)
    latex_rec, latex_ok = latex_code_recall(orig_source, txt)
    pov_ok = pov_consistent(orig_source, txt)
    o4 = overlap_ng(orig_source, txt, 4)
    rep3 = repeat_3gram_rate(txt)
    words = len(txt.split())
    lr = round(words / max(1, len(orig_source.split())), 2)
    bl = sum(1 for ln in txt.splitlines() if ln.strip().startswith(("-", "*", "•")))
    src_bl = sum(1 for ln in orig_source.splitlines() if ln.strip().startswith(("-", "*", "•")))
    src_paras = len([p for p in re.split(r"\n\s*\n", orig_source.strip()) if p.strip()])
    cand_paras = len([p for p in re.split(r"\n\s*\n", txt.strip()) if p.strip()])
    para_ok = cand_paras <= max(3, src_paras + 2)
    src_non_ascii = set(NON_ASCII_WORD_RE.findall(orig_source))
    non_ascii_ok = all(tok in txt for tok in src_non_ascii) if src_non_ascii else True
    src_urls = set(URL_RE.findall(orig_source))
    extra_url = bool(set(URL_RE.findall(txt)) - src_urls)
    src_tags = {t.lower() for t in SOCIAL_TAG_RE.findall(orig_source)}
    cand_tags = {t.lower() for t in SOCIAL_TAG_RE.findall(txt)}
    social_tags_ok = src_tags.issubset(cand_tags) and not bool(cand_tags - src_tags)
    chars_ok = (len(txt) <= max_chars) if max_chars is not None else True
    src_cites = set(INLINE_LATEX_REF_RE.findall(orig_source))
    text_cite_re = re.compile(r"\b([A-Z][A-Za-z'-]{2,})\s+et\s+al\.?(?:\s*\(?\d{4}\)?)?")
    src_text_cites = {m.group(1).lower() for m in text_cite_re.finditer(orig_source)}
    cand_text_cites = {m.group(1).lower() for m in text_cite_re.finditer(txt)}
    # Block fabricated textbook equation/section references like "(2.3)", "(4.10)", "section 23.3", "figure 1"
    fake_eq_re = re.compile(
        r"\(\d+\.\d+\)|\b(?:section|chapter|theorem|lemma|corollary|proposition|equation|eq\.|formula|figure|fig\.|table)\s+\(?\d+(?:\.\d+)*\)?",
        re.I,
    )
    src_eq_refs = {m.group(0).lower() for m in fake_eq_re.finditer(orig_source)}
    cand_eq_refs = {m.group(0).lower() for m in fake_eq_re.finditer(txt)}
    extra_cite = (
        bool(set(INLINE_LATEX_REF_RE.findall(txt)) - src_cites)
        or bool(cand_text_cites - src_text_cites)
        or bool(cand_eq_refs - src_eq_refs)
    )
    # Enforce 100% preservation of reversible inline math placeholders (MATH1, MATH2, ...)
    math_ph_re = re.compile(r"\bMATH\d+\b")
    src_math_phs = set(math_ph_re.findall(orig_source))
    cand_math_phs = set(math_ph_re.findall(txt))
    if src_math_phs:
        latex_ok = latex_ok and src_math_phs.issubset(cand_math_phs) and not bool(cand_math_phs - src_math_phs)
    src_l = orig_source.lower()
    txt_l = txt.lower()
    fake_opener = any((p in txt_l and p not in src_l) for p in FAKE_OPENERS)
    reply_leak = bool(REPLY_LEAK_START_RE.search(txt)) and not bool(REPLY_LEAK_START_RE.search(orig_source))
    legal_comm_leak = bool(LEGAL_COMMENTARY_RE.search(txt)) and not bool(LEGAL_COMMENTARY_RE.search(orig_source))
    meta_medium_leak = has_meta_medium_leak(orig_source, txt)
    polarity_ok = polarity_role_ok(orig_source, txt)
    ai_opener = bool(AI_OPENER_RE.search(txt)) and not bool(AI_OPENER_RE.search(orig_source))
    leaked_sig_re = re.compile(
        r"\b(?:cheers|best|regards|sincerely|thanks),?\s+[A-Z][a-z]{2,15}\b|"
        r"\bp\.?s\.?\s*:",
        re.I,
    )
    leaked_sig = bool(leaked_sig_re.search(txt)) and not bool(leaked_sig_re.search(orig_source))
    burst_cv = burstiness_cv(txt)
    stray_artifact = bool(ARTIFACT_RE.search(txt)) and not bool(ARTIFACT_RE.search(orig_source))
    persona_ok = (not fake_opener) and (not reply_leak) and (not legal_comm_leak) and (not meta_medium_leak) and (not leaked_sig)
    src_wc = len(orig_source.split())
    eff_max_lr = min(max_lr, 1.35) if src_wc <= 32 else max_lr
    max_extra_ents = 0 if src_wc <= 35 else 1
    det_ok = (
        closed
        and pov_ok
        and lead_ok
        and latex_ok
        and para_ok
        and non_ascii_ok
        and social_tags_ok
        and chars_ok
        and polarity_ok
        and persona_ok
        and (not extra_url)
        and (not extra_cite)
        and (not stray_artifact)
        and bl <= max(2, src_bl + 1)
        and ns["num_recall"] >= 0.95
        and ns["extra_nums"] == 0
        and idr >= 0.80
        and name_rec >= 0.70
        and ent_rec >= 0.80
        and extra_ents <= max_extra_ents
        and extra_pns == 0
        and o4 <= 0.30
        and rep3 <= 0.08
        and 0.75 <= lr <= eff_max_lr
    )
    return {
        "text": txt,
        "closed": closed,
        "words": words,
        "len_ratio": lr,
        "num_recall": ns["num_recall"],
        "extra_nums": ns["extra_nums"],
        "id_recall": idr,
        "name_recall": name_rec,
        "entity_recall": ent_rec,
        "extra_entities": extra_ents,
        "extra_proper_nouns": extra_pns,
        "extra_proper_noun_list": extra_pn_list,
        "latex_recall": latex_rec,
        "latex_ok": latex_ok,
        "lead_ok": lead_ok,
        "pov_ok": pov_ok,
        "polarity_ok": polarity_ok,
        "persona_ok": persona_ok,
        "extra_url": extra_url,
        "extra_cite": extra_cite,
        "leaked_sig": leaked_sig,
        "social_tags_ok": social_tags_ok,
        "chars_ok": chars_ok,
        "chars": len(txt),
        "o4": o4,
        "rep3": rep3,
        "burst_cv": burst_cv,
        "ai_opener": ai_opener,
        "bullet_lines": bl,
        "det_ok": det_ok,
        "rm_prob": 0.5,
    }


def select_round_seeds(cands: list[dict[str, Any]], orig_source: str, n_seeds: int = 4, strict_nums: bool = True) -> list[str]:
    """Diverse multi-seed selection preventing single-seed hallucination or POV poisoning."""
    det = [c for c in cands if c.get("det_ok")]
    pov_lead = [
        c for c in cands
        if c.get("closed", True)
        and c.get("pov_ok", True)
        and c.get("lead_ok", True)
        and c.get("o4", 1.0) < 0.70
        and (not strict_nums or (c.get("num_recall", 1.0) >= 0.80 and c.get("extra_nums", 0) <= 1))
    ]
    pool = det if det else pov_lead
    if not pool:
        return [orig_source]
    bounded = [c for c in pool if 0.025 <= c.get("o4", 1.0) <= 0.16]
    ranked = sorted(bounded if bounded else pool, key=lambda c: (-c.get("rm_prob", 0.0), c.get("o4", 1.0)))
    seeds: list[str] = []
    seen: set[str] = set()
    for c in ranked:
        t = c["text"]
        if t and t not in seen:
            seen.add(t)
            seeds.append(t)
        if len(seeds) >= n_seeds:
            break
    return seeds or [orig_source]


def parse_verify_json(raw: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return {"faithful": False, "hallucinations": ["parse_error"], "contradictions": [], "omissions": []}
    try:
        obj = json.loads(m.group(0))
        h = obj.get("hallucinations") or []
        c = obj.get("contradictions") or []
        o = obj.get("omissions") or []
        faithful = bool(obj.get("faithful")) and (len(h) == 0) and (len(c) == 0) and (len(o) <= 1)
        return {"faithful": faithful, "hallucinations": h[:4], "contradictions": c[:4], "omissions": o[:4]}
    except Exception:
        return {"faithful": False, "hallucinations": ["parse_error"], "contradictions": [], "omissions": []}


_TYPOGRAPHY_PROTECT_RE = re.compile(
    r"("
    r"```[\s\S]*?```"
    r"|`[^`\n]+`"
    r"|\$\$[\s\S]*?\$\$"
    r"|\\\[[\s\S]*?\\\]"
    r"|(?<!\$)\$(?!\$|\s)[^$\n]+?(?<!\s|\$)\$(?!\$)"
    r"|\\\((?:.|\n){1,260}?\\\)"
    r"|https?://\S+"
    r"|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b"
    r"|\]\([^)\n]+\)"
    r"|\\[A-Za-z]+\*?(?:\[[^\]]*\])?(?:\{[^}\n]*\})*"
    r")"
)


def apply_typography(text: str, mode: str = "ascii") -> str:
    """100% deterministic, zero-GPU post-processor for punctuation typography.

    Preserves fenced/inline code, Markdown link destinations, URLs, emails, and LaTeX commands/math.
    Modes:
      - 'ascii': no-op (default, LaTeX- & API-safe)
      - 'smart_typography': curly quotes, apostrophes, ellipsis (no em-dash insertion)
      - 'unicode_punct': opt-in Unicode punctuation on prose (protects decimals 3.14 & numeric commas 1,000)
      - 'unicode_punct_all': opt-in Verva-style full Unicode punctuation (ALL '.'->U+2024, ALL ','->U+201A,
        hyphens->U+2010, curly quotes/apostrophes; still protects URLs, emails, code, and LaTeX)
    """
    if not text or mode == "ascii":
        return text

    def _transform_plain(seg: str) -> str:
        if mode == "smart_typography":
            seg = seg.replace("...", "\u2026")
            seg = re.sub(r'(^|[\s(\[{])"', "\\1\u201c", seg)
            seg = seg.replace('"', "\u201d")
            seg = re.sub(r"(^|[\s(\[{])'", "\\1\u2018", seg)
            seg = seg.replace("'", "\u2019")
            return seg
        if mode == "unicode_punct":
            seg = seg.replace("...", "\u2026")
            seg = re.sub(r'(^|[\s(\[{])"', "\\1\u201c", seg)
            seg = seg.replace('"', "\u201d")
            seg = seg.replace("'", "\u2019")
            # Prose commas (not between digits like 1,000) -> single low-9 quote U+201A
            seg = re.sub(r"(?<!\d),|,(?!\d)", "\u201a", seg)
            # Sentence-ending periods (protecting decimals 3.14 and domains/filenames foo.py) -> one-dot leader U+2024
            seg = re.sub(r"\.(?!\d)(?=\s|$|[)\"'\u201d\u2019])", "\u2024", seg)
            # Word-internal hyphens -> Unicode hyphen U+2010
            seg = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", "\u2010", seg)
            return seg
        if mode == "unicode_punct_all":
            seg = seg.replace("...", "\u2026")
            seg = re.sub(r'(^|[\s(\[{])"', "\\1\u201c", seg)
            seg = seg.replace('"', "\u201d")
            seg = re.sub(r"(^|[\s(\[{])'", "\\1\u2018", seg)
            seg = seg.replace("'", "\u2019")
            # Verva-style full substitution: ALL commas -> U+201A, ALL periods (incl. decimals) -> U+2024,
            # word/model hyphens -> U+2010 (URLs/emails/code/LaTeX already protected by _TYPOGRAPHY_PROTECT_RE)
            seg = seg.replace(",", "\u201a")
            seg = seg.replace(".", "\u2024")
            seg = re.sub(r"(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])", "\u2010", seg)
            return seg
        return seg

    parts = _TYPOGRAPHY_PROTECT_RE.split(text)
    out = [part if (i % 2 == 1) else _transform_plain(part) for i, part in enumerate(parts)]
    return "".join(out)

