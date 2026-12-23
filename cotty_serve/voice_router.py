#!/usr/bin/env python3
"""Document-level Single-Voice Adapter + Target-Mode Router for Cotty.

Runs ONCE per full document (never per chunk) so the entire document is locked to ONE
dedicated single-voice LoRA adapter AND the right execution mode:
  - doc_type:       essay | paper | systems | legal | business | news | email | social | review
  - author:         best loaded single-voice LoRA adapter for that doc_type
  - fidelity:       'strict' (papers/benchmarks/legal/finance) | 'balanced' (blogs/news/emails/social/reviews/essays) | 'creative'
  - preserve_order: True for papers, abstracts, tutorials, LaTeX, or structured docs

Routing priority (when user leaves Auto-Route enabled):
  1. Verifier chat model (`ver_url`, if enabled)
  2. Already-loaded base generator (`gen_url`, Mistral-Nemo-Base-2407 with LoRAs temporarily at 0.0, ~200ms, zero extra RAM)
  3. Zero-latency deterministic heuristic fallback
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

AUTHOR_PROFILES: dict[str, str] = {
    "cotty": (
        "Polymath essays, philosophy, AI/ethics, clinical/medical trials, science explainers, "
        "history, psychology, opinion pieces, bios, and general nonfiction."
    ),
    "academic": (
        "Formal ML, information theory, Bayesian inference, signal processing, CS/speech academic papers, "
        "controlled capacity studies, LaTeX manuscripts, and empirical evaluations ."
    ),
    "academic_stats": (
        "Academic research papers, arXiv/IEEE abstracts, ML/speech/statistics methodology, "
        "controlled capacity studies, LaTeX equations, ablations, and empirical evaluations."
    ),
    "technical": (
        "Systems engineering, compilers, WebAssembly, algorithms, ML engineering, code-heavy "
        "technical tutorials, latency/memory benchmarks, and deep technical blog posts."
    ),
    "systems": (
        "Hyper-dense hardware/CPU/DMA debugging, telemetry postmortems, distributed systems "
        "measurements, and latency-heavy engineering blogs."
    ),
    "legal": (
        "Legal memos, contract/MSA redlines, vendor agreements, compliance/privacy reviews, "
        "and plain-English commercial law."
    ),
    "judicial": (
        "Federal appellate judicial opinions, legal reasoning, statutory interpretation, "
        "liability analysis, and formal legal briefs."
    ),
    "business": (
        "Fintech, SaaS/business operations, finance/earnings memos, pricing/B2B strategy, "
        "and practical operational business writeups."
    ),
    "news": (
        "Hard news reporting, straight journalism, civic/political/transit news articles, "
        "and press reports with attributed quotes."
    ),
    "email": (
        "Crisp, modern, direct workplace emails, polite pushback, status updates, HR/manager "
        "communication, and short professional correspondence (45-145w specialist)."
    ),
    "email_b2b": (
        "B2B outreach, founder/client emails, SaaS sales follow-ups, and operational business "
        "emails (45-145w specialist)."
    ),
    "social": (
        "Punchy standalone social posts, X/Twitter threads, LinkedIn takes, and micro-essays."
    ),
    "slack": (
        "Crisp engineering team Slack updates, software project coordination, and short tech notes."
    ),
    "forum_tech": (
        "Technical developer forum comments, Reddit/r/programming explanations, and crisp engineering replies."
    ),
    "forum_debate": (
        "Thoughtful persuasive arguments, Reddit r/changemyview essays, and nuanced counter-arguments."
    ),
    "econ": (
        "Formal academic economics, econometrics, causal inference, macro/finance papers, and policy essays."
    ),
    "history": (
        "Formal academic history, archival scholarship, humanities essays, and nuanced historical analysis."
    ),
    "fiction": (
        "Modern short fiction, creative storytelling, narrative scenes, and literary prose."
    ),
    "engineering_mail": (
        "Modern workplace emails, engineering updates, release coordination, bug follow-ups, "
        "RFC/mailing-list discussions, and clean standalone professional correspondence."
    ),
    "engineering_mail_ep2": (
        "Modern workplace emails (Stage 1 SFT ep2 — extra-faithful technical correspondence)."
    ),
    "enron_tana_jones_v2": (
        "Workplace emails, internal Slack updates, team coordination notes, status reports, "
        "meeting follow-ups, and clean standalone professional correspondence."
    ),
    "enron_jeff_dasovich": (
        "Workplace emails, internal Slack updates, team coordination notes, status reports, "
        "meeting follow-ups, and short professional correspondence."
    ),
    "forum_social": (
        "Reddit comments, tweets/X posts, Hacker News replies, forum comments, and short "
        "punchy online discussions."
    ),
    "review": (
        "Hardware & consumer product reviews, hands-on gear evaluations, gadget/design "
        "commentary, and sharp editorial product prose."
    ),
}

# Canonical 9 document types -> (primary single-voice adapter, fallback chain, default fidelity, preserve_order)
GENRE_SPECS: dict[str, tuple[str, tuple[str, ...], str, bool]] = {
    "essay": ("cotty", ("social",), "balanced", False),
    "paper": ("academic", ("technical", "econ", "cotty"), "strict", True),
    "econ_paper": ("econ", ("academic", "business", "cotty"), "strict", True),
    "history": ("history", ("cotty",), "balanced", False),
    "fiction": ("fiction", ("cotty",), "balanced", False),
    "systems": ("technical", ("academic", "cotty"), "strict", True),
    "legal": ("legal", ("judicial", "business", "cotty"), "strict", True),
    "business": ("business", ("cotty",), "strict", True),
    "news": ("cotty", ("social",), "balanced", False),
    "email": ("email", ("email_b2b", "business", "cotty"), "balanced", False),
    "slack": ("slack", ("email", "email_b2b", "forum_social", "technical"), "balanced", False),
    "reddit": ("forum_social", ("social", "cotty"), "balanced", False),
    "social": ("social", ("forum_social", "cotty"), "balanced", False),
    "twitter": ("social", ("forum_social", "cotty"), "balanced", False),
    "linkedin": ("social", ("email", "email_b2b", "business", "cotty"), "balanced", True),
    "review": ("cotty", ("social", "forum_social"), "balanced", False),
}

GENRE_ALIASES: dict[str, str] = {
    "essay": "essay",
    "essays": "essay",
    "general": "essay",
    "opinion": "essay",
    "clinical": "essay",
    "science": "essay",
    "paper": "paper",
    "papers": "paper",
    "academic": "paper",
    "research": "paper",
    "latex": "paper",
    "abstract": "paper",
    "econ_paper": "econ_paper",
    "economics": "econ_paper",
    "history": "history",
    "humanities": "history",
    "fiction": "fiction",
    "creative": "fiction",
    "story": "fiction",
    "systems": "systems",
    "tech": "systems",
    "engineering": "systems",
    "code": "systems",
    "blog": "systems",
    "legal": "legal",
    "contract": "legal",
    "law": "legal",
    "business": "business",
    "finance": "business",
    "saas": "business",
    "corporate": "business",
    "news": "news",
    "journalism": "news",
    "article": "news",
    "email": "email",
    "emails": "email",
    "slack": "slack",
    "workplace": "email",
    "memo": "email",
    "social": "social",
    "reddit": "reddit",
    "tweet": "twitter",
    "tweets": "twitter",
    "twitter": "twitter",
    "x": "twitter",
    "thread": "twitter",
    "linkedin": "linkedin",
    "li": "linkedin",
    "forum": "social",
    "comment": "social",
    "review": "review",
    "reviews": "review",
    "hardware": "review",
    "product": "review",
}

AUTHOR_TO_GENRE: dict[str, str] = {
    "cotty": "essay",
    "cotty": "essay",
    "academic": "paper",
    "academic_stats": "paper",
    "technical": "systems",
    "systems": "systems",
    "legal": "legal",
    "business": "business",
    "news": "news",
    "email": "email",
    "email_b2b": "email",
    "social": "social",
    "slack": "slack",
    "forum_tech": "reddit",
    "forum_debate": "reddit",
    "judicial": "legal",
    "econ": "econ_paper",
    "history": "history",
    "fiction": "fiction",
    "engineering_mail": "email",
    "engineering_mail_ep2": "email",
    "enron_tana_jones_v2": "email",
    "enron_jeff_dasovich": "email",
    "forum_social": "social",
    "review": "review",
}

ROUTER_SYS_TPL = """You are a document-level editorial & execution-mode router.
Given a full document snippet, choose:
1. "author": the SINGLE best-fit dedicated human author adapter from this exact allowed list:
{allowed_lines}
2. "fidelity": the target fidelity mode for this document:
   - "strict": academic papers, abstracts, benchmarks/telemetry, legal contracts, finance/earnings, clinical dosing/trials (numbers/claims must stay exact).
   - "balanced": technical blogs, journalism, product reviews, emails, social posts, operational memos (keep core facts/numbers, allow natural human voice).
   - "creative": opinion essays, philosophy, personal bios, marketing/narrative prose (maximize natural human voice, mild rhetorical elaboration acceptable).
3. "preserve_order": true if macro/claim order matters (papers, abstracts, tutorials, stepwise guides, legal/structured docs), else false.
4. "reason": brief <=12-word rationale.

Return ONLY valid minified JSON:
{{"author":"<allowed>","fidelity":"strict|balanced|creative","preserve_order":true|false,"reason":"..."}}"""

# Compact 10-shot prompt for Mistral-Nemo-Base-2407 self-routing (1 output word, ~150ms, zero extra RAM)
SELF_ROUTER_PROMPT_TPL = """Classify each text into exactly ONE category from:
essay (long-form article/opinion/bio), paper (academic paper/abstract/LaTeX), systems (engineering/code/infra blog), legal (contract/MSA/law), business (finance/SaaS/revenue memo), news (journalism/reporting), email (workplace email/Slack update), social (tweet/X post/Reddit or HN comment/short opinion take), review (hardware/product review), fiction (short story/creative narrative scene)

Text: "Hi Sarah, quick update before tomorrow's standup — I pushed the billing fix to staging and left two comments on Mark's PR. Let me know if you want to sync at 2pm."
Category: email

Text: "Honestly people wildly overthink Kubernetes for a 3-person startup. Throw Postgres and a Go binary on a single Server box and spend six months talking to actual paying customers."
Category: social

Text: "In this paper, we propose a variational inference estimator for hierarchical Bayesian regression, prove finite-sample convergence bounds in Theorem 2, and report held-out log-likelihood ablations across four benchmarks."
Category: paper

Text: "Under Section 8.2 of the Master Services Agreement, Vendor's aggregate liability is capped at twelve months of fees paid, excluding gross negligence and IP indemnification."
Category: legal

Text: "Q3 consolidated revenue rose 14.2% YoY to $48.6M while gross margin compressed 110 bps due to enterprise onboarding investments; full-year ARR guidance remains $205M."
Category: business

Text: "City transit officials said Wednesday that the new light-rail extension will open three weeks behind schedule after signaling tests flagged intermittent sensor faults."
Category: news

Text: "## Debugging Shared Memory & Worker Stacks — Profiling p99 latency under load showed worker threads colliding on __stack_pointer in our C++/WASM build; reserving a 256 KB per-worker stack slice fixed the corruption without pthread overhead."
Category: systems

Text: "After six weeks with the 64mm flat-burr grinder on my kitchen counter, retention sits under 0.2 grams and the machined aluminum dial feels miles ahead of plastic rivals."
Category: review

Text: "For most of human history, people treated sleep as an unavoidable interruption rather than an active biological process. Modern neuroscience has gradually inverted that intuition."
Category: essay

Text: "Mara checked the brass latch twice before stepping into the fog-soaked alley, her lantern flickering against the wet cobblestones as distant footsteps slowed near the harbor gate."
Category: fiction

Text: {snippet_json}
Category:"""


@dataclass
class AuthorDecision:
    author: str
    reason: str
    method: str  # "override" | "llm_analyzer" | "model_router" | "heuristic"
    fidelity: str = "strict"
    preserve_order: bool = False
    doc_type: str = ""


def _resolve_genre_to_adapter(
    doc_type: str,
    pool: set[str],
    *,
    method: str,
    reason_prefix: str = "",
) -> AuthorDecision:
    g = GENRE_ALIASES.get(doc_type.strip().lower(), "essay")
    primary, fallbacks, fid, p_ord = GENRE_SPECS[g]
    for cand in (primary, *fallbacks, "cotty"):
        if cand in pool:
            if cand == primary:
                reason = f"{reason_prefix}{g} -> {cand}" if reason_prefix else f"detected {g}"
            else:
                reason = f"{reason_prefix}{g} (routed->{cand})" if reason_prefix else f"detected {g} (routed->{cand})"
            return AuthorDecision(
                author=cand,
                reason=reason,
                method=method,
                fidelity=fid,
                preserve_order=p_ord,
                doc_type=g,
            )
    first = sorted(pool)[0]
    return AuthorDecision(
        author=first,
        reason=f"{reason_prefix}{g} (routed->{first})" if reason_prefix else f"detected {g} (routed->{first})",
        method=method,
        fidelity=fid,
        preserve_order=p_ord,
        doc_type=g,
    )


def heuristic_pick_author(doc_text: str, allowed: set[str] | None = None) -> AuthorDecision:
    """Zero-latency deterministic router when LLM router is unavailable or disabled."""
    pool = allowed or set(AUTHOR_PROFILES.keys())
    text = doc_text.strip()
    low = text.lower()
    # Mask currency amounts ($50, $1.4M) before checking for inline LaTeX $...$
    low_no_usd = re.sub(r"\$\d[\d,.]*(?:[kKmMbB])?(?=[\s.,;:!?)}\]-]|$)", " usd ", low)
    wc = max(1, len(text.split()))
    nums = len(re.findall(r"\b\d+(?:[.,:/-]\d+)*%?\b", text))
    num_dens = nums / wc

    # 1. Academic / empirical research papers & LaTeX
    if re.search(
        r"\b(?:this paper|abstract|we derive|we propose|controlled capacity study|theorem|lemma|"
        r"conditional-vae|scoreq|utmos|pesq|unseen text|evaluation failures|ablation|pareto point)\b|"
        r"\\(?:begin|frac|mathcal|sum|section|cite|emph|textbf)\b|\$(?!\s)[^$\n]{1,60}(?<!\s)\$",
        low_no_usd,
    ):
        return _resolve_genre_to_adapter("paper", pool, method="heuristic", reason_prefix="academic/LaTeX ")

    # 2. Legal / contracts
    if re.search(
        r"\b(?:msa|master services agreement|indemnif|liability cap|redline|section \d+\.\d+|"
        r"governing law|contract|clause|warranty|counterparty|arbitration|nda)\b",
        low,
    ):
        return _resolve_genre_to_adapter("legal", pool, method="heuristic", reason_prefix="legal/contract ")

    # 3. Workplace emails / Slack / internal updates
    if re.search(
        r"(?:^|\n)\s*(?:subject:|hi\s+[a-z]+,|hey\s+[a-z]+,|hello\s+[a-z]+,|dear\s+[a-z]+,|team,|folks,|all,)|"
        r"\b(?:best regards|kind regards|thanks,|cheers,|fyi|follow[- ]?up|let me know if|circling back|"
        r"quick update|standup|blocker|eod|ooo|on the call|sync tomorrow|attached is|please find attached)\b",
        low,
    ):
        return _resolve_genre_to_adapter("email", pool, method="heuristic", reason_prefix="workplace/email ")

    # 4. Code-heavy systems / engineering / benchmarks
    if re.search(
        r"```|\b(?:webassembly|simd|emscripten|compiler|aliasing|b-tree|quantization|gguf|lora|vram|"
        r"stm32|esp32|dma|p99|latency|throughput|postmortem|incident|wer|cer|gflop|rtf|int8|microcontroller|"
        r"pgbouncer|postgres|kubernetes|docker|mutex|malloc|syscall)\b",
        low,
    ) or num_dens >= 0.12:
        return _resolve_genre_to_adapter("systems", pool, method="heuristic", reason_prefix=f"systems/eng (num_dens={num_dens:.2f}) ")

    # 5. Finance / economics / SaaS business
    if re.search(
        r"\b(?:consolidated revenue|gross margin|bps|guidance range|ebitda|shareholder|inflation|"
        r"gdp|fiscal|saas|arr|churn|pricing tier|unit economics|net retention|quarterly earnings)\b",
        low,
    ):
        return _resolve_genre_to_adapter("business", pool, method="heuristic", reason_prefix="finance/business ")

    # 6. Hard news / journalism
    if re.search(
        r"\b(?:officials said|spokesperson|according to officials|police said|prosecutors|lawmakers|"
        r"prime minister|parliament|governor|city council|announced wednesday|announced monday|"
        r"announced tuesday|announced thursday|announced friday|press conference|reuters|associated press)\b",
        low,
    ):
        return _resolve_genre_to_adapter("news", pool, method="heuristic", reason_prefix="journalism/news ")

    # 7. Hardware / product reviews
    if re.search(
        r"\b(?:burrs|grinder|espresso|chassis|unboxing|weeks of use|ergonomics|battery life|price tag|"
        r"build quality|headphones|laptop|trackpad|keyboard|camera sensor|display brightness)\b",
        low,
    ):
        return _resolve_genre_to_adapter("review", pool, method="heuristic", reason_prefix="product/hardware ")

    # 8. Reddit comments / tweets / short social forum takes
    if (
        wc <= 115
        and re.search(
            r"(?:^|\s)(?:r/\w+|u/\w+|@\w+|#\w+)|\b(?:tbh|imo|imho|lmao|lol|hot take|unpopular opinion|"
            r"honestly|people overthink|this is why|thread:|1/|op\b|upvote|subreddit|fwiw|idk|ngl)\b",
            low,
        )
    ):
        return _resolve_genre_to_adapter("social", pool, method="heuristic", reason_prefix="social/comment ")

    # 9. Clinical / medical trials -> essay adapter with strict fidelity
    if re.search(
        r"\b(?:systolic|diastolic|blood pressure|sodium|placebo|crossover|clinical|randomized|patients|p<0\.|confidence interval)\b",
        low,
    ):
        dec = _resolve_genre_to_adapter("essay", pool, method="heuristic", reason_prefix="clinical/medical ")
        dec.fidelity = "strict"
        dec.preserve_order = True
        return dec

    # 10. Default: essays, philosophy, bios, general nonfiction
    return _resolve_genre_to_adapter("essay", pool, method="heuristic", reason_prefix="general ")


async def _self_route_with_base(
    doc_text: str,
    *,
    http_client: Any,
    gen_url: str,
    pool: set[str],
    before_base_call: Callable[[], Awaitable[None]] | None = None,
) -> AuthorDecision | None:
    """Use the already-loaded base Mistral-Nemo-12B generator (~150ms, zero extra RAM) to classify genre."""
    # Strong structural LaTeX / X-thread / LinkedIn formats route deterministically (0ms, zero misclassification)
    low_no_usd = re.sub(r"\$\d[\d,.]*(?:[kKmMbB])?(?=[\s.,;:!?)}\]-]|$)", " usd ", doc_text.lower())
    if re.search(r"(?:\\\\\(|\\\(|\\(?:begin\{(?:abstract|equation|align|figure|table)\}|section\*?\{|frac\{|cite\{|operatorname\{|mathcal\{|mathbb\{|nabla\b|delta_|sum_|int_))", low_no_usd):
        if (
            re.search(r"\bDiD\b", doc_text)
            or re.search(
                r"\b(?:difference-in-differences|econometric|instrumental variable|fiscal policy|monetary policy|"
                r"central bank|macroeconomic|panel regression|wage gap|tariff)\b",
                low_no_usd,
            )
            or len(set(re.findall(r"\b(?:commuter|subsid\w*|inflation|gdp|municipality|elasticity|unemployment|interest rate)\b", low_no_usd))) >= 2
        ):
            dec = _resolve_genre_to_adapter("econ_paper", pool, method="model_router", reason_prefix="LaTeX econ/causal ")
        elif re.search(r"\b(?:nvme|raft|wal|p99|tail-latency|compaction|throughput|ops/s|kib|--direct-io|(?:linux|os)\s+kernel|kernel\s+(?:panic|module|space|driver|thread)|syscall|kubernetes)\b", low_no_usd):
            dec = _resolve_genre_to_adapter("systems", pool, method="model_router", reason_prefix="LaTeX systems ")
        elif re.search(r"\b(?:systolic|diastolic|placebo|randomized|patients|hazard ratio|double-blind|cyp3a4|clinical)\b", low_no_usd):
            dec = _resolve_genre_to_adapter("essay", pool, method="model_router", reason_prefix="LaTeX clinical ")
        elif re.search(r"\b(?:treaty|archival|historiograph|nineteenth-century|eighteenth-century|colonial|empire|dynasty|chronicle)\b", low_no_usd):
            dec = _resolve_genre_to_adapter("history", pool, method="model_router", reason_prefix="LaTeX history ")
        else:
            dec = _resolve_genre_to_adapter("paper", pool, method="model_router", reason_prefix="LaTeX ")
        dec.fidelity = "strict"
        dec.preserve_order = True
        return dec
    if len(re.findall(r"^(?:\d{1,2}/(?:\d{1,2})?|\(\d{1,2}/\d{1,2}\))\s+\S", doc_text, re.M)) >= 2:
        return _resolve_genre_to_adapter("twitter", pool, method="model_router", reason_prefix="X-thread ")
    if re.search(r"^#[A-Za-z0-9_]{2,}(?:\s+#[A-Za-z0-9_]{2,})+\s*$", doc_text, re.M) and len(doc_text.strip()) > 280:
        return _resolve_genre_to_adapter("linkedin", pool, method="model_router", reason_prefix="LinkedIn ")

    snippet = " ".join(doc_text.strip().split())[:1400]
    prompt = SELF_ROUTER_PROMPT_TPL.format(snippet_json=json.dumps(snippet, ensure_ascii=False))
    try:
        if before_base_call is not None:
            await before_base_call()
        payload = {
            "prompt": prompt,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 8,
            "stop": ["\n", ".", ","],
            "stream": False,
        }
        r = await http_client.post(f"{gen_url.rstrip('/')}/completions", json=payload, timeout=12.0)
        r.raise_for_status()
        data = r.json()
        raw = ""
        if isinstance(data.get("choices"), list) and data["choices"]:
            raw = str(data["choices"][0].get("text") or "").strip()
        elif "content" in data:
            raw = str(data.get("content") or "").strip()
        first_word = raw.split()[0] if raw.split() else ""
        token = re.sub(r"[^a-z]", "", first_word.lower())
        if token in GENRE_ALIASES:
            doc_type = GENRE_ALIASES[token]
            # Auto-detect X/Twitter threads (1/, 2/, <=280-char single tweet) and LinkedIn posts (#Tag #Tag footer)
            has_x_thread = len(re.findall(r"^(?:\d{1,2}/(?:\d{1,2})?|\(\d{1,2}/\d{1,2}\))\s+\S", doc_text, re.M)) >= 2
            has_hashtag_footer = bool(re.search(r"^#[A-Za-z0-9_]{2,}(?:\s+#[A-Za-z0-9_]{2,})+\s*$", doc_text, re.M))
            if has_x_thread or (doc_type == "social" and len(doc_text.strip()) <= 280):
                doc_type = "twitter"
            elif has_hashtag_footer and len(doc_text.strip()) > 280:
                doc_type = "linkedin"
            # Markdown technical blog posts (# / ## headings with NO LaTeX & NO academic Abstract/References)
            # belong to systems blog adapter (technical), never arXiv paper adapter (academic_stats)!
            if doc_type == "paper" and re.search(r"^#{1,3}\s+\S", doc_text, re.M):
                has_latex_or_paper_sec = bool(
                    re.search(r"\\(?:section|begin|cite|frac|mathcal|mathbb)\b", doc_text)
                    or re.search(r"^\s*(?:##?\s*)?(?:Abstract|References|Bibliography|Acknowledgments)\s*$", doc_text, re.M | re.I)
                )
                if not has_latex_or_paper_sec:
                    doc_type = "systems"
            dec = _resolve_genre_to_adapter(doc_type, pool, method="model_router", reason_prefix="type=")
            # Keep strict fidelity & preserved order on clinical/medical, operative legal contracts,
            # RFC-2119 specs, and code/backtick engineering updates (PR reviews, Slack incidents, changelogs)
            low_doc = doc_text.lower()
            if re.search(
                r"\b(?:systolic|diastolic|blood pressure|placebo|randomized|patients|p<0\.|confidence interval|"
                r"co-administered|contraindicat|mg\s+twice\s+daily|dosage|hazard ratio|double-blind|cyp3a4)\b",
                low_doc,
            ):
                # Clinical/biomedical trials route to cotty (DPO medical/science essayist), NOT statistical paper adapter!
                dec = _resolve_genre_to_adapter("essay", pool, method="model_router", reason_prefix="clinical/bio ")
                dec.fidelity = "strict"
                dec.preserve_order = True
            elif doc_type == "paper" and (
                re.search(r"\bDiD\b", doc_text)
                or re.search(
                    r"\b(?:difference-in-differences|econometric|instrumental variable|"
                    r"fiscal policy|monetary policy|central bank|macroeconomic|panel regression|wage gap|tariff)\b",
                    low_doc,
                )
                or len(set(re.findall(r"\b(?:commuter|subsid\w*|inflation|gdp|municipality|elasticity|unemployment|interest rate)\b", low_doc))) >= 2
            ):
                dec = _resolve_genre_to_adapter("econ_paper", pool, method="model_router", reason_prefix="econ/causal paper ")
                dec.fidelity = "strict"
                dec.preserve_order = True
            elif doc_type in {"paper", "essay"} and re.search(
                r"\b(?:treaty|archival|historiograph|nineteenth-century|eighteenth-century|colonial|empire|dynasty|chronicle)\b",
                low_doc,
            ):
                dec = _resolve_genre_to_adapter("history", pool, method="model_router", reason_prefix="history/humanities ")
                dec.fidelity = "strict"
                dec.preserve_order = True
            elif doc_type == "paper" and re.search(
                r"\b(?:nvme|raft|wal|p99|tail-latency|compaction|throughput|ops/s|kib|--direct-io|(?:linux|os)\s+kernel|kernel\s+(?:panic|module|space|driver|thread)|syscall|kubernetes)\b",
                low_doc,
            ):
                dec = _resolve_genre_to_adapter("systems", pool, method="model_router", reason_prefix="systems paper ")
                dec.fidelity = "strict"
                dec.preserve_order = True
            elif re.search(
                r"\b(?:aggregate\s+liability|shall\s+not\s+exceed|subject\s+to\s+section|master\s+services\s+agreement|"
                r"indemnif\w*|whereas|herein|thereof)\b",
                low_doc,
            ):
                dec.fidelity = "strict"
                dec.preserve_order = True
            elif not re.search(r"(?:^|\n)\s*subject:", low_doc) and (
                re.search(r"(?:#inc-\d+|@oncall[\w-]*|(?:^|\n)\s*hi\s+team,)", low_doc)
                or (
                    doc_type in {"email", "social", "systems"}
                    and len(doc_text.split()) <= 160
                    and re.search(r"(?:#[a-z0-9_-]{2,}|@[a-z0-9_.-]{2,})", low_doc)
                    and re.search(r"\b(?:standup|canary|rollback|oncall|deploy|pr\s*#?\d+|incident|post-?mortem|next steps)\b", low_doc)
                )
            ):
                dec = _resolve_genre_to_adapter("slack", pool, method="model_router", reason_prefix="slack/eng ")
                dec.fidelity = "strict"
            elif re.search(r"\b(?:MUST\s+NOT|SHALL\s+NOT|SHOULD\s+NOT)\b", doc_text) or len(re.findall(r"`[^`\n]+`", doc_text)) >= 2:
                if doc_type in {"essay", "social", "email", "paper"} and not re.search(r"\\(?:section|begin|cite)\b", doc_text):
                    dec = _resolve_genre_to_adapter("systems", pool, method="model_router", reason_prefix="code/rfc ")
                dec.fidelity = "strict"
                dec.preserve_order = True
            elif doc_type == "paper" and not re.search(r"\\(?:section|begin|cite|eqref|ref)\b", doc_text) and re.search(r"github\.com/|huggingface\.co/|\]\(https?://|^#\s+", doc_text, re.M | re.I):
                # Engineering / ML release blog posts with GitHub/Markdown links belong on technical (ultra-faithful),
                # NOT academic_stats (which is reserved for formal academic/LaTeX papers)!
                dec = _resolve_genre_to_adapter("systems", pool, method="model_router", reason_prefix="ml/release-blog ")
                dec.fidelity = "strict"
                dec.preserve_order = True
            elif doc_type == "email" and "email_b2b" in pool and re.search(
                r"\b(?:saas|pricing|enterprise|renewal|invoice|trial|onboarding|subscription|annual plan|"
                r"procurement|billing|quote|demo|customer|prospect|account|b2b|contract renewal)\b",
                low_doc,
            ):
                dec = AuthorDecision(
                    author="email_b2b",
                    reason="b2b/customer email -> email_b2b",
                    method="model_router",
                    fidelity="balanced",
                    preserve_order=False,
                    doc_type="email",
                )
            elif doc_type == "social" and re.search(r"\b(?:r/\w+|u/\w+|subreddit|upvote|op\b|cmv\b|tldr|tl;dr)\b", low_doc):
                dec = _resolve_genre_to_adapter("reddit", pool, method="model_router", reason_prefix="reddit ")
            return dec
    except Exception:
        return None
    return None


async def analyze_document_author(
    doc_text: str,
    *,
    http_client: Any = None,
    ver_url: str = "",
    ver_model: str = "",
    gen_url: str = "",
    before_base_call: Callable[[], Awaitable[None]] | None = None,
    allowed: set[str] | None = None,
    override: str | None = None,
) -> AuthorDecision:
    """Choose ONE dedicated single-voice adapter + recommended fidelity/order mode for the full document."""
    pool = allowed or set(AUTHOR_PROFILES.keys())
    heur = heuristic_pick_author(doc_text, allowed=pool)
    if override and override in pool:
        return AuthorDecision(
            author=override,
            reason="explicit request override",
            method="override",
            fidelity=heur.fidelity,
            preserve_order=heur.preserve_order,
            doc_type=AUTHOR_TO_GENRE.get(override, heur.doc_type),
        )

    # 1. Prefer verifier chat model when active
    if http_client is not None and ver_url and ver_model:
        allowed_lines = "\n".join(f"- {k}: {AUTHOR_PROFILES.get(k, k)}" for k in sorted(pool))
        sys_prompt = ROUTER_SYS_TPL.format(allowed_lines=allowed_lines)
        snippet = doc_text.strip()[:2600]
        payload = {
            "model": ver_model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"DOCUMENT:\n{snippet}"},
            ],
            "temperature": 0.0,
            "max_tokens": 110,
        }
        try:
            r = await http_client.post(f"{ver_url.rstrip('/')}/chat/completions", json=payload, timeout=20.0)
            r.raise_for_status()
            raw = r.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                d = json.loads(m.group(0))
                cand = str(d.get("author", "")).strip()
                fid = str(d.get("fidelity", heur.fidelity)).strip().lower()
                if fid not in {"strict", "balanced", "creative"}:
                    fid = heur.fidelity
                p_ord = bool(d.get("preserve_order", heur.preserve_order))
                if cand in pool:
                    return AuthorDecision(
                        author=cand,
                        reason=str(d.get("reason", "llm router match"))[:120],
                        method="llm_analyzer",
                        fidelity=fid,
                        preserve_order=p_ord,
                        doc_type=AUTHOR_TO_GENRE.get(cand, heur.doc_type),
                    )
        except Exception:
            pass

    # 2. Otherwise use the already-loaded base generator model (~150ms, zero extra RAM!)
    if http_client is not None and gen_url:
        base_dec = await _self_route_with_base(
            doc_text,
            http_client=http_client,
            gen_url=gen_url,
            pool=pool,
            before_base_call=before_base_call,
        )
        if base_dec is not None:
            return base_dec

    return heur
