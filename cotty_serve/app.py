"""Cotty High-Concurrency Async Serving Orchestrator (40-200+ simultaneous users).

Talks to:
  1. Generator vLLM server (Mistral-Nemo-Base-2407 with dynamic multi-LoRA: 'universal' & 'dense')
  2. In-process MicroBatchRM (ModernBERT-large, 15ms dynamic batching window)
  3. Verifier vLLM server (Qwen/Qwen2.5-14B-Instruct AWQ/FP8)

Endpoints:
  POST /v1/rewrite        - Rewrite a single text (auto-chunks >450w in parallel)
  POST /v1/rewrite/batch  - Rewrite a list of texts concurrently
  POST /v1/jobs           - Submit async background job (for very long docs)
  GET  /v1/jobs/{job_id}  - Poll async job status & result
  GET  /health            - Liveness & backend status
  GET  /metrics           - Active requests, queue depth, latency stats
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from cotty_serve.voice_router import analyze_document_author, heuristic_pick_author
from cotty_serve.core import (
    OPEN_TPL,
    VERIFY_BALANCED_SYS_PROMPT,
    VERIFY_FAST_SYS_PROMPT,
    VERIFY_SYS_PROMPT,
    VERIFY_USR_TPL,
    Profile,
    _norm_nums,
    apply_typography,
    choose_profile,
    deorder_preserve_bookends,
    format_rewrite_prompt,
    has_ordered_structure,
    parse_verify_json,
    score_candidate_det,
    select_round_seeds,
    split_into_chunks,
)
from cotty_serve.markdown_doc import (
    _restore_inline_backticks,
    _sanitize_latex_prose,
    align_rewrite_to_subblocks,
    assemble_markdown,
    build_section_units,
    format_subblock,
    is_latex_document,
    is_poetry_text,
    is_structured_markdown,
    mask_inline_math,
    parse_md_blocks,
    restore_inline_math,
)
from cotty_serve.rm_batcher import MicroBatchRM
from cotty_serve.nli_guard import NliFaithfulnessGuard
from cotty_serve.router import RouteDecision, decide_chunk_route

LOG = logging.getLogger("cotty.server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

# Configuration via environment variables
GEN_VLLM_URL = os.getenv("HUMANIZER_GEN_URL", "http://127.0.0.1:8001/v1")
SHORT_GEN_URL = os.getenv("HUMANIZER_SHORT_GEN_URL", "")  # optional second llama-server running universal for short/casual snippets
SHORT_DENSE_MAX_WORDS = int(os.getenv("HUMANIZER_SHORT_DENSE_MAX_WORDS", "25"))  # in dense/blog mode, route >=25w to dense!
VER_VLLM_URL = os.getenv("HUMANIZER_VER_URL", "http://127.0.0.1:8002/v1")
VER_MODEL = os.getenv("HUMANIZER_VER_MODEL", "Qwen/Qwen2.5-14B-Instruct")
BACKEND_STYLE = os.getenv("HUMANIZER_BACKEND_STYLE", "vllm").lower()  # "vllm" or "llama_cpp"
GEN_MODEL_OVERRIDE = os.getenv("HUMANIZER_GEN_MODEL_OVERRIDE", "")
RM_CKPT = os.getenv("HUMANIZER_RM_CKPT", "")
RM_DEVICE = os.getenv("HUMANIZER_RM_DEVICE", "cuda:0")
RM_EARLY_THR = float(os.getenv("HUMANIZER_RM_EARLY_THR", "0.84"))
RM_CREATIVE_EARLY_THR = float(os.getenv("HUMANIZER_RM_CREATIVE_EARLY_THR", "0.88"))
RM_FAILOVER_THR = float(os.getenv("HUMANIZER_RM_FAILOVER_THR", "0.76"))
MAX_CONCURRENT_REQUESTS = int(os.getenv("HUMANIZER_MAX_CONCURRENCY", "64"))
MAX_CHUNK_CONCURRENCY = int(os.getenv("HUMANIZER_MAX_CHUNK_CONCURRENCY", "1" if BACKEND_STYLE == "llama_cpp" else "128"))
DISABLE_VERIFIER = os.getenv("HUMANIZER_DISABLE_VERIFIER", "0") == "1"
MOCK_BACKENDS = os.getenv("HUMANIZER_MOCK_BACKENDS", "0") == "1"
FACTBAG_MODE = os.getenv("HUMANIZER_FACTBAG_MODE", "0") == "1"
FORCE_TWO_PASS = os.getenv("HUMANIZER_FORCE_TWO_PASS", "0") == "1"
AUTHOR_TAG_MODE = os.getenv("HUMANIZER_AUTHOR_TAG_MODE", "0") == "1"
AUTHOR_STYLE_BANK_PATH = os.getenv("HUMANIZER_AUTHOR_STYLE_BANK", "")
LORA_MAP_RAW = os.getenv("HUMANIZER_LORA_MAP", "").strip()
LORA_ADAPTER_MAP: dict[str, int] = {}
if LORA_MAP_RAW:
    try:
        LORA_ADAPTER_MAP = {str(k): int(v) for k, v in json.loads(LORA_MAP_RAW).items()}
    except Exception:
        # Also support comma-separated "author:id,author2:id2" format
        for part in LORA_MAP_RAW.split(","):
            if ":" in part:
                k, v = part.rsplit(":", 1)
                if k.strip() and v.strip().isdigit():
                    LORA_ADAPTER_MAP[k.strip()] = int(v.strip())
        if not LORA_ADAPTER_MAP:
            LOG.error("Failed parsing HUMANIZER_LORA_MAP=%r", LORA_MAP_RAW)
EXEMPLAR_BANK_PATH = os.getenv("HUMANIZER_EXEMPLAR_BANK", "")
EXEMPLAR_ELONGATE = float(os.getenv("HUMANIZER_EXEMPLAR_ELONGATE", "1.05"))


def _load_author_style_bank(path_str: str) -> dict[str, list[str]]:
    if not path_str or not Path(path_str).exists():
        return {}
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if isinstance(v, list):
                out[str(k)] = [str(x).strip() for x in v if isinstance(x, str) and str(x).strip()]
    return out


_AUTHOR_STYLE_BANK: dict[str, list[str]] = _load_author_style_bank(AUTHOR_STYLE_BANK_PATH)


def _sample_author_style_ref(author: str, seed_val: int) -> str:
    if not author or not _AUTHOR_STYLE_BANK:
        return ""
    pool = _AUTHOR_STYLE_BANK.get(author) or []
    if not pool:
        return ""
    rng = random.Random(seed_val)
    chosen = rng.sample(pool, min(2, len(pool)))
    return "\n\n".join(chosen)
def _load_exemplar_bank(path_str: str) -> dict[str, Any]:
    if not path_str or not Path(path_str).exists():
        return {}
    raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
    for bucket_key in ("by_register", "by_author"):
        bucket = raw.get(bucket_key)
        if isinstance(bucket, dict):
            for k, items in bucket.items():
                if isinstance(items, list):
                    bucket[k] = [s.replace("\\n", "\n").strip() for s in items if isinstance(s, str)]
    return raw


_EXEMPLAR_BANK: dict[str, Any] = _load_exemplar_bank(EXEMPLAR_BANK_PATH)

REGISTERS = [
    "engineering_blog",
    "systems_telemetry",
    "clinical_science",
    "business_finance_legal",
    "journalism_news",
    "general_nonfiction",
    "casual_workplace_email",
    "casual_qa_explainer",
    "essay_opinion_review",
]

REGISTER_VOICES = {
    "engineering_blog": ["dev_notes", "systems_lang", "data_systems", "general"],
    "systems_telemetry": ["systems", "distributed", "internals", "general"],
    "clinical_science": ["general", "cotty", "general", "general"],
    "business_finance_legal": ["general", "business", "essay_startup", "general"],
    "journalism_news": ["general", "general", "general", "general"],
    "general_nonfiction": ["general", "essay_startup", "general", "general"],
    "casual_workplace_email": ["general", "general", "general", "general"],
    "casual_qa_explainer": ["general", "general", "general", "general"],
    "essay_opinion_review": ["essay_startup", "essay_protocol", "general", "general"],
}

DETECT_REG_SYS = (
    "Classify the register of the following passage into EXACTLY ONE of these 9 labels:\n"
    + ", ".join(REGISTERS)
    + "\nOutput ONLY the single label, nothing else."
)

FACTBAG_EXTRACT_SYS = (
    "You extract a complete, lossless, flat list of plain-English factual propositions from any passage.\n"
    "Rules:\n"
    "1. Output ONLY bullet points starting with '- '. No intro, no outro, no headings.\n"
    "2. Each bullet MUST be a self-contained proposition (8 to 22 words) that ALWAYS keeps its "
    "subject/entity attached to its exact number, unit, currency ($, €, £, ₹), date/day of week, pronoun/gender (he/she/they), or claim — NEVER output an orphaned number fragment.\n"
    "3. Translate abstract LLM/corporate buzzwords (e.g. 'underlying premise', 'statistically identifiable patterns', 'binary distinction', 'cognitive participation', 'seamless', 'underscores', 'AI-mediated world') into plain, concrete everyday English — NEVER copy 4+ word prose phrases or AI clichés into the bullets.\n"
    "4. NEVER split a negation, exception, cap, or conditional ('do NOT', 'unless', 'except', 'only if', 'if X then Y') across separate bullets — keep the full rule and polarity intact in ONE bullet.\n"
    "5. Bind every owner/speaker name to its exact action or quote, preserve irony/criticism without softening it, and capture EVERY point with 100% precision. Strip rhetorical transitions only. Do NOT invent facts."
)


async def _detect_register(orig_source: str) -> str:
    assert STATE.http is not None
    payload = {
        "model": VER_MODEL,
        "messages": [
            {"role": "system", "content": DETECT_REG_SYS},
            {"role": "user", "content": orig_source[:900]},
        ],
        "temperature": 0.0,
        "max_tokens": 16,
    }
    try:
        r = await STATE.http.post(f"{VER_VLLM_URL}/chat/completions", json=payload, timeout=30.0)
        r.raise_for_status()
        raw = r.json()["choices"][0]["message"]["content"].strip().lower()
        for reg in REGISTERS:
            if reg in raw:
                return reg
    except Exception as e:
        LOG.warning("Register detection failed (%s); defaulting to general_nonfiction", e)
    return "general_nonfiction"


def _build_factbag_source(orig_source: str, sh_bullets: list[str], reg: str, seed_val: int, ci: int) -> str:
    body = "[ATOMIC FACTS - UNORDERED]\n" + "\n".join(f"- {b}" for b in sh_bullets)
    if not _EXEMPLAR_BANK:
        return body
    auth_list = REGISTER_VOICES.get(reg, ["general"] * 4)
    want_a = auth_list[ci % len(auth_list)]
    if want_a != "general" and len(_EXEMPLAR_BANK.get("by_author", {}).get(want_a, [])) >= 2:
        pool = _EXEMPLAR_BANK["by_author"][want_a]
        auth_tag = want_a
    else:
        pool = _EXEMPLAR_BANK.get("by_register", {}).get(reg) or _EXEMPLAR_BANK["by_register"]["general_nonfiction"]
        auth_tag = "general"
    exs = random.Random(seed_val).sample(pool, min(2, len(pool)))
    ex_body = "\n\n".join(f"[{ei + 1}]\n{et}" for ei, et in enumerate(exs))
    wc = len(orig_source.split())
    tgt_bucket = max(70, int(round((wc * EXEMPLAR_ELONGATE) / 10.0) * 10))
    return (
        f'<exemplars register="{reg}" author="{auth_tag}">\n{ex_body}\n</exemplars>\n'
        f"[REGISTER: {reg} | AUTHOR: {auth_tag} | TARGET_WORDS: ~{tgt_bucket}]\n"
        + body
    )


def _parse_fact_bullets(raw: str) -> list[str]:
    out: list[str] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        m = re.match(r"^(?:[-*•]+|\d+[.)])\s+(.*)$", s)
        if m and len(m.group(1).split()) >= 3:
            out.append(m.group(1).strip())
    return out


async def _extract_factbag_bullets(orig_source: str) -> list[str]:
    """Use the verifier LLM (:8002) to extract lossless subject-complete atomic facts + missing-number guard."""
    assert STATE.http is not None
    payload = {
        "model": VER_MODEL,
        "messages": [
            {"role": "system", "content": FACTBAG_EXTRACT_SYS},
            {"role": "user", "content": f"Passage:\n{orig_source}\n\nAtomic facts (bullet list):"},
        ],
        "temperature": 0.0,
        "max_tokens": min(600, max(220, int(len(orig_source.split()) * 1.6))),
    }
    try:
        r = await STATE.http.post(f"{VER_VLLM_URL}/chat/completions", json=payload, timeout=90.0)
        r.raise_for_status()
        raw = r.json()["choices"][0]["message"]["content"].strip()
        bullets = _parse_fact_bullets(raw)
    except Exception as e:
        LOG.warning("Fact-bag extraction failed (%s); falling back to raw source", e)
        return []

    if bullets:
        facts_str = "\n".join(f"- {b}" for b in bullets)
        missing = sorted(set(_norm_nums(orig_source)) - set(_norm_nums(facts_str)))
        if missing:
            try:
                p2 = {
                    "model": VER_MODEL,
                    "messages": [
                        {"role": "system", "content": FACTBAG_EXTRACT_SYS},
                        {
                            "role": "user",
                            "content": (
                                f"Passage:\n{orig_source}\n\nExisting facts:\n{facts_str}\n\n"
                                f"Missing exact values: {', '.join(missing)}.\n"
                                "Output ONLY additional complete '- ' propositions covering those missing values:"
                            ),
                        },
                    ],
                    "temperature": 0.0,
                    "max_tokens": 220,
                }
                r2 = await STATE.http.post(f"{VER_VLLM_URL}/chat/completions", json=p2, timeout=60.0)
                r2.raise_for_status()
                extra = _parse_fact_bullets(r2.json()["choices"][0]["message"]["content"].strip())
                bullets.extend(extra)
            except Exception:
                pass
    return bullets


class RewriteRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=200000)
    mode: Literal["auto", "short", "long", "dense"] = "auto"
    tier: Literal["fast", "balanced", "strict"] = "balanced"
    fidelity: Literal["auto", "strict", "balanced", "creative"] = "strict"
    deorder_plain: bool | None = None
    preserve_order: bool | None = None
    author: str | None = None
    adapter: str | int | None = None
    adapter_scale: float = Field(1.0, ge=0.0, le=2.0)
    verify: bool = True
    preserve_markdown: bool = True
    return_candidates: bool = False
    outer_hops: int = Field(1, ge=1, le=2)
    typography: Literal["ascii", "smart_typography", "unicode_punct", "unicode_punct_all"] = "ascii"


class ChunkMetrics(BaseModel):
    profile: str
    route_branch: str = ""
    adapter_used: str = ""
    failover_used: bool = False
    route_reasons: list[str] = Field(default_factory=list)
    words: int
    len_ratio: float
    o4: float
    rm_prob: float
    det_ok: bool
    faithful: bool | None
    verify_issues: list[str] = Field(default_factory=list)


class RewriteResponse(BaseModel):
    text: str
    latency_ms: int
    structured_markdown: bool = False
    doc_type: str | None = None
    author_used: str | None = None
    fidelity_used: str | None = None
    route_reason: str | None = None
    email_subject: str | None = None
    typography_used: str = "ascii"
    chunks: list[ChunkMetrics]
    candidates: list[dict[str, Any]] | None = None


class BatchRewriteRequest(BaseModel):
    items: list[RewriteRequest] = Field(..., min_length=1, max_length=200)


class BatchRewriteResponse(BaseModel):
    results: list[RewriteResponse]
    total_latency_ms: int


class JobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "done", "error"]
    created_at: float
    finished_at: float | None = None
    result: RewriteResponse | None = None
    error: str | None = None


class ServerState:
    def __init__(self) -> None:
        self.http: httpx.AsyncClient | None = None
        self.rm = MicroBatchRM(ckpt_path=RM_CKPT, device=RM_DEVICE)
        self.nli = NliFaithfulnessGuard()
        self.req_sem = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
        self.chunk_sem = asyncio.Semaphore(MAX_CHUNK_CONCURRENCY)
        self.lora_lock = asyncio.Lock()
        self.active_lora_id: int | None = None
        self.active_lora_scale: float | None = None
        self.jobs: dict[str, JobStatus] = {}
        self.in_flight = 0
        self.total_completed = 0
        self.total_errors = 0
        self.latencies_ms: list[int] = []
        self.recent: deque[dict[str, Any]] = deque(maxlen=30)


STATE = ServerState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=128)
    STATE.http = httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(180.0, connect=10.0))
    if not MOCK_BACKENDS:
        STATE.rm.load()
        STATE.nli.load()
    await STATE.rm.start()
    LOG.info(
        "Cotty server ready | max_concurrency=%d gen=%s ver=%s mock=%s",
        MAX_CONCURRENT_REQUESTS, GEN_VLLM_URL, VER_VLLM_URL, MOCK_BACKENDS,
    )
    try:
        yield
    finally:
        await STATE.rm.stop()
        if STATE.http is not None:
            await STATE.http.aclose()


app = FastAPI(title="Cotty High-Concurrency Rewrite Server", version="0.1.0", lifespan=lifespan)


async def _gen_call(payload: dict[str, Any], base_url: str = GEN_VLLM_URL) -> list[str]:
    assert STATE.http is not None
    for attempt in range(2):
        try:
            resp = await STATE.http.post(f"{base_url}/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            out: list[str] = []
            for c in data["choices"]:
                txt = c.get("text") or ""
                if c.get("finish_reason") == "stop":
                    txt += "\n</article>"
                out.append(txt)
            return out
        except httpx.TimeoutException:
            # Never retry timed-out generations: retrying piles duplicate work onto busy GPU slots!
            raise
        except Exception as exc:
            if attempt == 1:
                raise
            LOG.warning("Generator backend retry %d: %s", attempt + 1, exc)
            await asyncio.sleep(0.25)
    return []


async def _vllm_generate_n(
    prompt: str,
    model_name: str,
    n: int,
    max_tokens: int,
    temp: float,
    top_p: float,
    rep_penalty: float,
    dry_multiplier: float,
    base_url: str = GEN_VLLM_URL,
) -> list[str]:
    if MOCK_BACKENDS:
        await asyncio.sleep(0.03)
        # Produce clean realistic mock completion matching orig numbers/IDs
        src = prompt.split("<source>\n", 1)[1].split("\n</source>", 1)[0]
        return [f"{src}\n</article>" for _ in range(n)]

    eff_model = GEN_MODEL_OVERRIDE or model_name
    base_payload: dict[str, Any] = {
        "model": eff_model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "stop": ["</article>", "<source>"],
    }
    if BACKEND_STYLE == "llama_cpp":
        # Match HuggingFace generate() exactly: disable top_k/min_p truncation,
        # apply multiplicative repeat_penalty over full prompt+gen, and enable DRY
        # n-gram anti-copying (mirrors SourceNgramPenaltyProcessor(n=3) natively in Metal).
        # CRITICAL: Never let DRY penalize multi-token numbers (e.g. "567,008", "1,454,284", "2.80"),
        # technical identifiers ("ESP32-S3", "en_US-kristin-medium"), or LaTeX tokens!
        # Adding digits & punctuation to dry_sequence_breakers breaks DRY chains across numbers/IDs/LaTeX
        # while still preventing 4+ word prose copying.
        base_payload.update(
            {
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": rep_penalty,
                "repeat_last_n": 2048,
                "dry_multiplier": dry_multiplier,
                "dry_base": 1.75,
                "dry_allowed_length": int(os.getenv("HUMANIZER_DRY_ALLOWED_LENGTH", "4")),
                "dry_penalty_last_n": 2048,
                "dry_sequence_breakers": [
                    "\n", ":", "\"", "*", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
                    ",", ".", "-", "_", "$", "\\", "`", "/", "%",
                ],
                "cache_prompt": True,
            }
        )
        if n > 1:
            batches = await asyncio.gather(*(_gen_call({**base_payload, "n": 1}, base_url=base_url) for _ in range(n)))
            return [txt for b in batches for txt in b]
        return await _gen_call({**base_payload, "n": 1}, base_url=base_url)

    if BACKEND_STYLE == "mlx":
        # Ultra-fast Apple Silicon MLX Merged-8bit engine: shared-prefix batched generation (n candidates share 1 prefill!)
        base_payload.update(
            {
                "n": n,
                "repeat_penalty": rep_penalty,
                "dry_multiplier": dry_multiplier,
                "dry_base": 1.75,
                "dry_allowed_length": int(os.getenv("HUMANIZER_DRY_ALLOWED_LENGTH", "4")),
            }
        )
        return await _gen_call(base_payload, base_url=base_url)

    # vLLM backend
    # Note: do NOT stack presence_penalty / frequency_penalty on top of repetition_penalty
    # for v14_human_anticopy_dpo — stacking them degrades English function words and injects
    # artifacts (e.g., stray tags/script switches). v14_dpo already carries anti-copy training.
    base_payload.update(
        {
            "n": n,
            "top_k": -1,
            "min_p": 0.0,
            "repetition_penalty": rep_penalty,
        }
    )
    return await _gen_call(base_payload, base_url=base_url)


async def _vllm_verify_one(orig_source: str, rewrite: str, fast: bool = False, fidelity: str = "strict") -> dict[str, Any]:
    if MOCK_BACKENDS or fidelity == "creative":
        if MOCK_BACKENDS:
            await asyncio.sleep(0.015)
        return {"faithful": True, "hallucinations": [], "contradictions": [], "omissions": []}

    assert STATE.http is not None
    sys_prompt = (
        VERIFY_BALANCED_SYS_PROMPT
        if fidelity == "balanced"
        else (VERIFY_FAST_SYS_PROMPT if fast else VERIFY_SYS_PROMPT)
    )
    payload = {
        "model": VER_MODEL,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": VERIFY_USR_TPL.format(source=orig_source, rewrite=rewrite)},
        ],
        "temperature": 0.0,
        "max_tokens": 360,
    }
    for attempt in range(3):
        try:
            resp = await STATE.http.post(f"{VER_VLLM_URL}/chat/completions", json=payload)
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"]
            verdict = parse_verify_json(raw)
            if fidelity == "balanced":
                # Strict balanced gate: zero contradictions/metric-swaps, zero hallucinations/reply-bleed, <=1 omission!
                verdict["faithful"] = (
                    len(verdict.get("contradictions") or []) == 0
                    and len(verdict.get("hallucinations") or []) == 0
                    and len(verdict.get("omissions") or []) <= 1
                )
            return verdict
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if attempt == 2:
                LOG.error("Verifier failed after 3 attempts: %s", exc)
                return {"faithful": False, "hallucinations": ["verifier_error"], "contradictions": [], "omissions": []}
            await asyncio.sleep(0.25 * (attempt + 1))
    return {"faithful": False, "hallucinations": ["verifier_error"], "contradictions": [], "omissions": []}




async def _surgical_fact_patch(orig_source: str, draft: str, verdict: dict[str, Any], orig_o4: float, orig_rm: float) -> tuple[str, dict[str, Any]] | None:
    """Budget-gated local Qwen-14B surgical fact fixer (minimal span edits, restores missing numbers, preserves human cadence & low o4)."""
    if MOCK_BACKENDS or DISABLE_VERIFIER or STATE.http is None:
        return None
    from cotty_serve.core import _norm_nums
    orig_nums = _norm_nums(orig_source)
    draft_nums = _norm_nums(draft)
    missing_nums = [n for n in orig_nums if n not in draft_nums]
    extra_nums = [n for n in draft_nums if n not in orig_nums]
    issues = []
    if missing_nums:
        issues.append(f"missing_numbers: DRAFT dropped exact numbers {missing_nums} from SOURCE; restore them with exact attribution.")
    if extra_nums:
        issues.append(f"invented_numbers: DRAFT added numbers {extra_nums} not in SOURCE; remove or correct them.")
    from cotty_serve.core import extra_proper_nouns
    inv_pns = extra_proper_nouns(orig_source, draft)
    if inv_pns:
        issues.append(f"invented_names: DRAFT invented proper nouns/acronyms {inv_pns} not in SOURCE; delete or replace them with SOURCE terms.")
    for k in ("contradictions", "hallucinations", "omissions"):
        for item in (verdict.get(k) or []):
            issues.append(f"{k[:-1]}: {item}")
    if not issues:
        return None
    sys_p = (
        "You are a surgical fact-repair editor. Given SOURCE, DRAFT, and ISSUES, fix ONLY the factual bugs "
        "(swapped/missing numbers, flipped polarity, hallucinated claims, HN/forum reply bleed like addressing 'your' when SOURCE is standalone, gibberish) "
        "using minimal local substring replacements that preserve DRAFT's exact casual human voice and structure. "
        "NEVER rewrite unaffected bullets/sentences and NEVER copy 4+ consecutive words verbatim from SOURCE. "
        "Return ONLY minified JSON: "
        '{"edits":[{"old":"exact substring from DRAFT","new":"short casual replacement"}]}'
    )
    usr_p = f"SOURCE:\n{orig_source}\n\nDRAFT:\n{draft}\n\nISSUES:\n" + "\n".join(f"- {x}" for x in issues[:6]) + "\n\nJSON:"
    payload = {
        "model": VER_MODEL,
        "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        "temperature": 0.0,
        "max_tokens": 340,
    }
    try:
        resp = await STATE.http.post(f"{VER_VLLM_URL}/chat/completions", json=payload, timeout=35.0)
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        edits = json.loads(m.group(0)).get("edits") or []
    except Exception as exc:
        LOG.warning("Surgical patcher call failed: %s", exc)
        return None
    patched = draft
    orig_words = max(1, len(draft.split()))
    changed_words = 0
    severe = bool(verdict.get("contradictions") or verdict.get("hallucinations") or missing_nums or extra_nums)
    max_span = 42 if severe else 18
    max_diff_frac = 0.45 if (severe and orig_words <= 110) else (0.28 if severe else 0.14)
    for ed in edits:
        old_s = str(ed.get("old") or "")
        new_s = str(ed.get("new") or "")
        if not old_s or old_s == new_s or old_s not in patched:
            continue
        span_w = max(len(old_s.split()), len(new_s.split()))
        if span_w > max_span:
            continue
        cand_txt = patched.replace(old_s, new_s, 1)
        cand_det = score_candidate_det(orig_source, cand_txt)
        if cand_det.get("o4", 1.0) > max(0.14, orig_o4 + 0.05):
            continue
        if (changed_words + span_w) / orig_words > max_diff_frac:
            continue
        patched = cand_txt
        changed_words += span_w
    if patched == draft:
        LOG.info("Surgical patch skipped (0 valid edits within budget; raw_edits=%d)", len(edits))
        return None
    new_v = await _vllm_verify_one(orig_source, patched, fast=False, fidelity="balanced")
    old_d = score_candidate_det(orig_source, draft)
    new_d = score_candidate_det(orig_source, patched)
    old_nr, new_nr = old_d.get("num_recall", 1.0), new_d.get("num_recall", 1.0)
    old_ex, new_ex = old_d.get("extra_nums", 0), new_d.get("extra_nums", 0)
    old_bad = len(verdict.get("contradictions") or []) + len(verdict.get("hallucinations") or [])
    new_bad = len(new_v.get("contradictions") or []) + len(new_v.get("hallucinations") or [])
    if new_v.get("faithful") or new_bad < old_bad or (new_nr > old_nr and new_bad <= old_bad) or (new_ex < old_ex and new_nr >= old_nr and new_bad <= old_bad):
        LOG.info("Surgical patch applied (%d/%d words changed, nr %.2f->%.2f, bad %d->%d) -> faithful=%s",
                 changed_words, orig_words, old_nr, new_nr, old_bad, new_bad, new_v.get("faithful"))
        return patched, new_v
    LOG.info("Surgical patch rejected after re-verify (nr %.2f->%.2f, bad %d->%d)", old_nr, new_nr, old_bad, new_bad)
    return None


async def _cancel_tasks(tasks: set[asyncio.Task]) -> None:
    if not tasks:
        return
    for t in tasks:
        if not t.done():
            t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def _has_dual_adapters() -> bool:
    return bool(SHORT_GEN_URL) or BACKEND_STYLE == "vllm"


def _adapter_url(adapter_name: str) -> str:
    if BACKEND_STYLE == "llama_cpp" and SHORT_GEN_URL:
        return SHORT_GEN_URL if adapter_name == "universal" else GEN_VLLM_URL
    return GEN_VLLM_URL


def _apply_fidelity_det(cand: dict[str, Any], fidelity: str) -> dict[str, Any]:
    """Adjust deterministic det_ok gate for balanced/creative fidelity modes while keeping subject/entity invariants."""
    if fidelity == "strict":
        return cand
    if fidelity == "creative":
        cand["det_ok"] = bool(
            cand.get("closed", True)
            and cand.get("social_tags_ok", True)
            and cand.get("chars_ok", True)
            and cand.get("polarity_ok", True)
            and cand.get("persona_ok", True)
            and (not cand.get("extra_url", False))
            and (not cand.get("extra_cite", False))
            and (not cand.get("leaked_sig", False))
            and cand.get("entity_recall", 1.0) >= 0.70
            and cand.get("extra_entities", 0) <= 1
            and cand.get("o4", 1.0) <= 0.25
            and cand.get("rep3", 1.0) <= 0.08
            and 0.60 <= cand.get("len_ratio", 1.0) <= 1.85
            and cand.get("words", 0) >= 25
        )
    elif fidelity == "balanced":
        cand["det_ok"] = bool(
            cand.get("closed", True)
            and cand.get("pov_ok", True)
            and cand.get("lead_ok", True)
            and cand.get("latex_ok", True)
            and cand.get("social_tags_ok", True)
            and cand.get("chars_ok", True)
            and cand.get("polarity_ok", True)
            and cand.get("persona_ok", True)
            and (not cand.get("extra_url", False))
            and (not cand.get("extra_cite", False))
            and (not cand.get("leaked_sig", False))
            and cand.get("num_recall", 1.0) >= 0.90
            and cand.get("extra_nums", 0) == 0
            and cand.get("name_recall", 1.0) >= 0.75
            and cand.get("entity_recall", 1.0) >= 0.80
            and cand.get("extra_entities", 0) <= 1
            and cand.get("extra_proper_nouns", 0) == 0
            and cand.get("o4", 1.0) <= 0.14
            and cand.get("rep3", 1.0) <= 0.08
            and 0.70 <= cand.get("len_ratio", 1.0) <= 1.75
        )
    return cand


async def _rewrite_chunk(
    orig_source: str,
    mode: str,
    tier: str,
    deorder_override: bool | None,
    do_verify: bool,
    is_caption: bool = False,
    in_structured_doc: bool = False,
    doc_chunks: int = 1,
    preserve_order: bool = False,
    author: str = "",
    style_ref: str = "",
    fidelity: str = "strict",
    seed_override: str | None = None,
    max_chars: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], RouteDecision]:
    async with STATE.chunk_sem:
        decision = decide_chunk_route(
            orig_source,
            mode=mode,
            tier=tier,
            is_caption=is_caption,
            in_structured_doc=in_structured_doc,
            doc_chunks=doc_chunks,
            has_dual_adapters=_has_dual_adapters(),
        )
        prof = decision.primary_profile
        if decision.primary_adapter == "verbatim":
            wc = len(orig_source.split())
            pick = {
                "text": orig_source,
                "words": wc,
                "len_ratio": 1.0,
                "o4": 1.0,
                "rm_prob": 1.0,
                "det_ok": True,
                "adapter_used": "verbatim",
                "failover_used": False,
                "llm_verify": {"faithful": True, "hallucinations": [], "contradictions": [], "omissions": []},
            }
            return pick, [], decision

        # Never scramble sentence order in structured docs, LaTeX/stepwise text, or explicit preserve_order mode!
        order_locked = preserve_order or in_structured_doc or has_ordered_structure(orig_source)
        use_deorder = False if order_locked else (prof.deorder_plain if deorder_override is None else deorder_override)
        if fidelity == "creative":
            do_verify = False
        eff_author = author if AUTHOR_TAG_MODE else ""
        eff_style = style_ref if AUTHOR_TAG_MODE else ""
        fast_ver = False  # always use full VERIFY_SYS_PROMPT with 'checks' to catch reversed gains/negations
        early_o4_cap = 0.08 if tier == "fast" else 0.06
        gen_url = _adapter_url(decision.primary_adapter)

        all_cands: list[dict[str, Any]] = []
        seeds = [seed_override] if seed_override else [orig_source]
        req_seed = uuid.uuid4().int & 0xFFFF
        early_winner: dict[str, Any] | None = None
        failover_used = False

        factbag_bullets: list[str] = []
        detected_reg: str = "general_nonfiction"
        if FACTBAG_MODE and not MOCK_BACKENDS:
            if _EXEMPLAR_BANK:
                factbag_bullets, detected_reg = await asyncio.gather(
                    _extract_factbag_bullets(orig_source),
                    _detect_register(orig_source),
                )
            else:
                factbag_bullets = await _extract_factbag_bullets(orig_source)

        k_schedule = (prof.k_rounds[0],) if (FACTBAG_MODE and factbag_bullets) else prof.k_rounds
        # Fast adaptive 2+2 wave on llama_cpp (M2 Ultra Metal): start with 2 candidates per chunk
        # (2 concurrent chunks x 2 cands = exact 4 slots, ~2x higher per-slot TPS than 6-8 way contention!).
        # If either passes det_ok + MLX RM >= 0.84 + NLI, stop immediately; otherwise escalate to +2 in Round 2!
        if BACKEND_STYLE == "mlx" and len(k_schedule) >= 2:
            # MLX Merged-8bit shared-prefix batching: 1 prefill + 4 parallel candidates in ~3.0s (157 t/s)!
            k_schedule = (4, 2) if tier == "strict" else (4,)
        elif BACKEND_STYLE == "llama_cpp" and len(k_schedule) >= 2:
            k_schedule = (2, 2, 2) if tier == "strict" else (2, 2)
        elif tier != "strict" and doc_chunks >= 4 and len(k_schedule) >= 2:
            k_schedule = (3,)
        elif tier != "strict" and doc_chunks == 3 and len(k_schedule) >= 2:
            k_schedule = (4,)
        force_two_pass = FORCE_TWO_PASS and len(k_schedule) >= 2 and not (FACTBAG_MODE and factbag_bullets)
        for r_idx, k_this in enumerate(k_schedule, start=1):
            max_seeds = 1 if r_idx == 1 else min(len(seeds), max(1, k_this // 2))
            active_seeds = seeds[:max_seeds]
            per_seed = max(1, (k_this + len(active_seeds) - 1) // len(active_seeds))
            rp = 1.03 if (FACTBAG_MODE and factbag_bullets) else (prof.rep_penalty if (r_idx == 1 or force_two_pass) else 1.0)
            # On hyper-dense numeric/LaTeX strict chunks (>=10 numbers or structured steps), dial back DRY slightly so exact metrics survive
            dense_num_strict = (fidelity == "strict") and (len(_norm_nums(orig_source)) >= 10 or has_ordered_structure(orig_source))
            base_dry = min(prof.dry_multiplier, 0.55) if dense_num_strict else prof.dry_multiplier
            dry = 0.6 if (FACTBAG_MODE and factbag_bullets) else (base_dry if (r_idx == 1 or force_two_pass) else 0.0)

            pending_gen: set[asyncio.Task] = set()
            pending_ver: dict[asyncio.Task, dict[str, Any]] = {}
            rem = k_this
            for s_i, seed_txt in enumerate(active_seeds):
                take = min(per_seed, rem)
                if take <= 0:
                    break
                rem -= take
                base_txt = (
                    deorder_preserve_bookends(seed_txt, seed=req_seed + r_idx * 31 + s_i)
                    if (use_deorder and (r_idx == 1 or force_two_pass) and not (FACTBAG_MODE and factbag_bullets))
                    else seed_txt
                )
                # For llama_cpp, spawn individual cancellable tasks so fast candidates trigger
                # pipelined verification & straggler cancellation immediately.
                if BACKEND_STYLE == "llama_cpp":
                    for ci in range(take):
                        if FACTBAG_MODE and factbag_bullets:
                            sh = list(factbag_bullets)
                            random.Random(req_seed + ci * 131 + s_i * 17).shuffle(sh)
                            fb_src = _build_factbag_source(orig_source, sh, detected_reg, req_seed + ci * 71 + s_i * 31, ci)
                            cand_prompt = OPEN_TPL.format(source=fb_src)
                            eff_max_tok = min(prof.max_new, max(180, int(len(orig_source.split()) * 2.1)))
                        else:
                            cand_prompt = format_rewrite_prompt(base_txt, author=eff_author, style_ref=eff_style)
                            _src_wc = len(orig_source.split())
                            _short_cap = max(36, int(_src_wc * 2.1) + 12) if _src_wc <= 40 else (
                                max(140, int(_src_wc * 1.75) + 32) if (fidelity == "strict" and _src_wc >= 90) else prof.max_new
                            )
                            eff_max_tok = min(prof.max_new, _short_cap, 96 if (max_chars is not None and max_chars <= 280) else prof.max_new)
                        pending_gen.add(
                            asyncio.create_task(
                                _vllm_generate_n(
                                    prompt=cand_prompt,
                                    model_name=prof.adapter_name,
                                    n=1,
                                    max_tokens=eff_max_tok,
                                    temp=prof.temp,
                                    top_p=prof.top_p,
                                    rep_penalty=rp,
                                    dry_multiplier=dry,
                                    base_url=gen_url,
                                )
                            )
                        )
                else:
                    if FACTBAG_MODE and factbag_bullets:
                        prompt = OPEN_TPL.format(source="[ATOMIC FACTS - UNORDERED]\n" + "\n".join(f"- {b}" for b in factbag_bullets))
                        eff_max_tok = min(prof.max_new, max(180, int(len(orig_source.split()) * 2.1)))
                    else:
                        prompt = format_rewrite_prompt(base_txt, author=eff_author, style_ref=eff_style)
                        _src_wc = len(orig_source.split())
                        _short_cap = max(36, int(_src_wc * 2.1) + 12) if _src_wc <= 40 else (
                            max(140, int(_src_wc * 1.75) + 32) if (fidelity == "strict" and _src_wc >= 90) else prof.max_new
                        )
                        eff_max_tok = min(prof.max_new, _short_cap, 96 if (max_chars is not None and max_chars <= 280) else prof.max_new)
                    pending_gen.add(
                        asyncio.create_task(
                            _vllm_generate_n(
                                prompt=prompt,
                                model_name=prof.adapter_name,
                                n=take,
                                max_tokens=eff_max_tok,
                                temp=prof.temp,
                                top_p=prof.top_p,
                                rep_penalty=rp,
                                dry_multiplier=dry,
                                base_url=gen_url,
                            )
                        )
                    )

            round_cands: list[dict[str, Any]] = []
            gen_done_count = 0
            total_gen_tasks = len(pending_gen)
            ver_launched = 0
            straggler_deadline: float | None = None

            try:
                while pending_gen or pending_ver:
                    wait_set: set[asyncio.Task] = set(pending_gen) | set(pending_ver.keys())
                    timeout: float | None = None
                    if straggler_deadline is not None and pending_gen and not pending_ver:
                        timeout = max(0.05, straggler_deadline - time.monotonic())

                    done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED, timeout=timeout)
                    if not done:
                        # Grace period for final straggler expired — cancel slow slot(s)!
                        await _cancel_tasks(pending_gen)
                        pending_gen.clear()
                        break

                    # Drain ALL completed generator tasks first so their candidates are scored in ONE batched RM call!
                    wave_cands: list[dict[str, Any]] = []
                    for t in done:
                        if t in pending_gen:
                            pending_gen.remove(t)
                            gen_done_count += 1
                            try:
                                raws = t.result()
                            except Exception as exc:
                                LOG.warning("Gen task error: %s", exc)
                                continue
                            for raw in raws:
                                wave_cands.append(
                                    _apply_fidelity_det(
                                        score_candidate_det(
                                            orig_source,
                                            raw,
                                            max_lr=(min(prof.max_lr, 1.20) if (max_chars is not None and max_chars <= 280) else prof.max_lr),
                                            max_chars=max_chars,
                                        ),
                                        fidelity,
                                    )
                                )
                        elif t in pending_ver:
                            cand = pending_ver.pop(t)
                            try:
                                verdict = t.result()
                            except Exception:
                                verdict = {"faithful": False, "hallucinations": ["verifier_error"], "contradictions": [], "omissions": []}
                            cand["llm_verify"] = verdict
                            if verdict.get("faithful"):
                                early_winner = cand

                    if wave_cands and early_winner is None:
                        rm_scores = await STATE.rm.score_texts([c["text"] for c in wave_cands])
                        for c, rm in zip(wave_cands, rm_scores):
                            c["rm_prob"] = rm
                            c["round"] = r_idx
                            c["adapter_used"] = decision.primary_adapter
                        round_cands.extend(wave_cands)
                        all_cands.extend(wave_cands)

                        # Pipeline verification immediately on strong low-overlap det_ok candidates!
                        # When force_two_pass is active, never early-stop during Round 1 (always run Pass 2!).
                        if not (force_two_pass and r_idx == 1):
                            for c in sorted(wave_cands, key=lambda x: (-x["rm_prob"], x["o4"])):
                                no_ver = (not do_verify) or DISABLE_VERIFIER
                                early_thr = RM_CREATIVE_EARLY_THR if fidelity == "creative" else (RM_EARLY_THR if no_ver else prof.early_rm)
                                if (
                                    c["det_ok"]
                                    and c["rm_prob"] >= early_thr
                                    and (not prof.prefer_low_o4 or c["o4"] <= max(early_o4_cap, 0.10))
                                ):
                                    if no_ver:
                                        if not MOCK_BACKENDS and STATE.nli.enabled and "nli_ok" not in c:
                                            nr = (await STATE.nli.score_candidates(orig_source, [c["text"]]))[0]
                                            c.update(nr)
                                        if c.get("nli_ok", True):
                                            early_winner = c
                                            break
                                    elif ver_launched < 2:
                                        ver_launched += 1
                                        vt = asyncio.create_task(_vllm_verify_one(orig_source, c["text"], fast=fast_ver, fidelity=fidelity))
                                        pending_ver[vt] = c

                    # Cancel bloated straggler slot once >= max(2, N-1) finished (2.5s grace if det_ok, 4.0s otherwise)
                    if (
                        early_winner is None
                        and straggler_deadline is None
                        and pending_gen
                        and gen_done_count >= max(2, total_gen_tasks - 1)
                    ):
                        grace = 2.5 if any(c["det_ok"] for c in round_cands) else 4.0
                        straggler_deadline = time.monotonic() + grace

                    if early_winner is not None:
                        await _cancel_tasks(pending_gen | set(pending_ver.keys()))
                        pending_gen.clear()
                        pending_ver.clear()
                        break
            finally:
                await _cancel_tasks(pending_gen | set(pending_ver.keys()))

            if early_winner is not None:
                break
            seeds = select_round_seeds(all_cands, orig_source, n_seeds=3, strict_nums=(fidelity == "strict"))

        # Deduplicate & rank top candidates for verification
        seen_txt: set[str] = set()
        uniq: list[dict[str, Any]] = []
        for c in sorted(
            all_cands,
            key=lambda x: (
                x["o4"] >= 0.70,
                not x.get("pov_ok", True),
                not x.get("lead_ok", True),
                not x["det_ok"],
                (x.get("llm_verify") or {}).get("faithful") is False,
                x.get("num_recall", 1.0) < 0.90,
                x.get("extra_nums", 0) > 0,
                x.get("extra_proper_nouns", 0) > 0,
                0 if (force_two_pass and x.get("round", 1) >= 2) else 1,
                -x.get("num_recall", 1.0),
                -x.get("name_recall", 1.0),
                0 if (prof.prefer_low_o4 and x["o4"] <= 0.06) else 1,
                -x["rm_prob"],
                x["o4"],
            ),
        ):
            if c["text"] and c["text"] not in seen_txt:
                seen_txt.add(c["text"])
                uniq.append(c)

        top_for_verify = uniq[: max(prof.verify_top_k, 4)]
        if early_winner is None and not MOCK_BACKENDS and STATE.nli.enabled and top_for_verify:
            nli_wave = [c for c in top_for_verify if "nli_ok" not in c and c.get("text")]
            if nli_wave:
                nli_res = await STATE.nli.score_candidates(orig_source, [c["text"] for c in nli_wave])
                for c, nr in zip(nli_wave, nli_res):
                    c.update(nr)
        if early_winner is None and do_verify and not DISABLE_VERIFIER and top_for_verify:
            # Verify top candidates in a single parallel wave (uses all 3-4 verifier slots at once!)
            wave = [c for c in top_for_verify if "llm_verify" not in c]
            if wave:
                verdicts = await asyncio.gather(*(_vllm_verify_one(orig_source, c["text"], fast=fast_ver, fidelity=fidelity) for c in wave))
                for c, v in zip(wave, verdicts):
                    c["llm_verify"] = v

        vf_det = [
            c for c in top_for_verify
            if c["det_ok"]
            and c.get("nli_ok", True)
            and (not do_verify or DISABLE_VERIFIER or (c.get("llm_verify") or {}).get("faithful"))
        ]

        # STAGE 2: AUTOMATIC CROSS-ADAPTER FAILOVER / R2 REFINEMENT
        # Fires automatically if primary adapter produced zero faithful det_ok candidates OR
        # its best faithful candidate has weak human-ness (rm_prob < 0.76).
        best_primary_rm = max((c["rm_prob"] for c in vf_det), default=0.0)
        if (
            early_winner is None
            and decision.fallback_profile is not None
            and decision.fallback_adapter is not None
            and (not vf_det or best_primary_rm < RM_FAILOVER_THR)
        ):
            failover_used = True
            fb_prof = decision.fallback_profile
            fb_url = _adapter_url(decision.fallback_adapter)
            # If primary already had a det_ok low-overlap draft, use it as an R2 seed with dry=0.0 (cross-adapter R2 polish!);
            # otherwise start fresh from orig_source (respecting deorder_plain if requested!).
            r1_det_seeds = [c["text"] for c in uniq if c["det_ok"] and c["o4"] <= 0.16][:2]
            if FACTBAG_MODE and factbag_bullets:
                # Never feed raw non-factbag orig_source into a Fact-Bag model!
                # Retry with 3 fresh shuffled Fact-Bag prompts at slightly tighter temperature.
                fb_prompts = []
                for fbi in range(3):
                    sh = list(factbag_bullets)
                    random.Random(req_seed + 503 + fbi * 173).shuffle(sh)
                    fb_src = _build_factbag_source(orig_source, sh, detected_reg, req_seed + 709 + fbi * 89, fbi + 1)
                    fb_prompts.append(OPEN_TPL.format(source=fb_src))
                fb_dry = 0.6
                fb_rp = 1.03
                fb_temp = 0.72
                fb_max_tok = min(fb_prof.max_new, max(180, int(len(orig_source.split()) * 2.1)))
            elif r1_det_seeds and decision.fallback_adapter == "dense":
                fb_prompts = [format_rewrite_prompt(r1_det_seeds[i % len(r1_det_seeds)], author=eff_author, style_ref=eff_style) for i in range(3)]
                fb_dry = 0.0
                fb_rp = 1.0
                fb_temp = fb_prof.temp
                fb_max_tok = fb_prof.max_new
            else:
                fb_base = seed_override or orig_source
                fb_src = deorder_preserve_bookends(fb_base, seed=req_seed + 97) if use_deorder else fb_base
                fb_prompts = [format_rewrite_prompt(fb_src, author=eff_author, style_ref=eff_style) for _ in range(3)]
                fb_dry = fb_prof.dry_multiplier
                fb_rp = 1.0
                fb_temp = fb_prof.temp
                fb_max_tok = fb_prof.max_new
            fb_tasks = [
                _vllm_generate_n(
                    prompt=p_txt,
                    model_name=fb_prof.adapter_name,
                    n=1 if BACKEND_STYLE == "llama_cpp" else 3,
                    max_tokens=fb_max_tok,
                    temp=fb_temp,
                    top_p=fb_prof.top_p,
                    rep_penalty=fb_rp,
                    dry_multiplier=fb_dry,
                    base_url=fb_url,
                )
                for p_txt in (fb_prompts if BACKEND_STYLE == "llama_cpp" else fb_prompts[:1])
            ]
            raw_fb = await asyncio.gather(*fb_tasks, return_exceptions=True)
            fb_cands = [
                _apply_fidelity_det(score_candidate_det(orig_source, raw, max_lr=fb_prof.max_lr, max_chars=max_chars), fidelity)
                for batch in raw_fb
                if isinstance(batch, list)
                for raw in batch
            ]
            if fb_cands:
                rm_scores = await STATE.rm.score_texts([c["text"] for c in fb_cands])
                for c, rm in zip(fb_cands, rm_scores):
                    c["rm_prob"] = rm
                    c["round"] = len(prof.k_rounds) + 1
                    c["adapter_used"] = decision.fallback_adapter
                all_cands.extend(fb_cands)
                det_fb = sorted(
                    [c for c in fb_cands if c["det_ok"] or (c.get("closed", True) and c.get("pov_ok", True) and c.get("lead_ok", True))],
                    key=lambda x: (
                        not x["det_ok"],
                        not x.get("closed", True),
                        x.get("len_ratio", 1.0) < 0.68,
                        -(x.get("num_recall", 1.0) - 0.15 * x.get("extra_nums", 0)),
                        -x["rm_prob"],
                        x["o4"],
                    ),
                )[:2]
                if det_fb and do_verify and not DISABLE_VERIFIER:
                    verdicts = await asyncio.gather(*(_vllm_verify_one(orig_source, c["text"], fast=fast_ver, fidelity=fidelity) for c in det_fb))
                    for c, v in zip(det_fb, verdicts):
                        c["llm_verify"] = v
                top_for_verify = det_fb + [c for c in top_for_verify if c["text"] not in {r["text"] for r in det_fb}]
                vf_det = [
                    c for c in top_for_verify
                    if c["det_ok"] and (not do_verify or DISABLE_VERIFIER or (c.get("llm_verify") or {}).get("faithful"))
                ]

        # STAGE 3: Conditional low-temp faithful rescue wave whenever zero det_ok (or verified) candidates exist!
        # On llama_cpp multi-chunk docs, skip redundant Stage 3 (our targeted faithful temp=0.45 rescue below handles empty safe_pool cleanly!)
        rescue_n = 0 if (tier == "fast" or (BACKEND_STYLE == "llama_cpp" and doc_chunks >= 2)) else (2 if (doc_chunks >= 3 and tier == "balanced") else 3)
        rescue_used = False
        if early_winner is None and not vf_det and rescue_n > 0:
            rescue_used = True
            rescue_adapter = decision.primary_adapter
            rescue_url = _adapter_url(rescue_adapter)
            rescue_prompt = format_rewrite_prompt(seed_override or orig_source, author=eff_author, style_ref=eff_style)
            rescue_tasks = [
                _vllm_generate_n(
                    prompt=rescue_prompt,
                    model_name=rescue_adapter,
                    n=1 if BACKEND_STYLE == "llama_cpp" else rescue_n,
                    max_tokens=prof.max_new,
                    temp=0.80,
                    top_p=0.93,
                    rep_penalty=1.0,
                    dry_multiplier=0.55,
                    base_url=rescue_url,
                )
                for _ in range(rescue_n if BACKEND_STYLE == "llama_cpp" else 1)
            ]
            raw_rescue = await asyncio.gather(*rescue_tasks, return_exceptions=True)
            rescue_cands = [
                _apply_fidelity_det(score_candidate_det(orig_source, raw, max_lr=prof.max_lr, max_chars=max_chars), fidelity)
                for batch in raw_rescue
                if isinstance(batch, list)
                for raw in batch
            ]
            if rescue_cands:
                rm_scores = await STATE.rm.score_texts([c["text"] for c in rescue_cands])
                for c, rm in zip(rescue_cands, rm_scores):
                    c["rm_prob"] = rm
                    c["round"] = len(prof.k_rounds) + 2
                    c["adapter_used"] = rescue_adapter
                all_cands.extend(rescue_cands)
                det_rescue = sorted(
                    [c for c in rescue_cands if c["det_ok"]],
                    key=lambda x: (-x["rm_prob"], x["o4"]),
                )[:3]
                if det_rescue:
                    if not MOCK_BACKENDS and STATE.nli.enabled:
                        nli_res = await STATE.nli.score_candidates(orig_source, [c["text"] for c in det_rescue])
                        for c, nr in zip(det_rescue, nli_res):
                            c.update(nr)
                    if do_verify and not DISABLE_VERIFIER:
                        verdicts = await asyncio.gather(*(_vllm_verify_one(orig_source, c["text"], fast=fast_ver, fidelity=fidelity) for c in det_rescue))
                        for c, v in zip(det_rescue, verdicts):
                            c["llm_verify"] = v
                        top_for_verify = det_rescue + [c for c in top_for_verify if c["text"] not in {r["text"] for r in det_rescue}]
                        vf_det = [c for c in det_rescue if c.get("nli_ok", True) and (c.get("llm_verify") or {}).get("faithful")]
                    else:
                        top_for_verify = det_rescue + [c for c in top_for_verify if c["text"] not in {r["text"] for r in det_rescue}]
                        vf_det = [c for c in det_rescue if c.get("nli_ok", True)] or det_rescue

        def _human_rank(c: dict[str, Any]) -> float:
            # Combine Style RM with human sentence-length burstiness, anti-AI-opener, and strong negative reward
            # for ungrounded medium/persona leaks ("in this post", "on this blog", fake openers, reply leaks).
            return (
                c["rm_prob"]
                + 0.08 * min(float(c.get("burst_cv", 0.35)), 0.65)
                - (0.10 if c.get("ai_opener", False) else 0.0)
                - (0.35 if not c.get("persona_ok", True) else 0.0)
            )

        vf_pool = ([c for c in vf_det if c.get("round", 1) >= 2] or vf_det) if force_two_pass else vf_det
        if early_winner is not None:
            pick = early_winner
        elif prof.prefer_low_o4 and vf_pool:
            low_o4 = [c for c in vf_pool if c["o4"] <= 0.08]
            pick = max(low_o4, key=_human_rank) if low_o4 else max(vf_pool, key=lambda c: (_human_rank(c), -c["o4"]))
        elif vf_pool:
            pick = max(vf_pool, key=_human_rank)
        else:
            # HARD SAFETY INVARIANT FALLBACK:
            # Strict precision docs (code/LaTeX/legal/clinical/3rd-person bios) keep hard entity/number/POV locks.
            # General essays/satire/creative prose ONLY hard-block truly broken/contradictory outputs so
            # users NEVER get back verbatim input just because a 300w essay had 3 extra capitalized nouns!
            has_structured_tokens = bool(
                re.search(r"`[^`\n]+`|\\(?:cite|ref|eqref|section|begin)\{|(?<!\w)[@#][A-Za-z0-9_.-]{2,}", orig_source)
            )
            strict_pov_doc = (
                (author not in {"cotty", "business", "forum_social", "social", "essay_alt", "explainer", "technical", "review", ""})
                or bool(re.match(r"^\s*[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\s+(?:is|was|has|leads|works|founded|serves)\b", orig_source.strip()))
            )
            is_high_stakes = bool(
                has_structured_tokens
                or strict_pov_doc
                or bool(re.search(r"\b(?:aggregate\s+liability|shall\s+not\s+exceed|subject\s+to\s+section|master\s+services\s+agreement|MUST\s+NOT|SHALL\s+NOT|co-administered|contraindicat)\b", orig_source, re.I))
            )

            def _is_safe_fallback(x: dict[str, Any]) -> bool:
                if not x.get("text") or x.get("words", 0) < max(8, int(len(orig_source.split()) * 0.40)):
                    return False
                if x.get("extra_url", False) or x.get("extra_cite", False) or x.get("leaked_sig", False):
                    return False
                if not x.get("social_tags_ok", True) or not x.get("polarity_ok", True):
                    return False
                if max_chars is not None and not x.get("chars_ok", True):
                    return False
                if is_high_stakes:
                    return bool(
                        x.get("closed", True)
                        and (x.get("pov_ok", True) or not strict_pov_doc)
                        and x.get("lead_ok", True)
                        and x.get("latex_ok", True)
                        and x.get("persona_ok", True)
                        and x.get("o4", 1.0) < 0.82
                        and x.get("num_recall", 1.0) >= 0.90
                        and x.get("extra_nums", 0) == 0
                        and x.get("entity_recall", 1.0) >= 0.70
                        and x.get("extra_entities", 0) <= 2
                        and float(x.get("nli_contra", 0.0)) < 0.55
                    )
                # General essays / blogs / satire: block only severe contradictions, major number corruption, or extreme drift
                return bool(
                    x.get("num_recall", 1.0) >= 0.80
                    and x.get("extra_nums", 0) <= 1
                    and x.get("o4", 1.0) < 0.75
                    and float(x.get("nli_contra", 0.0)) < 0.70
                )

            safe_pool = [c for c in all_cands if _is_safe_fallback(c)]
            if safe_pool and not MOCK_BACKENDS and STATE.nli.enabled:
                unscored = [c for c in safe_pool if "nli_ok" not in c]
                if unscored:
                    nli_res = await STATE.nli.score_candidates(orig_source, [c["text"] for c in unscored])
                    for c, nr in zip(unscored, nli_res):
                        c.update(nr)
                contra_cap = 0.55 if is_high_stakes else 0.70
                safe_pool = [c for c in safe_pool if float(c.get("nli_contra", 0.0)) < contra_cap]

            if not safe_pool and not MOCK_BACKENDS:
                # FAITHFUL LOW-TEMP RESCUE WAVE: if ALL high-temp candidates fabricated numbers/entities,
                # run a conservative pass anchored strictly to orig_source (temp=0.45, n=2) BEFORE fallback!
                try:
                    rescue_prompt = format_rewrite_prompt(orig_source, author=eff_author, style_ref=eff_style)
                    rescue_adapter = decision.primary_adapter
                    rescue_url = _adapter_url(rescue_adapter)
                    r_tasks = [
                        _vllm_generate_n(
                            prompt=rescue_prompt,
                            model_name=rescue_adapter,
                            n=1 if BACKEND_STYLE == "llama_cpp" else 2,
                            max_tokens=min(prof.max_new, max(36, int(len(orig_source.split()) * 2.1) + 12) if len(orig_source.split()) <= 40 else prof.max_new),
                            temp=0.45,
                            top_p=0.90,
                            rep_penalty=1.0,
                            dry_multiplier=0.0,
                            base_url=rescue_url,
                        )
                        for _ in range(2 if BACKEND_STYLE == "llama_cpp" else 1)
                    ]
                    r_batches = await asyncio.gather(*r_tasks, return_exceptions=True)
                    r_cands = [
                        _apply_fidelity_det(score_candidate_det(orig_source, rw, max_lr=prof.max_lr, max_chars=max_chars), fidelity)
                        for batch in r_batches
                        if isinstance(batch, list)
                        for rw in batch
                        if rw and rw.strip()
                    ]
                    if r_cands:
                        rm_r = await STATE.rm.score_texts([c["text"] for c in r_cands])
                        for c, p_rm in zip(r_cands, rm_r):
                            c["rm_prob"] = p_rm
                            c["round"] = 99
                            c["adapter_used"] = rescue_adapter
                        if STATE.nli.enabled:
                            nli_r = await STATE.nli.score_candidates(orig_source, [c["text"] for c in r_cands])
                            for c, nr in zip(r_cands, nli_r):
                                c.update(nr)
                        all_cands.extend(r_cands)
                        safe_pool = [c for c in r_cands if _is_safe_fallback(c) and float(c.get("nli_contra", 0.0)) < (0.55 if is_high_stakes else 0.70)]
                        if safe_pool:
                            rescue_used = True
                except Exception as exc:
                    LOG.warning("Faithful low-temp rescue wave failed: %s", exc)

            if safe_pool:
                safe_ranked = sorted(
                    safe_pool,
                    key=lambda x: (
                        not x.get("closed", True),
                        not x.get("persona_ok", True),
                        not x.get("pov_ok", True),
                        not x.get("nli_ok", True),
                        not x["det_ok"],
                        x.get("len_ratio", 1.0) < 0.68,
                        -x.get("num_recall", 1.0),
                        -x.get("entity_recall", 1.0),
                        x.get("extra_entities", 0) > 2,
                        0 if (prof.prefer_low_o4 and x["o4"] <= 0.12) else 1,
                        -x["rm_prob"],
                        x["o4"],
                    ),
                )
                pick = safe_ranked[0]
                if pick.get("text") and not pick.get("closed", True):
                    m_end = list(re.finditer(r'[.!?]["\')\]]*(?=\s|$)', pick["text"]))
                    if m_end and m_end[-1].end() >= int(len(pick["text"]) * 0.65):
                        pick["text"] = pick["text"][: m_end[-1].end()].strip()
                        pick["words"] = len(pick["text"].split())
            else:
                # Never return untouched orig_source when non-empty rewrites exist: pick the cleanest,
                # highest-fidelity candidate ranked strictly by safety invariants first!
                valid_cands = [c for c in all_cands if c.get("text") and c.get("words", 0) >= max(5, int(len(orig_source.split()) * 0.35))]
                if valid_cands:
                    fallback_ranked = sorted(
                        valid_cands,
                        key=lambda x: (
                            (x.get("llm_verify") or {}).get("faithful") is False,
                            x.get("extra_url", False),
                            x.get("extra_cite", False),
                            x.get("leaked_sig", False),
                            not x.get("social_tags_ok", True),
                            not x.get("polarity_ok", True),
                            not x.get("latex_ok", True),
                            -round(x.get("latex_recall", 1.0), 2),
                            not x.get("pov_ok", True),
                            not x.get("persona_ok", True),
                            not x.get("closed", True),
                            x.get("num_recall", 1.0) < 0.90,
                            x.get("extra_nums", 0) > 0,
                            x.get("extra_proper_nouns", 0) > 0,
                            x.get("len_ratio", 1.0) > (1.55 if len(orig_source.split()) <= 35 else 1.75),
                            x.get("extra_entities", 0) > 2,
                            float(x.get("nli_contra", 0.0)) >= 0.42,
                            float(x.get("nli_rev_contra", 0.0)) >= 0.48,
                            -(x.get("num_recall", 1.0) - 0.25 * x.get("extra_nums", 0)),
                            -x.get("entity_recall", 1.0),
                            not bool((x.get("llm_verify") or {}).get("faithful", False)),
                            x.get("o4", 1.0) > 0.14,
                            -x["rm_prob"],
                            x["o4"],
                        ),
                    )
                    pick = fallback_ranked[0]
                    if pick.get("text") and not pick.get("closed", True):
                        m_end = list(re.finditer(r'[.!?]["\')\]]*(?=\s|$)', pick["text"]))
                        if m_end and m_end[-1].end() >= int(len(pick["text"]) * 0.65):
                            pick["text"] = pick["text"][: m_end[-1].end()].strip()
                            pick["words"] = len(pick["text"].split())
                else:
                    pick = {
                        "text": orig_source,
                        "words": len(orig_source.split()),
                        "len_ratio": 1.0,
                        "o4": 1.0,
                        "rm_prob": 0.0,
                        "det_ok": False,
                        "adapter_used": decision.primary_adapter,
                    }
            if do_verify and not DISABLE_VERIFIER and "llm_verify" not in pick and pick.get("text"):
                pick["llm_verify"] = await _vllm_verify_one(orig_source, pick["text"], fast=fast_ver, fidelity=fidelity)
            if do_verify and not DISABLE_VERIFIER and pick.get("text") and (
                not (pick.get("llm_verify") or {}).get("faithful", True)
                or float(pick.get("num_recall", 1.0)) < 0.95
                or int(pick.get("extra_nums", 0)) > 0
                or int(pick.get("extra_proper_nouns", 0)) > 0
                or not pick.get("nli_ok", True)
            ):
                sp = await _surgical_fact_patch(orig_source, pick["text"], pick["llm_verify"], float(pick.get("o4", 0.0)), float(pick.get("rm_prob", 0.5)))
                if sp is not None:
                    p_txt, p_ver = sp
                    p_det = _apply_fidelity_det(score_candidate_det(orig_source, p_txt, max_lr=prof.max_lr, max_chars=max_chars), fidelity)
                    p_rm = (await STATE.rm.score_texts([p_txt]))[0]
                    if p_rm >= max(0.65, float(pick.get("rm_prob", 0.5)) - 0.15):
                        pick.update(p_det)
                        pick["rm_prob"] = p_rm
                        pick["llm_verify"] = p_ver
        if pick.get("text") and "`" in orig_source:
            pick["text"] = _restore_inline_backticks(pick["text"], orig_source)
            pick["words"] = len(pick["text"].split())
        pick["failover_used"] = failover_used
        pick["rescue_used"] = rescue_used
        pick.setdefault("adapter_used", decision.primary_adapter)
        return pick, top_for_verify, decision


async def _rewrite_chunk_with_hops(
    orig_source: str,
    mode: str,
    tier: str,
    deorder_override: bool | None,
    do_verify: bool,
    is_caption: bool = False,
    in_structured_doc: bool = False,
    doc_chunks: int = 1,
    preserve_order: bool = False,
    author: str = "",
    style_ref: str = "",
    fidelity: str = "strict",
    outer_hops: int = 1,
    max_chars: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], RouteDecision]:
    """Run 1 or 2 outer hops; Hop 2 seeds from Hop 1 while staying 100% anchored to orig_source."""
    # Note: Do NOT replace inline LaTeX with opaque MATH1..MATH15 tokens (models drop unseen placeholders);
    # keep math readable and enforce strict eq-ref blocking & exact routing to academic instead.
    eff_source = orig_source
    math_map: dict[str, str] = {}

    def _restore_pick(p: dict[str, Any]) -> dict[str, Any]:
        return p

    pick1, vpool1, dec1 = await _rewrite_chunk(
        eff_source, mode, tier, deorder_override, do_verify,
        is_caption=is_caption, in_structured_doc=in_structured_doc, doc_chunks=doc_chunks,
        preserve_order=preserve_order, author=author, style_ref=style_ref, fidelity=fidelity,
        max_chars=max_chars,
    )
    if pick1.get("adapter_used") == "verbatim" or not pick1.get("text"):
        return _restore_pick(pick1), vpool1, dec1

    # Smart Auto-2nd-Hop Rescue: never stack on top of Stage 3 Rescue (caps latency at <=2-3 waves!)
    rm1_pre = float(pick1.get("rm_prob", 0.0))
    o4_1_pre = float(pick1.get("o4", 1.0))
    auto_hop2 = (
        tier != "fast"
        and (not pick1.get("rescue_used", False))
        and (
            (doc_chunks <= 2 and (not pick1.get("det_ok") or rm1_pre < 0.72 or o4_1_pre > 0.09))
            or (doc_chunks >= 3 and rm1_pre < 0.45)
        )
    )
    if outer_hops < 2 and not auto_hop2:
        return _restore_pick(pick1), vpool1, dec1

    # On unstructured plain prose (e.g. single-paragraph paper abstract), allow sentence deordering on Hop 2
    # to break 1-to-1 AI discourse structure while staying 100% anchored to orig_source numbers & facts.
    # For automatic rescue (user didn't ask for explicit 2-hop), run 1 crisp fast wave (~22s) instead of 2 full rounds!
    hop2_preserve_order = preserve_order and (in_structured_doc or has_ordered_structure(eff_source))
    hop2_tier = "fast" if (auto_hop2 and outer_hops < 2) else tier
    pick2, vpool2, dec2 = await _rewrite_chunk(
        eff_source, mode, hop2_tier, deorder_override, do_verify,
        is_caption=is_caption, in_structured_doc=in_structured_doc, doc_chunks=doc_chunks,
        preserve_order=hop2_preserve_order, author=author, style_ref=style_ref, fidelity=fidelity,
        seed_override=pick1["text"], max_chars=max_chars,
    )
    eff_verify = do_verify and (not DISABLE_VERIFIER) and (fidelity != "creative")

    def _valid_key(p: dict[str, Any]) -> tuple[int, int]:
        d_ok = 1 if p.get("det_ok") else 0
        f_ok = (1 if (p.get("llm_verify") or {}).get("faithful") is True else 0) if eff_verify else 1
        return (d_ok and f_ok, d_ok + f_ok)

    v1, v2 = _valid_key(pick1), _valid_key(pick2)
    # Zero-regression guard: only adopt Hop 2 if it preserves or improves validity
    # and improves RM (or stays strong without collapsing).
    if v2 > v1:
        return _restore_pick(pick2), vpool2 + vpool1, dec2
    if v2 == v1:
        if float(pick2.get("latex_recall", 1.0)) + 0.05 < float(pick1.get("latex_recall", 1.0)):
            return _restore_pick(pick1), vpool1 + vpool2, dec1
        rm1 = float(pick1.get("rm_prob", 0.0))
        rm2 = float(pick2.get("rm_prob", 0.0))
        if auto_hop2 and outer_hops < 2:
            if rm2 >= rm1 + 0.03 or (rm2 >= rm1 - 0.02 and float(pick2.get("o4", 1.0)) < float(pick1.get("o4", 1.0)) - 0.02):
                return _restore_pick(pick2), vpool2 + vpool1, dec2
        elif not (rm1 >= 0.92 and rm2 + 0.08 < rm1):
            return _restore_pick(pick2), vpool2 + vpool1, dec2
    return _restore_pick(pick1), vpool1 + vpool2, dec1


def _build_chunk_metric(pick: dict[str, Any], decision: RouteDecision, do_verify: bool) -> ChunkMetrics:
    lv = pick.get("llm_verify") or {}
    issues: list[str] = []
    for k_lbl, key in (("hallucination", "hallucinations"), ("contradiction", "contradictions"), ("omission", "omissions")):
        for msg in lv.get(key) or []:
            issues.append(f"{k_lbl}: {msg}")
    return ChunkMetrics(
        profile=decision.primary_profile.name,
        route_branch=decision.branch,
        adapter_used=str(pick.get("adapter_used") or decision.primary_adapter),
        failover_used=bool(pick.get("failover_used", False)),
        route_reasons=decision.reasons,
        words=int(pick.get("words", 0)),
        len_ratio=float(pick.get("len_ratio", 1.0)),
        o4=float(pick.get("o4", 1.0)),
        rm_prob=float(pick.get("rm_prob", 0.0)),
        det_ok=bool(pick.get("det_ok", False)),
        faithful=lv.get("faithful") if do_verify else None,
        verify_issues=issues[:6],
    )


async def _disable_llama_loras() -> None:
    """Temporarily set all LoRA adapters off (~2ms) so base Mistral-Nemo-12B can self-classify cleanly."""
    if BACKEND_STYLE not in ("llama_cpp", "mlx") or MOCK_BACKENDS or STATE.http is None:
        return
    if STATE.active_lora_id == -1:
        return
    root = GEN_VLLM_URL[:-3] if GEN_VLLM_URL.endswith("/v1") else GEN_VLLM_URL.rstrip("/")
    try:
        r = await STATE.http.post(f"{root}/lora-adapters", json=[], timeout=15.0)
        r.raise_for_status()
        STATE.active_lora_id = -1
        STATE.active_lora_scale = 0.0
    except Exception as exc:
        LOG.warning("Failed clearing LoRA adapters for base self-routing on %s: %s", root, exc)


async def _apply_llama_lora(
    author_name: str,
    scale: float = 1.0,
    target_id_override: int | None = None,
) -> None:
    """Switch active single-author LoRA adapter (and optional scale) on llama-server/mlx via POST /lora-adapters."""
    if BACKEND_STYLE not in ("llama_cpp", "mlx") or MOCK_BACKENDS:
        return
    target_id = target_id_override if target_id_override is not None else LORA_ADAPTER_MAP.get(author_name)
    if target_id is None:
        return
    if STATE.active_lora_id == target_id and STATE.active_lora_scale == scale:
        return
    assert STATE.http is not None
    payload = [{"id": int(target_id), "scale": float(scale)}]
    urls = [GEN_VLLM_URL] + ([SHORT_GEN_URL] if SHORT_GEN_URL else [])
    for u in urls:
        root = u[:-3] if u.endswith("/v1") else u.rstrip("/")
        try:
            r = await STATE.http.post(f"{root}/lora-adapters", json=payload, timeout=60.0)
            r.raise_for_status()
        except Exception as exc:
            LOG.warning("Failed switching LoRA adapter id=%d (%s) on %s: %r", target_id, author_name, root, exc)
            return
    STATE.active_lora_id = int(target_id)
    STATE.active_lora_scale = float(scale)
    LOG.info("Switched active single-author LoRA -> %s (id=%d, scale=%.2f)", author_name, target_id, scale)


async def _handle_rewrite(req: RewriteRequest) -> RewriteResponse:
    t0 = time.monotonic()
    async with STATE.req_sem:
        STATE.in_flight += 1
        try:
            structured = bool(req.preserve_markdown and is_structured_markdown(req.text))
            poetry_doc = (not structured) and is_poetry_text(req.text)
            latex_doc = is_latex_document(req.text)
            doc_author = ""
            doc_type = ""
            doc_style_ref = ""
            route_reason: str | None = None
            eff_fidelity = req.fidelity
            eff_preserve_order = bool(req.preserve_order) if req.preserve_order is not None else False

            # Resolve explicit adapter/author override from the request (supports name OR numeric ID!)
            explicit_adapter_id: int | None = None
            explicit_author_name: str | None = req.author
            if req.adapter is not None:
                if isinstance(req.adapter, int) or (isinstance(req.adapter, str) and req.adapter.strip().isdigit()):
                    explicit_adapter_id = int(req.adapter)
                    id_to_name = {v: k for k, v in LORA_ADAPTER_MAP.items()}
                    explicit_author_name = id_to_name.get(explicit_adapter_id, f"adapter_{explicit_adapter_id}")
                else:
                    name_clean = str(req.adapter).strip()
                    explicit_author_name = name_clean
                    if name_clean in LORA_ADAPTER_MAP:
                        explicit_adapter_id = int(LORA_ADAPTER_MAP[name_clean])

            need_router = bool(LORA_ADAPTER_MAP or AUTHOR_TAG_MODE or req.fidelity == "auto" or req.preserve_order is None or explicit_adapter_id is not None)

            metrics: list[ChunkMetrics] = []
            all_verified: list[dict[str, Any]] = []

            async def _execute_rewrite() -> str:
                nonlocal doc_author, doc_type, doc_style_ref, route_reason, eff_fidelity, eff_preserve_order
                if need_router:
                    if explicit_adapter_id is not None and req.fidelity != "auto" and req.preserve_order is not None:
                        doc_author = explicit_author_name or f"adapter_{explicit_adapter_id}"
                        route_reason = f"Explicit adapter override (id={explicit_adapter_id}, scale={req.adapter_scale}) [client]"
                    else:
                        # Auto-route among primary single-author genres (keep *_dpo / legacy aliases opt-in unless explicitly requested)
                        primary_keys = {k for k in LORA_ADAPTER_MAP.keys() if not k.endswith("_dpo") and k != "slack_universal"}
                        allowed_authors = (
                            (primary_keys or set(LORA_ADAPTER_MAP.keys()))
                            if LORA_ADAPTER_MAP
                            else (set(_AUTHOR_STYLE_BANK.keys()) if _AUTHOR_STYLE_BANK else None)
                        )
                        dec_auth = await analyze_document_author(
                            req.text,
                            http_client=(None if MOCK_BACKENDS else STATE.http),
                            ver_url=("" if DISABLE_VERIFIER else VER_VLLM_URL),
                            ver_model=("" if DISABLE_VERIFIER else VER_MODEL),
                            gen_url=(GEN_VLLM_URL if (BACKEND_STYLE in ("llama_cpp", "mlx") and not MOCK_BACKENDS) else ""),
                            before_base_call=(_disable_llama_loras if LORA_ADAPTER_MAP else None),
                            allowed=allowed_authors,
                            override=(None if explicit_adapter_id is not None else explicit_author_name),
                        )
                        doc_author = explicit_author_name if explicit_adapter_id is not None else dec_auth.author
                        doc_type = dec_auth.doc_type
                        route_reason = (
                            f"Explicit adapter override (id={explicit_adapter_id}, scale={req.adapter_scale}) [client]"
                            if explicit_adapter_id is not None
                            else f"{dec_auth.reason} [{dec_auth.method}]"
                        )
                        if req.fidelity == "auto":
                            eff_fidelity = dec_auth.fidelity
                        if req.preserve_order is None:
                            # Allow sentence deordering on short/medium plain prose without structured steps/Markdown/LaTeX
                            eff_preserve_order = bool(dec_auth.preserve_order) and (structured or has_ordered_structure(req.text) or len(req.text.split()) >= 180)
                    if AUTHOR_TAG_MODE:
                        doc_style_ref = _sample_author_style_ref(doc_author, uuid.uuid4().int & 0xFFFF)
                    LOG.info(
                        "Document routed: type=%s author=%s adapter_id=%s scale=%.2f fidelity=%s preserve_order=%s (%s)",
                        doc_type, doc_author, explicit_adapter_id, req.adapter_scale, eff_fidelity, eff_preserve_order, route_reason,
                    )
                if (LORA_ADAPTER_MAP and doc_author) or explicit_adapter_id is not None:
                    await _apply_llama_lora(doc_author, scale=req.adapter_scale, target_id_override=explicit_adapter_id)
                if structured:
                    blocks = parse_md_blocks(req.text)
                    units, metas = build_section_units(blocks, max_words=240)
                    block_texts: dict[int, str] = {}

                    async def _run_unit(u: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], RouteDecision]:
                        bids = u["block_ids"]
                        if u["kind"] == "skip_short":
                            orig = blocks[bids[0]]["text"]
                            dec = decide_chunk_route(orig, mode="auto", tier=req.tier, has_dual_adapters=_has_dual_adapters())
                            pick = {
                                "text": orig, "words": u["words"], "len_ratio": 1.0, "o4": 1.0, "rm_prob": 1.0,
                                "det_ok": True, "adapter_used": "verbatim", "failover_used": False,
                                "llm_verify": {"faithful": True, "hallucinations": [], "contradictions": [], "omissions": []},
                            }
                            return u, pick, [], dec
                        sub_plains = [metas[bi]["plain"] for bi in bids]
                        joined = "\n\n".join(sub_plains)
                        # Enforce 280-char Tweet Budget Guard on X thread slots (leaving room for "1/ " prefix!)
                        unit_max_chars = (280 - len(metas[bids[0]]["bullet_prefix"])) if u.get("is_tweet") else None
                        # Keep strict order for Markdown/LaTeX/LinkedIn/X threads, but allow bookend-safe
                        # sentence deordering inside email body prose (envelope lines stay locked verbatim!)
                        unit_preserve_order = not (doc_type == "email" and not has_ordered_structure(joined))
                        # Dense single-paragraph splitter: if ONE paragraph (e.g. a 244w, 17-number LaTeX Abstract)
                        # has >=165 words and >=10 numbers, split cleanly at the midpoint sentence boundary into
                        # two ~120w halves and rejoin with a space so the 12B adapter keeps every exact metric!
                        dense_halves: list[str] | None = None
                        if len(bids) == 1 and not u.get("is_tweet") and len(joined.split()) >= 165 and len(re.findall(r"(?<![A-Za-z0-9,])\d+(?:,\d{3})*(?:\.\d+)?%?", re.sub(r"(?<=\d)\{,\}(?=\d)", ",", joined))) >= 10:
                            sents_d = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\\(\"])", re.sub(r"\s+", " ", joined.strip())) if s.strip()]
                            if len(sents_d) >= 4:
                                target_w = len(joined.split()) / 2.0
                                acc_w = 0
                                split_i = len(sents_d) // 2
                                best_diff = 1e9
                                for si in range(1, len(sents_d)):
                                    acc_w += len(sents_d[si - 1].split())
                                    diff = abs(acc_w - target_w)
                                    if diff < best_diff:
                                        best_diff = diff
                                        split_i = si
                                h1, h2 = " ".join(sents_d[:split_i]), " ".join(sents_d[split_i:])
                                if len(h1.split()) >= 55 and len(h2.split()) >= 55:
                                    dense_halves = [h1, h2]
                        if dense_halves is not None:
                            h_res = [
                                await _rewrite_chunk_with_hops(
                                    h_txt, req.mode, req.tier, req.deorder_plain, req.verify,
                                    is_caption=u["is_caption"], in_structured_doc=(doc_type != "email"), doc_chunks=len(units) + 1,
                                    preserve_order=True, author=doc_author, style_ref=doc_style_ref, fidelity=eff_fidelity,
                                    outer_hops=req.outer_hops, max_chars=None,
                                )
                                for h_txt in dense_halves
                            ]
                            p1, vp1, dec1 = h_res[0]
                            p2, vp2, _ = h_res[1]
                            comb_txt = (p1["text"].strip() + " " + p2["text"].strip()).strip()
                            pick = {
                                "text": comb_txt,
                                "words": len(comb_txt.split()),
                                "len_ratio": round(len(comb_txt.split()) / max(1, len(joined.split())), 2),
                                "o4": round((p1.get("o4", 0.0) + p2.get("o4", 0.0)) / 2.0, 3),
                                "rm_prob": round((p1.get("rm_prob", 0.0) + p2.get("rm_prob", 0.0)) / 2.0, 4),
                                "det_ok": bool(p1.get("det_ok") and p2.get("det_ok")),
                                "adapter_used": p1.get("adapter_used", doc_author),
                                "failover_used": bool(p1.get("failover_used") or p2.get("failover_used")),
                                "llm_verify": p1.get("llm_verify"),
                            }
                            return u, pick, vp1 + vp2, dec1
                        pick, vpool, dec = await _rewrite_chunk_with_hops(
                            joined, req.mode, req.tier, req.deorder_plain, req.verify,
                            is_caption=u["is_caption"], in_structured_doc=(doc_type != "email"), doc_chunks=len(units),
                            preserve_order=unit_preserve_order, author=doc_author, style_ref=doc_style_ref, fidelity=eff_fidelity,
                            outer_hops=req.outer_hops, max_chars=unit_max_chars,
                        )
                        return u, pick, vpool, dec

                    unit_results = await asyncio.gather(*(_run_unit(u) for u in units))
                    for u, pick, vpool, dec in unit_results:
                        bids = u["block_ids"]
                        if u["kind"] == "skip_short":
                            block_texts[bids[0]] = blocks[bids[0]]["text"]
                        else:
                            sub_plains = [metas[bi]["plain"] for bi in bids]
                            aligned = align_rewrite_to_subblocks(pick["text"], sub_plains)
                            for k_i, bi in enumerate(bids):
                                block_texts[bi] = format_subblock(aligned[k_i], metas[bi], is_latex_doc=latex_doc)
                        metrics.append(_build_chunk_metric(pick, dec, req.verify))
                        if req.return_candidates:
                            all_verified.extend(vpool)
                    return assemble_markdown(blocks, block_texts).strip()
                elif poetry_doc:
                    # Preserve stanzaic poetry line breaks untouched until dedicated poetry adapter is active
                    stanzas = [s.strip() for s in re.split(r"\n\s*\n", req.text.strip()) if s.strip()]
                    for st in stanzas:
                        dec = decide_chunk_route(st, mode="auto", tier=req.tier, has_dual_adapters=_has_dual_adapters())
                        pick = {
                            "text": st, "words": len(st.split()), "len_ratio": 1.0, "o4": 1.0, "rm_prob": 1.0,
                            "det_ok": True, "adapter_used": "verbatim", "failover_used": False,
                            "llm_verify": {"faithful": True, "hallucinations": [], "contradictions": [], "omissions": []},
                        }
                        metrics.append(_build_chunk_metric(pick, dec, req.verify))
                    return "\n\n".join(stanzas)
                else:
                    chunks = split_into_chunks(req.text, max_words=320)
                    results = await asyncio.gather(
                        *(
                            _rewrite_chunk_with_hops(
                                ch, req.mode, req.tier, req.deorder_plain, req.verify,
                                doc_chunks=len(chunks), preserve_order=eff_preserve_order,
                                author=doc_author, style_ref=doc_style_ref, fidelity=eff_fidelity,
                                outer_hops=req.outer_hops,
                                max_chars=(280 if (doc_type == "twitter" and len(ch.strip()) <= 280) else None),
                            )
                            for ch in chunks
                        )
                    )
                    out_texts: list[str] = []
                    for ch_src, (pick, verified_pool, dec) in zip(chunks, results):
                        out_txt = _sanitize_latex_prose(pick["text"], orig_text=ch_src) if latex_doc else pick["text"]
                        out_texts.append(out_txt)
                        metrics.append(_build_chunk_metric(pick, dec, req.verify))
                        if req.return_candidates:
                            all_verified.extend(verified_pool)
                    return "\n\n".join(out_texts).strip()

            if LORA_ADAPTER_MAP or BACKEND_STYLE in ("llama_cpp", "mlx"):
                async with STATE.lora_lock:
                    out_joined = await _execute_rewrite()
            else:
                out_joined = await _execute_rewrite()

            email_subject: str | None = None
            m_subj = re.match(r"^\s*Subject:\s*([^\n]+)\n+(.*)$", out_joined, flags=re.I | re.S)
            if m_subj:
                raw_subj = m_subj.group(1).strip()
                # Humanize AI-style subject lines: drop verbose AI em-dash/colon taglines
                # ("Checkout API timeouts — root cause identified" -> "Checkout API timeouts")
                clean_subj = re.sub(
                    r"\s*(?:—|–|\s-\s)\s*(?:root cause identified|quick update|follow[- ]?up|action required|next steps|summary|update|friday deadline|monday deadline|urgent)\s*$",
                    "",
                    raw_subj,
                    flags=re.I,
                ).strip()
                clean_subj = re.sub(r"\s*[—–]\s*", " - ", clean_subj).strip(" -")
                email_subject = clean_subj or raw_subj
                out_joined = m_subj.group(2).strip()

            if req.typography != "ascii":
                out_joined = apply_typography(out_joined, req.typography)

            lat = int((time.monotonic() - t0) * 1000)
            STATE.total_completed += 1
            STATE.latencies_ms.append(lat)
            if len(STATE.latencies_ms) > 1000:
                STATE.latencies_ms = STATE.latencies_ms[-1000:]
            route_summary = (
                f"markdown:{metrics[0].route_branch}" if (structured and metrics)
                else (metrics[0].route_branch if metrics else req.mode)
            )
            avg_rm = round(sum(m.rm_prob for m in metrics) / len(metrics), 4) if metrics else None
            avg_o4 = round(sum(m.o4 for m in metrics) / len(metrics), 4) if metrics else None
            all_det_ok = all(m.det_ok for m in metrics) if metrics else None
            all_faithful = all(m.faithful is True for m in metrics) if req.verify else None
            now_ts = time.time()
            STATE.recent.appendleft(
                {
                    "ts": now_ts,
                    "profile": route_summary,
                    "adapter": metrics[0].adapter_used if metrics else "",
                    "failover": any(m.failover_used for m in metrics),
                    "tier": req.tier,
                    "chunks": len(metrics),
                    "in_words": len(req.text.split()),
                    "out_words": len(out_joined.split()),
                    "latency_ms": lat,
                    "rm_prob": avg_rm,
                    "o4": avg_o4,
                    "faithful": all_faithful,
                    "error": None,
                }
            )
            return RewriteResponse(
                text=out_joined,
                latency_ms=lat,
                structured_markdown=structured,
                doc_type=(doc_type or None),
                author_used=(doc_author or None),
                fidelity_used=eff_fidelity,
                route_reason=route_reason,
                email_subject=email_subject,
                typography_used=req.typography,
                chunks=metrics,
                candidates=all_verified if req.return_candidates else None,
            )
        except Exception as exc:
            STATE.total_errors += 1
            now_err = time.time()
            lat_err = int((time.monotonic() - t0) * 1000)
            STATE.recent.appendleft(
                {
                    "ts": now_err,
                    "profile": req.mode,
                    "tier": req.tier,
                    "chunks": 0,
                    "in_words": len(req.text.split()),
                    "out_words": 0,
                    "latency_ms": lat_err,
                    "rm_prob": None,
                    "o4": None,
                    "faithful": False,
                    "error": str(exc)[:120],
                }
            )
            raise
        finally:
            STATE.in_flight -= 1


@app.post("/v1/rewrite", response_model=RewriteResponse)
async def rewrite_endpoint(req: RewriteRequest) -> RewriteResponse:
    return await _handle_rewrite(req)


class AdapterConfigRequest(BaseModel):
    lora_map: dict[str, int] | None = None
    active_adapter: str | int | None = None
    scale: float = Field(1.0, ge=0.0, le=2.0)


@app.get("/v1/adapters")
async def list_adapters() -> dict[str, Any]:
    """Inspect all loaded LoRA adapters and the current name -> ID routing map."""
    loaded: list[dict[str, Any]] = []
    if BACKEND_STYLE in ("llama_cpp", "mlx") and not MOCK_BACKENDS and STATE.http is not None:
        root = GEN_VLLM_URL[:-3] if GEN_VLLM_URL.endswith("/v1") else GEN_VLLM_URL.rstrip("/")
        try:
            r = await STATE.http.get(f"{root}/lora-adapters", timeout=5.0)
            if r.status_code == 200:
                loaded = r.json()
        except Exception as exc:
            LOG.warning("Failed listing llama-server adapters: %s", exc)
    return {
        "lora_map": LORA_ADAPTER_MAP,
        "active_id": STATE.active_lora_id,
        "active_scale": STATE.active_lora_scale,
        "loaded": loaded,
    }


@app.post("/v1/adapters")
async def configure_adapters(cfg: AdapterConfigRequest) -> dict[str, Any]:
    """Update the name -> ID adapter map and/or switch active adapter/scale at runtime via curl."""
    async with STATE.lora_lock:
        if cfg.lora_map is not None:
            LORA_ADAPTER_MAP.clear()
            LORA_ADAPTER_MAP.update({str(k): int(v) for k, v in cfg.lora_map.items()})
        if cfg.active_adapter is not None:
            if isinstance(cfg.active_adapter, int) or str(cfg.active_adapter).strip().isdigit():
                tid = int(cfg.active_adapter)
                name = next((k for k, v in LORA_ADAPTER_MAP.items() if v == tid), f"adapter_{tid}")
                await _apply_llama_lora(name, scale=cfg.scale, target_id_override=tid)
            else:
                name = str(cfg.active_adapter).strip()
                if name not in LORA_ADAPTER_MAP:
                    raise HTTPException(status_code=400, detail=f"Unknown adapter '{name}'. Known: {list(LORA_ADAPTER_MAP.keys())}")
                await _apply_llama_lora(name, scale=cfg.scale)
    return await list_adapters()


@app.post("/v1/rewrite/batch", response_model=BatchRewriteResponse)
async def batch_rewrite_endpoint(req: BatchRewriteRequest) -> BatchRewriteResponse:
    t0 = time.monotonic()
    res = await asyncio.gather(*(_handle_rewrite(item) for item in req.items))
    return BatchRewriteResponse(results=list(res), total_latency_ms=int((time.monotonic() - t0) * 1000))


async def _run_job(job_id: str, req: RewriteRequest) -> None:
    job = STATE.jobs[job_id]
    job.status = "running"
    try:
        job.result = await _handle_rewrite(req)
        job.status = "done"
    except Exception as exc:
        job.status = "error"
        job.error = str(exc)
    finally:
        job.finished_at = time.time()


@app.post("/v1/jobs", response_model=JobStatus)
async def submit_job(req: RewriteRequest) -> JobStatus:
    job_id = uuid.uuid4().hex[:16]
    job = JobStatus(job_id=job_id, status="queued", created_at=time.time())
    if len(STATE.jobs) >= 200:
        done_ids = sorted(
            (k for k, v in STATE.jobs.items() if v.status in ("done", "error")),
            key=lambda k: STATE.jobs[k].created_at,
        )
        for old_id in done_ids[: max(1, len(STATE.jobs) - 150)]:
            STATE.jobs.pop(old_id, None)
    STATE.jobs[job_id] = job
    asyncio.create_task(_run_job(job_id, req))
    return job


@app.get("/v1/jobs/{job_id}", response_model=JobStatus)
async def get_job(job_id: str) -> JobStatus:
    job = STATE.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


DASHBOARD_HTML = Path(__file__).parent / "static" / "dashboard.html"


async def _probe_backend(base_v1_url: str) -> dict[str, Any]:
    if MOCK_BACKENDS:
        return {"ok": True, "busy": 0, "total": None}
    assert STATE.http is not None
    root = base_v1_url[:-3] if base_v1_url.endswith("/v1") else base_v1_url.rstrip("/")
    try:
        if BACKEND_STYLE == "llama_cpp":
            r = await STATE.http.get(f"{root}/slots", timeout=2.0)
            if r.status_code == 200:
                slots = r.json()
                busy = sum(1 for s in slots if s.get("is_processing"))
                return {"ok": True, "busy": busy, "total": len(slots)}
        r = await STATE.http.get(f"{root}/health", timeout=2.0)
        return {"ok": r.status_code == 200, "busy": 0, "total": None}
    except Exception:
        return {"ok": False, "busy": 0, "total": None}


@app.get("/", response_class=HTMLResponse)
async def dashboard_home() -> HTMLResponse:
    if not DASHBOARD_HTML.exists():
        return HTMLResponse("<h1>Cotty API</h1><p>Dashboard HTML not found.</p>", status_code=200)
    return HTMLResponse(DASHBOARD_HTML.read_text(encoding="utf-8"))


@app.post("/v1/route")
async def preview_route(req: RewriteRequest, use_model: bool = False) -> dict[str, Any]:
    """Dry-run of the document-type + chunk router (instant heuristic by default, or live 12B model_router with ?use_model=true)."""
    structured = bool(req.preserve_markdown and is_structured_markdown(req.text))
    has_dual = _has_dual_adapters()
    primary_keys = {k for k in LORA_ADAPTER_MAP.keys() if not k.endswith("_dpo") and k != "slack_universal"}
    allowed_authors = (primary_keys or set(LORA_ADAPTER_MAP.keys())) if LORA_ADAPTER_MAP else None
    if use_model and not MOCK_BACKENDS:
        async with STATE.lora_lock:
            auth_dec = await analyze_document_author(
                req.text,
                http_client=STATE.http,
                ver_url=("" if DISABLE_VERIFIER else VER_VLLM_URL),
                ver_model=("" if DISABLE_VERIFIER else VER_MODEL),
                gen_url=(GEN_VLLM_URL if BACKEND_STYLE in ("llama_cpp", "mlx") else ""),
                before_base_call=(_disable_llama_loras if LORA_ADAPTER_MAP else None),
                allowed=allowed_authors,
                override=req.author,
            )
    else:
        auth_dec = heuristic_pick_author(req.text, allowed=allowed_authors)

    units_out: list[dict[str, Any]] = []
    if structured:
        blocks = parse_md_blocks(req.text)
        units, metas = build_section_units(blocks, max_words=240)
        for u in units:
            bids = u["block_ids"]
            joined = "\n\n".join(metas[bi]["plain"] for bi in bids) if u["kind"] != "skip_short" else blocks[bids[0]]["text"]
            dec = decide_chunk_route(
                joined, mode=req.mode, tier=req.tier,
                is_caption=u["is_caption"], in_structured_doc=True, has_dual_adapters=has_dual,
            )
            units_out.append({"kind": u["kind"], "blocks": len(bids), **dec.summary()})
    else:
        for ch in split_into_chunks(req.text, max_words=320):
            dec = decide_chunk_route(ch, mode=req.mode, tier=req.tier, has_dual_adapters=has_dual)
            units_out.append({"kind": "prose", "blocks": 1, **dec.summary()})
    return {
        "structured_markdown": structured,
        "has_dual_adapters": has_dual,
        "doc_type": auth_dec.doc_type,
        "author_suggested": auth_dec.author,
        "route_method": auth_dec.method,
        "route_reason": auth_dec.reason,
        "fidelity_suggested": auth_dec.fidelity,
        "units": units_out,
    }


@app.get("/v1/dashboard/state")
async def dashboard_state() -> dict[str, Any]:
    gen_st, short_st, ver_st = await asyncio.gather(
        _probe_backend(GEN_VLLM_URL),
        _probe_backend(SHORT_GEN_URL) if SHORT_GEN_URL else asyncio.sleep(0, result=None),
        _probe_backend(VER_VLLM_URL) if not DISABLE_VERIFIER else asyncio.sleep(0, result={"ok": False, "busy": 0, "total": None}),
    )
    m = await metrics()
    jobs_sorted = sorted(STATE.jobs.values(), key=lambda j: j.created_at, reverse=True)[:25]
    return {
        "status": "ok",
        "metrics": m,
        "config": {
            "backend_style": BACKEND_STYLE,
            "ver_model": VER_MODEL,
            "rm_device": RM_DEVICE,
            "disable_verifier": DISABLE_VERIFIER,
            "has_dual_adapters": _has_dual_adapters(),
            "max_concurrency": MAX_CONCURRENT_REQUESTS,
            "mock_backends": MOCK_BACKENDS,
        },
        "backends": {
            "generator": gen_st,
            "short_generator": short_st,
            "verifier": ver_st,
            "rm_loaded": (STATE.rm._model is not None or STATE.rm._mlx_rm is not None) or MOCK_BACKENDS,
        },
        "recent": list(STATE.recent),
        "jobs": [j.model_dump() for j in jobs_sorted],
    }




@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "in_flight": STATE.in_flight,
        "max_concurrency": MAX_CONCURRENT_REQUESTS,
        "mock_backends": MOCK_BACKENDS,
    }


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    lats = sorted(STATE.latencies_ms)
    def pct(p: float) -> int:
        return lats[min(len(lats) - 1, int(len(lats) * p))] if lats else 0
    return {
        "in_flight": STATE.in_flight,
        "total_completed": STATE.total_completed,
        "total_errors": STATE.total_errors,
        "active_jobs": sum(1 for j in STATE.jobs.values() if j.status in ("queued", "running")),
        "latency_p50_ms": pct(0.50),
        "latency_p95_ms": pct(0.95),
        "latency_p99_ms": pct(0.99),
    }
