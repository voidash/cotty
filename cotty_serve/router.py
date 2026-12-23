"""Automatic Decision Tree Router for Cotty.

Users never have to choose between adapters (v12_4_universal vs v11_dense) or modes
(short vs dense vs long vs markdown). Given any input chunk, `decide_chunk_route()`
extracts cheap deterministic linguistic/structural features and picks:
  1. Primary adapter + tuned Profile
  2. Secondary failover adapter + Profile (automatically triggered if primary fails
     faithfulness, det_ok, or ModernBERT human-ness threshold)
  3. Human-readable decision trace (branch name + reasons) for API & Studio UI visibility.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

from cotty_serve.core import (
    FIRST_PERSON_RE,
    GREETING_RE,
    IDENT_RE,
    NUM_RE,
    SENT_SPLIT_RE,
    Profile,
    extract_subject_entities,
)

CODE_OR_FLAG_RE = re.compile(r"`[^`]+`|--[a-zA-Z0-9_-]+|https?://\S+|\b[a-z]+_[a-z0-9_]+\b")


@dataclass
class TextFeatures:
    words: int
    sentences: int
    paragraphs: int
    num_count: int
    num_density: float
    id_count: int
    id_density: float
    entity_count: int
    entity_density: float
    has_greeting: bool
    first_person_singular: int
    has_code_or_flags: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "words": self.words,
            "sentences": self.sentences,
            "paragraphs": self.paragraphs,
            "num_count": self.num_count,
            "num_density": round(self.num_density, 4),
            "id_count": self.id_count,
            "id_density": round(self.id_density, 4),
            "entity_count": self.entity_count,
            "entity_density": round(self.entity_density, 4),
            "has_greeting": self.has_greeting,
            "first_person_singular": self.first_person_singular,
            "has_code_or_flags": self.has_code_or_flags,
        }


@dataclass
class RouteDecision:
    branch: str
    primary_adapter: str  # "universal" | "dense" | "verbatim"
    fallback_adapter: str | None  # "dense" | "universal" | None
    primary_profile: Profile
    fallback_profile: Profile | None
    features: TextFeatures
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "branch": self.branch,
            "primary_adapter": self.primary_adapter,
            "fallback_adapter": self.fallback_adapter,
            "reasons": self.reasons,
            "features": self.features.as_dict(),
        }


def extract_features(text: str) -> TextFeatures:
    s = text.strip()
    words = len(s.split())
    paras = [p for p in re.split(r"\n\s*\n", s) if p.strip()]
    sents: list[str] = []
    for p in paras:
        sents.extend([x for x in SENT_SPLIT_RE.split(p.strip()) if x.strip()])
    num_count = len(NUM_RE.findall(s))
    id_count = len(IDENT_RE.findall(s))
    ent_count = len(extract_subject_entities(s))
    return TextFeatures(
        words=words,
        sentences=max(1, len(sents)),
        paragraphs=max(1, len(paras)),
        num_count=num_count,
        num_density=num_count / max(1, words),
        id_count=id_count,
        id_density=id_count / max(1, words),
        entity_count=ent_count,
        entity_density=ent_count / max(1, words),
        has_greeting=bool(GREETING_RE.search(s)),
        first_person_singular=len(FIRST_PERSON_RE.findall(s)),
        has_code_or_flags=bool(CODE_OR_FLAG_RE.search(s)),
    )


def _tier_cfg(tier: str, doc_chunks: int = 1) -> dict[str, Any]:
    k_scale = max(1, int(os.getenv("HUMANIZER_GEN_K_SCALE", "1")))
    if doc_chunks >= 4:
        return {
            "fast": {"k_rounds": (2 * k_scale,), "vk": 2, "early_rm": 0.78},
            "balanced": {"k_rounds": (2 * k_scale, 2 * k_scale), "vk": 2, "early_rm": 0.82},
            "strict": {"k_rounds": (3 * k_scale, 2 * k_scale), "vk": 3, "early_rm": 0.88},
        }.get(tier, {"k_rounds": (2 * k_scale, 2 * k_scale), "vk": 2, "early_rm": 0.82})
    if doc_chunks >= 3:
        return {
            "fast": {"k_rounds": (3 * k_scale,), "vk": 2, "early_rm": 0.80},
            "balanced": {"k_rounds": (3 * k_scale, 2 * k_scale), "vk": 3, "early_rm": 0.86},
            "strict": {"k_rounds": (4 * k_scale, 3 * k_scale), "vk": 3, "early_rm": 0.90},
        }.get(tier, {"k_rounds": (3 * k_scale, 2 * k_scale), "vk": 3, "early_rm": 0.86})
    return {
        "fast": {"k_rounds": (4 * k_scale,), "vk": 2 * k_scale, "early_rm": 0.80},
        "balanced": {"k_rounds": (4 * k_scale, 4 * k_scale), "vk": 3 * k_scale, "early_rm": 0.90},
        "strict": {"k_rounds": (4 * k_scale, 4 * k_scale, 4 * k_scale), "vk": 4 * k_scale, "early_rm": 0.93},
    }.get(tier, {"k_rounds": (4 * k_scale, 4 * k_scale), "vk": 3 * k_scale, "early_rm": 0.90})


def _make_universal_profile(name: str, wc: int, tc: dict[str, Any], *, deorder: bool, dry: float, temp: float, max_lr: float, cap_tokens: int) -> Profile:
    # With dry_allowed_length=3, decimals/IDs (<=3 tokens) are protected while 4-gram copying
    # is broken cleanly. Moderate DRY (0.75) pairs cleanly with style_lora.
    eff_dry = float(os.getenv("HUMANIZER_UNIVERSAL_DRY", "0.75"))
    return Profile(
        name=name,
        adapter_name="universal",
        k_rounds=tc["k_rounds"],
        temp=min(temp, 0.82),
        top_p=0.92,
        rep_penalty=1.0,
        dry_multiplier=eff_dry,
        max_new=min(cap_tokens, max(40 if wc < 20 else (80 if wc < 40 else 130), int(wc * 1.95))),
        max_lr=max_lr,
        deorder_plain=deorder,
        prefer_low_o4=True,
        verify_top_k=tc["vk"],
        early_rm=tc["early_rm"],
    )


def _make_dense_profile(name: str, wc: int, tc: dict[str, Any], *, dry: float, temp: float, max_lr: float = 1.65, dense_boost: bool = False) -> Profile:
    k_rounds = tuple(max(k, 4) for k in tc["k_rounds"]) if dense_boost else tc["k_rounds"]
    # Respect HUMANIZER_DENSE_DRY / HUMANIZER_UNIVERSAL_DRY so dense technical & LaTeX chunks
    # never get blasted by aggressive DRY=0.96..1.06 that causes number/entity hallucinations!
    eff_dry = float(os.getenv("HUMANIZER_DENSE_DRY", os.getenv("HUMANIZER_UNIVERSAL_DRY", str(dry))))
    # Dense technical / LaTeX prose tokenizes ~1.8-2.2 tok/word (commands, equations, big integers),
    # so allow 2.35x words (capped 720) for dense_boost chunks to prevent mid-abstract truncation!
    tok_mult = 2.35 if dense_boost else 1.95
    return Profile(
        name=name,
        adapter_name="dense",
        k_rounds=k_rounds,
        temp=temp,
        top_p=0.95,
        rep_penalty=1.0,
        dry_multiplier=eff_dry,
        max_new=min(720, max(220, int(wc * tok_mult))),
        max_lr=max_lr,
        deorder_plain=False,
        prefer_low_o4=True,
        verify_top_k=tc["vk"],
        early_rm=tc["early_rm"],
    )


def decide_chunk_route(
    chunk: str,
    mode: str = "auto",
    tier: str = "balanced",
    is_caption: bool = False,
    in_structured_doc: bool = False,
    doc_chunks: int = 1,
    has_dual_adapters: bool = True,
) -> RouteDecision:
    """Explicit Decision Tree choosing primary + failover adapter and profile per chunk."""
    feat = extract_features(chunk)
    tc = _tier_cfg(tier, doc_chunks=doc_chunks)
    wc = feat.words
    is_entity_dense = (feat.entity_density >= 0.085) or (feat.entity_count >= 7 and wc <= 140)
    is_tech_dense = (feat.num_density >= 0.045) or (feat.id_density >= 0.055) or feat.has_code_or_flags or is_entity_dense

    # Leaf 0: Tiny lead-ins (<10 words, e.g. "NepTTS-Bench, 205 sentences:") -> keep verbatim across all modes
    if wc < 10:
        p = _make_universal_profile("tiny_verbatim", wc, tc, deorder=False, dry=0.0, temp=0.7, max_lr=1.5, cap_tokens=64)
        return RouteDecision(
            branch="tiny_verbatim",
            primary_adapter="verbatim",
            fallback_adapter=None,
            primary_profile=p,
            fallback_profile=None,
            features=feat,
            reasons=[f"wc={wc} < 10 -> keep verbatim to prevent short-fragment hallucination"],
        )

    # Explicit overrides (kept for backward API compatibility, still with safe auto-failover)
    if mode == "short":
        p = _make_universal_profile(
            "short_universal", wc, tc,
            deorder=(wc >= 35), dry=1.30 if wc <= 115 else 1.18, temp=0.92, max_lr=1.55 if wc < 45 else 1.65, cap_tokens=680,
        )
        fb = _make_dense_profile("dense_dense", wc, tc, dry=1.02, temp=0.86) if (has_dual_adapters and wc >= 110) else None
        return RouteDecision("explicit_short", "universal", "dense" if fb else None, p, fb, feat, ["mode='short'"])

    if mode == "long":
        p = _make_dense_profile("long_explainer", wc, tc, dry=1.06, temp=0.90)
        fb = _make_universal_profile("dense_universal", wc, tc, deorder=False, dry=1.12, temp=0.88, max_lr=1.65, cap_tokens=840) if has_dual_adapters else None
        return RouteDecision("explicit_long", "dense", "universal" if fb else None, p, fb, feat, ["mode='long'"])

    if mode == "dense":
        if wc < 110:
            p = _make_universal_profile("dense_universal", wc, tc, deorder=False, dry=1.12, temp=0.88, max_lr=1.50 if wc < 45 else 1.65, cap_tokens=680)
            fb = _make_dense_profile("dense_dense", wc, tc, dry=1.02, temp=0.86) if (has_dual_adapters and wc >= 85) else None
            return RouteDecision("explicit_dense_short", "universal", "dense" if fb else None, p, fb, feat, [f"mode='dense', wc={wc} < 110 -> universal primary"])
        p = _make_dense_profile("dense_dense", wc, tc, dry=1.02, temp=0.86)
        fb = _make_universal_profile("dense_universal", wc, tc, deorder=False, dry=1.10, temp=0.88, max_lr=1.65, cap_tokens=840) if has_dual_adapters else None
        return RouteDecision("explicit_dense_long", "dense", "universal" if fb else None, p, fb, feat, [f"mode='dense', wc={wc} >= 110 -> dense primary with universal failover"])

    # ================= AUTOMATIC DECISION TREE (mode == "auto") =================

    # Leaf 1: Short figure/table caption or 1-2 sentence micro-block (10..34 words)
    if is_caption or (wc <= 34 and feat.sentences <= 2 and not feat.has_greeting):
        p = _make_universal_profile("short_caption", wc, tc, deorder=False, dry=1.15, temp=0.88, max_lr=1.45, cap_tokens=140)
        return RouteDecision(
            branch="short_caption",
            primary_adapter="universal",
            fallback_adapter=None,  # dense is off-distribution below ~90w
            primary_profile=p,
            fallback_profile=None,
            features=feat,
            reasons=[f"wc={wc}, caption={is_caption} -> v12_4_universal tight caption profile (no dense expansion)"],
        )

    # Leaf 2: Short casual message / Slack / email (explicit greeting <=165w, OR plain <=120w non-doc non-dense)
    if (not in_structured_doc) and (
        (wc <= 165 and feat.has_greeting)
        or (wc <= 120 and not is_tech_dense)
        or (wc <= 165 and not is_tech_dense and feat.first_person_singular >= 1)
    ):
        p = _make_universal_profile(
            "short_universal", wc, tc,
            deorder=True, dry=1.32 if wc <= 110 else 1.20, temp=0.94, max_lr=1.65, cap_tokens=420,
        )
        fb = _make_dense_profile("long_explainer", wc, tc, dry=1.05, temp=0.88) if (has_dual_adapters and wc >= 100) else None
        return RouteDecision(
            branch="short_casual",
            primary_adapter="universal",
            fallback_adapter="dense" if fb else None,
            primary_profile=p,
            fallback_profile=fb,
            features=feat,
            reasons=[
                f"wc={wc}, greeting={feat.has_greeting}, fp={feat.first_person_singular}, num_density={feat.num_density:.3f}",
                "-> v12_4_universal short_casual (bookend-safe deordering)",
            ],
        )

    # Leaf 3: Short/medium prose section inside a structured document OR medium dense plain text
    dense_min_wc = 100 if in_structured_doc else 135
    if wc < dense_min_wc:
        branch_name = "doc_section_short" if in_structured_doc else "medium_dense_tech"
        p = _make_universal_profile(
            "dense_universal", wc, tc,
            deorder=False, dry=1.22, temp=0.90, max_lr=1.55 if wc < 60 else 1.65, cap_tokens=640,
        )
        fb = _make_dense_profile("dense_dense", wc, tc, dry=0.96, temp=0.86) if (has_dual_adapters and wc >= 85) else None
        return RouteDecision(
            branch=branch_name,
            primary_adapter="universal",
            fallback_adapter="dense" if fb else None,
            primary_profile=p,
            fallback_profile=fb,
            features=feat,
            reasons=[
                f"wc={wc} < {dense_min_wc}, structured_doc={in_structured_doc}, tech_dense={is_tech_dense}",
                "-> v12_4_universal dense (dry=1.22) + dense R2 failover if >=85w",
            ],
        )

    # Leaf 4: Long dense technical / benchmark / dense (>=100w in doc or >=135w plain)
    if is_tech_dense or in_structured_doc:
        p = _make_dense_profile(
            "dense_dense",
            wc,
            tc,
            dry=0.55 if is_entity_dense else 0.96,
            temp=0.82 if is_entity_dense else 0.86,
            dense_boost=(feat.num_count >= 5 or is_entity_dense),
        )
        if is_entity_dense:
            p.dry_multiplier = min(p.dry_multiplier, 0.55)
        fb = _make_universal_profile("dense_universal", wc, tc, deorder=False, dry=0.55 if is_entity_dense else 1.22, temp=0.82 if is_entity_dense else 0.90, max_lr=1.65, cap_tokens=760) if has_dual_adapters else None
        return RouteDecision(
            branch="doc_section_dense" if in_structured_doc else "long_dense_tech",
            primary_adapter="dense",
            fallback_adapter="universal" if fb else None,
            primary_profile=p,
            fallback_profile=fb,
            features=feat,
            reasons=[
                f"wc={wc} >= {dense_min_wc}, structured_doc={in_structured_doc}, tech_dense={is_tech_dense}",
                "-> v11_dense primary + v12_4_universal dense auto-failover",
            ],
        )

    # Leaf 5: Long narrative / academic / engineering explainer (>135w, low numeric density)
    p = _make_dense_profile("long_explainer", wc, tc, dry=1.06, temp=0.90)
    fb = _make_universal_profile("dense_universal", wc, tc, deorder=False, dry=1.12, temp=0.88, max_lr=1.65, cap_tokens=840) if has_dual_adapters else None
    return RouteDecision(
        branch="long_explainer",
        primary_adapter="dense",
        fallback_adapter="universal" if fb else None,
        primary_profile=p,
        fallback_profile=fb,
        features=feat,
        reasons=[
            f"wc={wc} > 135, tech_dense=False (num={feat.num_density:.3f})",
            "-> v11_dense long_explainer primary + v12_4_universal auto-failover",
        ],
    )
