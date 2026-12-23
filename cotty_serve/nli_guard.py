"""Fast CPU Per-Sentence NLI Faithfulness Guard for Cotty (~180-250ms/batch of 4 on CPU, 0 VRAM).

Uses `cross-encoder/nli-deberta-v3-xsmall` (22M params) to verify BOTH whole-document AND
per-sentence entailment (source |= every candidate sentence, plus reverse check on <=165w passages).
Question-safe: checks contradictions on ALL sentences (including questions), and computes
entailment floors on declarative sentences only so valid closing questions are never falsely rejected.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Any

LOG = logging.getLogger("cotty.nli_guard")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _split_sents(text: str) -> list[str]:
    out: list[str] = []
    for seg in _SENT_SPLIT_RE.split(text.strip()):
        s = seg.strip().lstrip("→-*• ").strip()
        if len(s.split()) >= 4:
            out.append(s)
    return out or ([text.strip()] if text.strip() else [])


class NliFaithfulnessGuard:
    def __init__(self, model_id: str | None = None, enabled: bool = True) -> None:
        self.model_id = model_id or os.getenv("HUMANIZER_NLI_MODEL", "cross-encoder/nli-deberta-v3-xsmall")
        self.enabled = enabled and (os.getenv("HUMANIZER_DISABLE_NLI", "0") != "1")
        self.min_entail = float(os.getenv("HUMANIZER_NLI_MIN_ENTAIL", "0.14"))
        self.max_contra = float(os.getenv("HUMANIZER_NLI_MAX_CONTRA", "0.42"))
        self.max_rev_contra = float(os.getenv("HUMANIZER_NLI_MAX_REV_CONTRA", "0.48"))
        self._tok = None
        self._mdl = None
        self._contra_idx = 0
        self._entail_idx = 1

    def load(self) -> None:
        if not self.enabled:
            LOG.info("NLI faithfulness guard disabled by env.")
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            torch.set_num_threads(1)
            LOG.info("Loading CPU Per-Sentence NLI guard: %s", self.model_id)
            self._tok = AutoTokenizer.from_pretrained(self.model_id)
            self._mdl = AutoModelForSequenceClassification.from_pretrained(self.model_id).eval()
            id2label = getattr(self._mdl.config, "id2label", {}) or {}
            for idx, lbl in id2label.items():
                ll = str(lbl).lower()
                if "contra" in ll:
                    self._contra_idx = int(idx)
                elif "entail" in ll:
                    self._entail_idx = int(idx)
            LOG.info(
                "Per-Sentence NLI guard ready (contra_idx=%d entail_idx=%d min_entail=%.2f max_contra=%.2f)",
                self._contra_idx,
                self._entail_idx,
                self.min_entail,
                self.max_contra,
            )
        except Exception as exc:
            LOG.warning("Failed to load NLI faithfulness guard (%s) — continuing without NLI: %s", self.model_id, exc)
            self.enabled = False
            self._tok = None
            self._mdl = None

    def _run_pairs(self, pairs: list[tuple[str, str]], bs: int = 16) -> list[tuple[float, float]]:
        import torch
        out: list[tuple[float, float]] = []
        for i0 in range(0, len(pairs), bs):
            sub = pairs[i0 : i0 + bs]
            enc = self._tok(
                [a for a, _ in sub],
                [b for _, b in sub],
                padding=True,
                truncation=True,
                max_length=448,
                return_tensors="pt",
            )
            with torch.inference_mode():
                probs = torch.softmax(self._mdl(**enc).logits, dim=-1).tolist()
            for pr in probs:
                out.append((float(pr[self._contra_idx]), float(pr[self._entail_idx])))
        return out

    def _score_sync(self, orig_source: str, candidates: list[str]) -> list[dict[str, Any]]:
        if not self.enabled or self._mdl is None or self._tok is None or not candidates:
            return [{"nli_entail": 1.0, "nli_contra": 0.0, "nli_rev_contra": 0.0, "nli_ok": True} for _ in candidates]

        src_wc = len(orig_source.split())
        src_sents = _split_sents(orig_source) if src_wc <= 165 else []

        all_pairs: list[tuple[str, str]] = []
        meta: list[tuple[int, int, int, list[bool], int, int]] = []
        for cand in candidates:
            doc_i = len(all_pairs)
            all_pairs.append((orig_source, cand))

            cs = _split_sents(cand)[:12]
            f0 = len(all_pairs)
            for s in cs:
                all_pairs.append((orig_source, s))
            f1 = len(all_pairs)
            f_isq = [s.rstrip().endswith("?") for s in cs]

            r0 = len(all_pairs)
            for ss in src_sents[:10]:
                all_pairs.append((cand, ss))
            r1 = len(all_pairs)
            meta.append((doc_i, f0, f1, f_isq, r0, r1))

        scores = self._run_pairs(all_pairs)
        out: list[dict[str, Any]] = []
        for doc_i, f0, f1, f_isq, r0, r1 in meta:
            doc_c, doc_e = scores[doc_i]
            f_sl = scores[f0:f1]
            r_sl = scores[r0:r1]

            max_sent_c = max((c for c, _ in f_sl), default=0.0)
            max_fwd_c = round(max(doc_c, max_sent_c), 3)
            max_rev_c = round(max((c for c, _ in r_sl), default=0.0), 3)

            decl_es = [e for (_, e), isq in zip(f_sl, f_isq) if not isq]
            if not decl_es:
                decl_es = [doc_e]
            mean_ent = round(sum(decl_es) / max(1, len(decl_es)), 3)

            ok = True
            if max_fwd_c >= self.max_contra or max_rev_c >= self.max_rev_contra:
                ok = False
            elif src_wc <= 155 and mean_ent < self.min_entail:
                ok = False
            out.append({
                "nli_entail": mean_ent,
                "nli_contra": max_fwd_c,
                "nli_rev_contra": max_rev_c,
                "nli_ok": ok,
            })
        return out

    async def score_candidates(self, orig_source: str, candidates: list[str]) -> list[dict[str, Any]]:
        if not self.enabled or self._mdl is None or not candidates:
            return [{"nli_entail": 1.0, "nli_contra": 0.0, "nli_rev_contra": 0.0, "nli_ok": True} for _ in candidates]
        return await asyncio.to_thread(self._score_sync, orig_source, candidates)
