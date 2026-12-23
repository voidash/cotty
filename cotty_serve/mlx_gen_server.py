#!/usr/bin/env python3
"""High-Throughput Apple Silicon MLX Merged-8bit Multi-LoRA OpenAI Server.

Drop-in replacement for llama-server, exposing:
  - GET  /health
  - GET  /lora-adapters
  - POST /lora-adapters          (GPU-merges requested LoRA into 8-bit weights in ~0.9-1.5s; 0ms if active)
  - POST /v1/completions         (shared-prefix batched multi-candidate generation)

Supports BOTH:
  - Standard Hugging Face PEFT LoRA directories (`adapter_model.safetensors` + `adapter_config.json`)
  - GGUF LoRA files (`.gguf`), with exact RoPE q/k un-permutation (`--unpermute-qk`, default on)
  - Named adapter registration: `--lora cotty=./cotty-v1` or `--lora ./cotty-v1-mistral-nemo-r48.gguf`

Optimizations:
  - Shared-prefix KV-cache broadcast across `n` parallel candidates (<0.5ms)
  - Async GPU forward + GPU sampling pipelining (`mx.async_eval`)
  - Pure-GPU top-k/top-p nucleus + sparse llama.cpp-compatible DRY (zero full-vocab CPU copy)
  - Hard Metal wired-memory & cache caps (`--max-mem-gb`, `--cache-mem-gb`)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import KVCache, make_prompt_cache
from pydantic import BaseModel, Field
from safetensors.numpy import load_file as sf_load_file

from cotty_serve.convert_gguf_to_peft import read_gguf_lora_numpy, unpermute_qk_lora_b

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s mlx_gen: %(message)s")
LOG = logging.getLogger("mlx_gen")

GGUF_TO_MLX_PROJ = {
    "attn_q": ("self_attn", "q_proj"),
    "attn_k": ("self_attn", "k_proj"),
    "attn_v": ("self_attn", "v_proj"),
    "attn_output": ("self_attn", "o_proj"),
    "ffn_gate": ("mlp", "gate_proj"),
    "ffn_up": ("mlp", "up_proj"),
    "ffn_down": ("mlp", "down_proj"),
}

PEFT_ATTR_TO_PROJ = {attr: proj for proj, (_sub, attr) in GGUF_TO_MLX_PROJ.items()}


def load_lora_weights(
    lora_path: str | Path,
    *,
    n_q_heads: int = 32,
    n_kv_heads: int = 8,
    unpermute_qk: bool = True,
) -> tuple[dict[tuple[int, str], tuple[mx.array, mx.array]], float, int]:
    """Load LoRA weights from either a PEFT safetensors dir/file or a GGUF file into MLX FP16 (A, B) pairs."""
    p = Path(lora_path)
    if p.is_dir() or p.suffix == ".safetensors":
        sf_path = p / "adapter_model.safetensors" if p.is_dir() else p
        cfg_path = (p / "adapter_config.json") if p.is_dir() else (p.parent / "adapter_config.json")
        if not sf_path.is_file():
            raise FileNotFoundError(f"PEFT weights not found: {sf_path}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        tensors = sf_load_file(str(sf_path))
        raw_a: dict[tuple[int, str], np.ndarray] = {}
        raw_b: dict[tuple[int, str], np.ndarray] = {}
        rank = int(cfg.get("r", 0))
        for name, arr in tensors.items():
            # e.g. base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
            parts = name.split(".")
            if "layers" not in parts:
                continue
            li = int(parts[parts.index("layers") + 1])
            attr = parts[-3]
            proj = PEFT_ATTR_TO_PROJ.get(attr)
            if proj is None:
                continue
            arr16 = np.ascontiguousarray(arr.astype(np.float16))
            if parts[-2] == "lora_A":
                rank = rank or arr16.shape[0]
                raw_a[(li, proj)] = arr16
            elif parts[-2] == "lora_B":
                raw_b[(li, proj)] = arr16
        if rank <= 0 or not raw_a:
            raise RuntimeError(f"No LoRA tensors found in PEFT adapter {sf_path}")
        alpha = float(cfg.get("lora_alpha", float(rank)))
        base_scale = alpha / float(rank)
        pairs = {
            k: (mx.array(raw_a[k], dtype=mx.float16), mx.array(raw_b[k], dtype=mx.float16))
            for k in raw_a
            if k in raw_b
        }
        return pairs, base_scale, rank

    # GGUF path (pure-Python reader with exact RoPE q/k un-permutation)
    np_pairs, alpha, rank, _kvs = read_gguf_lora_numpy(p)
    base_scale = float(alpha) / float(rank)
    pairs: dict[tuple[int, str], tuple[mx.array, mx.array]] = {}
    for (li, proj), (a_np, b_np) in np_pairs.items():
        b_use = b_np
        if unpermute_qk and proj == "attn_q":
            b_use = unpermute_qk_lora_b(b_np, n_q_heads)
        elif unpermute_qk and proj == "attn_k":
            b_use = unpermute_qk_lora_b(b_np, n_kv_heads)
        pairs[(li, proj)] = (
            mx.array(np.ascontiguousarray(a_np), dtype=mx.float16),
            mx.array(np.ascontiguousarray(b_use), dtype=mx.float16),
        )
    return pairs, base_scale, rank


def _collect_dry_penalties(
    hist: list[int],
    breaker_ids: set[int],
    multiplier: float,
    base: float,
    allowed_length: int,
    penalty_last_n: int = 256,
) -> dict[int, float]:
    """Return sparse {token_id: penalty_delta} for llama.cpp-compatible DRY (0-5 entries, <0.05ms)."""
    if multiplier <= 0.0 or len(hist) <= allowed_length:
        return {}
    last_tok = hist[-1]
    if last_tok in breaker_ids:
        return {}
    window = hist[-penalty_last_n:] if len(hist) > penalty_last_n else hist
    n = len(window)
    max_len: dict[int, int] = {}
    for pos in range(n - 2, -1, -1):
        if window[pos] != last_tok:
            continue
        nxt = window[pos + 1]
        if nxt in breaker_ids:
            continue
        mlen = 1
        while (pos - mlen) >= 0 and (n - 1 - mlen) > pos and window[pos - mlen] == window[n - 1 - mlen]:
            if window[pos - mlen] in breaker_ids:
                break
            mlen += 1
        if mlen >= allowed_length and mlen > max_len.get(nxt, 0):
            max_len[nxt] = mlen
    return {tid: multiplier * (base ** (mlen - allowed_length)) for tid, mlen in max_len.items()}


def _sample_gpu_batch(
    logits: mx.array,
    histories: list[list[int]],
    *,
    temperature: float,
    top_p: float,
    rep_penalty: float,
    dry_multiplier: float,
    dry_base: float,
    dry_allowed_length: int,
    breaker_ids: set[int],
) -> mx.array:
    """Pure-GPU Metal batch sampling with sparse DRY + top_p + temperature (zero full-vocab CPU copy)."""
    bsz, vocab = logits.shape
    lg = logits.astype(mx.float32)

    if dry_multiplier > 0.0 or abs(rep_penalty - 1.0) >= 1e-4:
        row_idx: list[int] = []
        col_idx: list[int] = []
        deltas: list[float] = []
        for i in range(bsz):
            pen = _collect_dry_penalties(histories[i], breaker_ids, dry_multiplier, dry_base, dry_allowed_length)
            if abs(rep_penalty - 1.0) >= 1e-4 and histories[i]:
                for tid in set(histories[i][-64:]):
                    pen[tid] = pen.get(tid, 0.0) + (rep_penalty - 1.0) * 1.5
            for tid, d in pen.items():
                if 0 <= tid < vocab:
                    row_idx.append(i)
                    col_idx.append(tid)
                    deltas.append(-float(d))
        if row_idx:
            r_mx = mx.array(row_idx, dtype=mx.int32)
            c_mx = mx.array(col_idx, dtype=mx.int32)
            d_mx = mx.array(deltas, dtype=mx.float32)
            lg = lg.at[r_mx, c_mx].add(d_mx)

    if temperature <= 1e-5:
        return mx.argmax(lg, axis=-1)

    scaled = lg / float(temperature)
    if 0.0 < top_p < 1.0:
        k = min(128, vocab)
        top_idx = mx.argpartition(-scaled, kth=k - 1, axis=-1)[:, :k]
        top_lg = mx.take_along_axis(scaled, top_idx, axis=-1)
        order = mx.argsort(-top_lg, axis=-1)
        s_idx = mx.take_along_axis(top_idx, order, axis=-1)
        s_lg = mx.take_along_axis(top_lg, order, axis=-1)
        probs = mx.softmax(s_lg, axis=-1)
        csum = mx.cumsum(probs, axis=-1)
        keep = (csum - probs) < float(top_p)
        masked_lg = mx.where(keep, s_lg, mx.array(-1e9, dtype=mx.float32))
        pick = mx.random.categorical(masked_lg)
        return mx.take_along_axis(s_idx, pick[:, None], axis=-1).squeeze(-1)

    return mx.random.categorical(scaled)


def _broadcast_kv_cache(cache: list[KVCache], n: int) -> list[KVCache]:
    if n == 1:
        return cache
    out: list[KVCache] = []
    for c in cache:
        nc = KVCache()
        nc.offset = c.offset
        if c.keys is not None and c.values is not None:
            nc.keys = mx.repeat(c.keys, n, axis=0)
            nc.values = mx.repeat(c.values, n, axis=0)
        out.append(nc)
    return out


def parse_lora_specs(specs: list[str]) -> list[tuple[str, str]]:
    """Parse `--lora name=path` or `--lora path` entries into `(name, path)` tuples."""
    parsed: list[tuple[str, str]] = []
    for idx, raw in enumerate(specs):
        if "=" in raw:
            name, path = raw.split("=", 1)
            name = name.strip() or f"adapter_{idx}"
            path = path.strip()
        else:
            path = raw.strip()
            name = Path(path).stem
        parsed.append((name, path))
    return parsed


class MLXMergedEngine:
    """Keeps 4-bit base weights read-only + GPU-merges active LoRA into zero-overhead 8-bit weights."""

    def __init__(self, model_id: str, lora_specs: list[str], *, unpermute_qk: bool = True) -> None:
        self.model_id = model_id
        self.lora_specs = parse_lora_specs(lora_specs)
        self.unpermute_qk = unpermute_qk
        self.model: Any = None
        self.tok: Any = None
        self.n_q_heads: int = 32
        self.n_kv_heads: int = 8
        self.base_proj_4bit: dict[tuple[int, str], tuple[mx.array, mx.array, mx.array, int, int]] = {}
        self.proj_modules: dict[tuple[int, str], Any] = {}
        self.adapters: list[dict[str, Any]] = []
        self.active_id: int | None = None
        self.active_scale: float = 0.0
        self.bos_id: int = 1
        self.eos_ids: set[int] = {2}
        self.default_breakers: set[int] = set()
        self._lock = asyncio.Lock()

    def resolve_adapter_id(self, ref: int | str | None) -> int | None:
        if ref is None:
            return None
        if isinstance(ref, int):
            return ref
        s = str(ref).strip()
        if s.isdigit():
            return int(s)
        for ad in self.adapters:
            if ad["name"] == s:
                return int(ad["id"])
        raise HTTPException(status_code=400, detail=f"Unknown lora adapter: {ref!r}")

    def load(self) -> None:
        t0 = time.monotonic()
        LOG.info("Loading MLX base model %s ...", self.model_id)
        self.model, self.tok = mlx_load(self.model_id)
        m_args = getattr(self.model, "args", None)
        if m_args is not None:
            self.n_q_heads = int(getattr(m_args, "num_attention_heads", getattr(m_args, "n_heads", 32)))
            self.n_kv_heads = int(getattr(m_args, "num_key_value_heads", getattr(m_args, "n_kv_heads", 8)))
        self.bos_id = int(self.tok.bos_token_id) if self.tok.bos_token_id is not None else 1

        for li, layer in enumerate(self.model.layers):
            for proj, (sub_name, attr_name) in GGUF_TO_MLX_PROJ.items():
                qlin = getattr(getattr(layer, sub_name), attr_name)
                self.proj_modules[(li, proj)] = qlin
                self.base_proj_4bit[(li, proj)] = (
                    qlin.weight,
                    qlin.scales,
                    qlin.biases,
                    int(qlin.group_size),
                    int(qlin.bits),
                )

        for idx, (name, lp) in enumerate(self.lora_specs):
            self.adapters.append({
                "id": idx,
                "name": name,
                "path": lp,
                "scale": 0.0,
            })
            LOG.info("  Registered LoRA #%02d name=%s (%s)", idx, name, Path(lp).name)

        if self.tok.eos_token_id is not None:
            if isinstance(self.tok.eos_token_id, (list, set)):
                self.eos_ids.update(int(x) for x in self.tok.eos_token_id)
            else:
                self.eos_ids.add(int(self.tok.eos_token_id))

        for brk in (
            "\n", ":", '"', "*", ".", ",", ";", "(", ")", "[", "]", "-", "/", "%",
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "_", "$", "\\", "`",
        ):
            ids = self.tok.encode(brk, add_special_tokens=False)
            if len(ids) == 1:
                self.default_breakers.add(int(ids[0]))

        if self.adapters:
            self.activate_lora(0, 1.0)
        _ = self._generate_sync(
            "Warmup:", n=1, max_tokens=8, temperature=0.0, top_p=1.0,
            rep_penalty=1.0, dry_multiplier=0.0, dry_base=1.75, dry_allowed_length=4, stop=[],
        )
        LOG.info("MLXMergedEngine ready in %.1fs (%d LoRAs registered)", time.monotonic() - t0, len(self.adapters))

    def activate_lora(self, adapter_id: int | None, scale: float = 1.0) -> None:
        if adapter_id == self.active_id and abs(scale - self.active_scale) < 1e-4:
            return
        t0 = time.monotonic()
        for ad in self.adapters:
            ad["scale"] = 0.0
        if adapter_id is None or scale == 0.0:
            for key, qlin in self.proj_modules.items():
                w, sc, bi, gs, bits = self.base_proj_4bit[key]
                qlin.weight, qlin.scales, qlin.biases = w, sc, bi
                qlin.group_size, qlin.bits = gs, bits
            mx.eval(self.model.parameters())
            self.active_id = None
            self.active_scale = 0.0
            LOG.info("Restored base 4-bit weights in %.0fms", (time.monotonic() - t0) * 1000)
            return

        if not (0 <= adapter_id < len(self.adapters)):
            raise HTTPException(status_code=400, detail=f"Invalid lora adapter id={adapter_id}")
        ad = self.adapters[adapter_id]
        pairs, base_scale, rank = load_lora_weights(
            ad["path"],
            n_q_heads=self.n_q_heads,
            n_kv_heads=self.n_kv_heads,
            unpermute_qk=self.unpermute_qk,
        )
        eff_scale = base_scale * float(scale)
        for idx_p, (key, qlin) in enumerate(self.proj_modules.items()):
            w, sc, bi, gs, bits = self.base_proj_4bit[key]
            ab = pairs.get(key)
            if ab is None:
                qlin.weight, qlin.scales, qlin.biases = w, sc, bi
                qlin.group_size, qlin.bits = gs, bits
                continue
            a_mx, b_mx = ab
            w_fp16 = mx.dequantize(w, sc, bi, group_size=gs, bits=bits)
            delta = (eff_scale * mx.matmul(b_mx, a_mx)).astype(w_fp16.dtype)
            w_merged = w_fp16 + delta
            wq8, sc8, bi8 = mx.quantize(w_merged, group_size=64, bits=8)
            mx.eval(wq8, sc8, bi8)
            qlin.weight, qlin.scales, qlin.biases = wq8, sc8, bi8
            qlin.group_size, qlin.bits = 64, 8
            del w_fp16, delta, w_merged
            if idx_p % 35 == 34:
                mx.clear_cache()
        del pairs
        mx.clear_cache()
        ad["scale"] = float(scale)
        self.active_id = adapter_id
        self.active_scale = float(scale)
        LOG.info(
            "Stream-merged LoRA #%d (%s, r=%d, scale=%.2f) into 8-bit weights in %.0fms",
            adapter_id, ad["name"], rank, scale, (time.monotonic() - t0) * 1000,
        )

    def _encode_prompt(self, prompt: str) -> list[int]:
        ids = self.tok.encode(prompt, add_special_tokens=False)
        if not ids or ids[0] != self.bos_id:
            ids = [self.bos_id] + ids
        return ids

    def _generate_sync(
        self,
        prompt: str,
        *,
        n: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        rep_penalty: float,
        dry_multiplier: float,
        dry_base: float,
        dry_allowed_length: int,
        stop: list[str],
    ) -> dict[str, Any]:
        prompt_ids = self._encode_prompt(prompt)
        n_prompt = len(prompt_ids)

        t0 = time.monotonic()
        cache1 = make_prompt_cache(self.model)
        x_in = mx.array([prompt_ids], dtype=mx.int32)
        logits1 = self.model(x_in, cache=cache1)[:, -1, :]
        mx.eval(logits1)
        t_prefill = time.monotonic() - t0

        cache = _broadcast_kv_cache(cache1, n)
        logits = mx.repeat(logits1, n, axis=0) if n > 1 else logits1

        histories = [list(prompt_ids) for _ in range(n)]
        generated: list[list[int]] = [[] for _ in range(n)]
        finished = [False] * n
        finish_reasons = ["length"] * n
        decoded_texts = [""] * n

        t_dec0 = time.monotonic()
        next_tok_mx = _sample_gpu_batch(
            logits, histories,
            temperature=temperature, top_p=top_p, rep_penalty=rep_penalty,
            dry_multiplier=dry_multiplier, dry_base=dry_base, dry_allowed_length=dry_allowed_length,
            breaker_ids=self.default_breakers,
        )
        mx.async_eval(next_tok_mx)

        for step in range(max_tokens):
            cur_ids = next_tok_mx.tolist()
            if step + 1 < max_tokens:
                next_logits = self.model(next_tok_mx[:, None], cache=cache)[:, -1, :]
                mx.async_eval(next_logits)
            else:
                next_logits = None

            for i, tid in enumerate(cur_ids):
                if finished[i]:
                    continue
                if tid in self.eos_ids:
                    finished[i] = True
                    finish_reasons[i] = "stop"
                    continue
                generated[i].append(int(tid))
                histories[i].append(int(tid))
                if stop and (step % 4 == 3 or tid in self.default_breakers):
                    txt = self.tok.decode(generated[i])
                    for st in stop:
                        if st and st in txt:
                            decoded_texts[i] = txt.split(st, 1)[0]
                            finished[i] = True
                            finish_reasons[i] = "stop"
                            break

            if all(finished) or next_logits is None:
                break

            next_tok_mx = _sample_gpu_batch(
                next_logits, histories,
                temperature=temperature, top_p=top_p, rep_penalty=rep_penalty,
                dry_multiplier=dry_multiplier, dry_base=dry_base, dry_allowed_length=dry_allowed_length,
                breaker_ids=self.default_breakers,
            )
            mx.async_eval(next_tok_mx)

        mx.synchronize()
        t_decode = max(1e-4, time.monotonic() - t_dec0)

        choices = []
        total_gen = 0
        for i in range(n):
            total_gen += len(generated[i])
            txt = decoded_texts[i] if decoded_texts[i] else self.tok.decode(generated[i])
            if stop:
                for st in stop:
                    if st and st in txt:
                        txt = txt.split(st, 1)[0]
                        finish_reasons[i] = "stop"
            choices.append({"index": i, "text": txt, "finish_reason": finish_reasons[i]})

        return {
            "id": f"cmpl-{uuid.uuid4().hex[:12]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": "default",
            "choices": choices,
            "usage": {
                "prompt_tokens": n_prompt,
                "completion_tokens": total_gen,
                "total_tokens": n_prompt + total_gen,
            },
            "timings": {
                "prompt_n": n_prompt,
                "prompt_ms": round(t_prefill * 1000.0, 1),
                "prompt_per_second": round(n_prompt / max(1e-4, t_prefill), 1),
                "predicted_n": total_gen,
                "predicted_ms": round(t_decode * 1000.0, 1),
                "predicted_per_second": round(total_gen / t_decode, 1),
            },
        }


class CompletionReq(BaseModel):
    model: str = "default"
    prompt: str
    max_tokens: int = Field(default=256, ge=1, le=2048)
    n: int = Field(default=1, ge=1, le=12)
    temperature: float = 0.8
    top_p: float = 0.95
    repetition_penalty: float = 1.0
    repeat_penalty: float | None = None
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 4
    stop: list[str] | str | None = None
    lora: list[dict[str, Any]] | None = None


ENGINE: MLXMergedEngine | None = None
app = FastAPI(title="Cotty MLX Merged-8bit Multi-LoRA Engine")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "backend": "mlx_merged_8bit",
        "active_lora": ENGINE.active_id if ENGINE else None,
        "active_name": ENGINE.adapters[ENGINE.active_id]["name"] if (ENGINE and ENGINE.active_id is not None) else None,
    }


@app.get("/lora-adapters")
async def get_loras() -> list[dict[str, Any]]:
    assert ENGINE is not None
    return [{"id": a["id"], "name": a["name"], "path": Path(a["path"]).name, "scale": a["scale"]} for a in ENGINE.adapters]


@app.post("/lora-adapters")
async def post_loras(items: list[dict[str, Any]]) -> dict[str, Any]:
    assert ENGINE is not None
    async with ENGINE._lock:
        active_id = None
        active_scale = 0.0
        for it in items:
            sc = float(it.get("scale", 0.0))
            if sc != 0.0:
                ref = it.get("id") if "id" in it else it.get("name")
                active_id = ENGINE.resolve_adapter_id(ref)
                active_scale = sc
                break
        await asyncio.to_thread(ENGINE.activate_lora, active_id, active_scale)
    return {"status": "ok", "active_id": active_id, "scale": active_scale}


@app.post("/v1/completions")
async def completions(req: CompletionReq) -> dict[str, Any]:
    assert ENGINE is not None
    stop_list = [req.stop] if isinstance(req.stop, str) else list(req.stop or [])
    rp = req.repeat_penalty if req.repeat_penalty is not None else req.repetition_penalty
    async with ENGINE._lock:
        if req.lora is not None:
            aid, asc = None, 0.0
            for it in req.lora:
                if float(it.get("scale", 0.0)) != 0.0:
                    ref = it.get("id") if "id" in it else it.get("name")
                    aid = ENGINE.resolve_adapter_id(ref)
                    asc = float(it.get("scale"))
                    break
            await asyncio.to_thread(ENGINE.activate_lora, aid, asc)
        return await asyncio.to_thread(
            ENGINE._generate_sync,
            req.prompt,
            n=req.n,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            rep_penalty=rp,
            dry_multiplier=req.dry_multiplier,
            dry_base=req.dry_base,
            dry_allowed_length=req.dry_allowed_length,
            stop=stop_list,
        )


def main() -> int:
    global ENGINE
    ap = argparse.ArgumentParser(description="High-throughput MLX Merged-8bit Multi-LoRA Server")
    ap.add_argument("--model", default="mlx-community/Mistral-Nemo-Base-2407-4bit")
    ap.add_argument("--lora", action="append", default=[], help="Adapter spec: name=path or path (.gguf or PEFT dir)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8003)
    ap.add_argument("--max-mem-gb", type=float, default=24.0)
    ap.add_argument("--cache-mem-gb", type=float, default=2.0)
    ap.add_argument("--no-unpermute-qk", action="store_true", help="Disable GGUF RoPE q/k un-permutation (legacy mode)")
    args = ap.parse_args()

    mx.set_memory_limit(int(args.max_mem_gb * (1024**3)))
    mx.set_cache_limit(int(args.cache_mem_gb * (1024**3)))
    LOG.info("MLX memory caps set: limit=%.1f GiB, cache=%.1f GiB", args.max_mem_gb, args.cache_mem_gb)

    ENGINE = MLXMergedEngine(args.model, args.lora, unpermute_qk=not args.no_unpermute_qk)
    ENGINE.load()
    uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
