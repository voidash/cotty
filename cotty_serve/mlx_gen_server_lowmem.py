#!/usr/bin/env python3
"""Low-memory variant of mlx_gen_server.py for 16-24 GB Apple Silicon Macs.

Keeps only the 4-bit base model in memory and applies the active LoRA at runtime:
  y = base(x) + scale * (x @ A^T) @ B^T
Supports both PEFT safetensors directories and GGUF LoRAs with the exact same HTTP API.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import uvicorn
from fastapi import HTTPException

from cotty_serve import mlx_gen_server as base

LOG = logging.getLogger("mlx_gen.lowmem")


class RuntimeLoRALinear(nn.Module):
    """A frozen quantized linear layer plus a hot-swappable runtime LoRA."""

    def __init__(self, inner: nn.QuantizedLinear) -> None:
        super().__init__()
        self.inner = inner
        self.a_t: mx.array | None = None
        self.b_t: mx.array | None = None

    def set_lora(self, a: mx.array, b: mx.array, scale: float) -> None:
        dtype = self.inner.scales.dtype
        self.a_t = a.T.astype(dtype)
        self.b_t = (scale * b.T).astype(dtype)

    def clear_lora(self) -> None:
        self.a_t = None
        self.b_t = None

    def __call__(self, x: mx.array) -> mx.array:
        y = self.inner(x)
        if self.a_t is None or self.b_t is None:
            return y
        return y + ((x @ self.a_t) @ self.b_t).astype(y.dtype)


class RuntimeLoRAEngine(base.MLXMergedEngine):
    """Same engine interface, applying LoRA at runtime instead of keeping an 8-bit merged copy."""

    def activate_lora(self, adapter_id: int | None, scale: float = 1.0) -> None:
        if adapter_id == self.active_id and abs(scale - self.active_scale) < 1e-4:
            return
        t0 = time.monotonic()
        if not any(isinstance(m, RuntimeLoRALinear) for m in self.proj_modules.values()):
            self._wrap_projections()
        if adapter_id is not None and not 0 <= adapter_id < len(self.adapters):
            raise HTTPException(status_code=400, detail=f"Invalid lora adapter id={adapter_id}")

        for adapter in self.adapters:
            adapter["scale"] = 0.0
        for layer in self.proj_modules.values():
            layer.clear_lora()
        self.active_id, self.active_scale = None, 0.0
        mx.clear_cache()
        if adapter_id is None or scale == 0.0:
            LOG.info("No LoRA active")
            return

        adapter = self.adapters[adapter_id]
        pairs, base_scale, rank = base.load_lora_weights(
            adapter["path"],
            n_q_heads=self.n_q_heads,
            n_kv_heads=self.n_kv_heads,
            unpermute_qk=self.unpermute_qk,
        )
        unknown = set(pairs) - set(self.proj_modules)
        if unknown:
            raise RuntimeError(f"{adapter['path']}: {len(unknown)} LoRA tensors have no matching layer")
        for key, (a, b) in pairs.items():
            layer = self.proj_modules[key]
            layer.set_lora(a, b, base_scale * float(scale))
            mx.eval(layer.a_t, layer.b_t)
        tensors = len(pairs)
        del pairs
        mx.clear_cache()
        adapter["scale"] = float(scale)
        self.active_id, self.active_scale = adapter_id, float(scale)
        LOG.info(
            "Activated LoRA #%d (%s, r=%d, scale=%.2f, %d layers) in %.0f ms; active memory %.2f GiB",
            adapter_id, adapter["name"], rank, scale, tensors,
            (time.monotonic() - t0) * 1000, mx.get_active_memory() / 2**30,
        )

    def _wrap_projections(self) -> None:
        for li, layer in enumerate(self.model.layers):
            for proj, (sub_name, attr_name) in base.GGUF_TO_MLX_PROJ.items():
                parent = getattr(layer, sub_name)
                wrapped = RuntimeLoRALinear(getattr(parent, attr_name))
                setattr(parent, attr_name, wrapped)
                self.proj_modules[(li, proj)] = wrapped
        self.base_proj_4bit.clear()


def main() -> int:
    ap = argparse.ArgumentParser(description="Low-memory MLX Runtime-LoRA Server (16-24 GB Macs)")
    ap.add_argument("--model", default="mlx-community/Mistral-Nemo-Base-2407-4bit")
    ap.add_argument("--lora", action="append", default=[], help="Adapter spec: name=path or path (.gguf or PEFT dir)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8003)
    ap.add_argument("--max-mem-gb", type=float, default=11.0)
    ap.add_argument("--cache-mem-gb", type=float, default=0.5)
    ap.add_argument("--no-unpermute-qk", action="store_true")
    args = ap.parse_args()

    for _name, path in base.parse_lora_specs(args.lora):
        if not Path(path).exists():
            ap.error(f"LoRA path not found: {path}")

    mx.set_memory_limit(int(args.max_mem_gb * 2**30))
    mx.set_cache_limit(int(args.cache_mem_gb * 2**30))
    LOG.info("MLX memory caps: limit=%.1f GiB, cache=%.1f GiB", args.max_mem_gb, args.cache_mem_gb)
    base.ENGINE = RuntimeLoRAEngine(args.model, args.lora, unpermute_qk=not args.no_unpermute_qk)
    base.ENGINE.load()
    uvicorn.run(base.app, host=args.host, port=args.port, workers=1, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
