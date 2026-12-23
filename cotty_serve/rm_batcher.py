"""Async dynamic micro-batching wrapper for ModernBERT-large Style Reward Model.

Collects candidate texts from 40-200 concurrent coroutines over a short batching window
(default 15 ms) and scores them in one GPU forward pass (up to 128 texts per batch).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Sequence

LOG = logging.getLogger("cotty.rm_batcher")


@dataclass
class _Item:
    texts: list[str]
    fut: asyncio.Future


class MicroBatchRM:
    def __init__(
        self,
        ckpt_path: str = "",
        device: str = "cuda:0",
        max_batch_texts: int = 128,
        window_ms: float = 15.0,
    ) -> None:
        self.ckpt_path = ckpt_path
        self.device = device
        if "cuda" in device:
            self.max_batch_texts = max_batch_texts
            self.max_length = 1024
        elif device == "mlx":
            self.max_batch_texts = min(max_batch_texts, 8)
            self.max_length = 512
        else:
            self.max_batch_texts = 4 if device == "mps" else min(max_batch_texts, 4)
            self.max_length = 512
        self.window_s = window_ms / 1000.0
        self._queue: asyncio.Queue[_Item] = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._tok = None
        self._model = None
        self._mlx_rm = None

    def load(self) -> None:
        if not self.ckpt_path:
            LOG.info("RM checkpoint not configured — using neutral 0.50 fallback scores")
            return
        if self.device == "mlx":
            import mlx.core as mx
            from cotty_serve.mlx_modernbert_rm import MLXModernBertRM

            LOG.info("Loading ModernBERT RM from %s on MLX Metal GPU (fp16, max_len=%d)", self.ckpt_path, self.max_length)
            self._mlx_rm = MLXModernBertRM(self.ckpt_path, dtype=mx.float16, max_length=self.max_length)
            # One tiny warmup forward pass so Metal shaders compile at startup, not on first user request
            _ = self._mlx_rm.score_texts(["warmup text for metal shader compilation"])
            LOG.info("MLX ModernBERT RM ready on Metal GPU")
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        LOG.info("Loading ModernBERT RM from %s on %s", self.ckpt_path, self.device)
        if self.device == "cpu":
            # Single-threaded PyTorch on CPU avoids macOS libomp worker-thread deadlocks inside asyncio.to_thread!
            torch.set_num_threads(1)
        self._tok = AutoTokenizer.from_pretrained(self.ckpt_path)
        dtype = torch.bfloat16 if ("cuda" in self.device or self.device == "mps") else torch.float32
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.ckpt_path,
            dtype=dtype,
        ).to(self.device)
        self._model.eval()

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def score_texts(self, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None and self._mlx_rm is None:
            return [0.5] * len(texts)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        await self._queue.put(_Item(texts=list(texts), fut=fut))
        return await fut

    def _infer_sync(self, texts: list[str]) -> list[float]:
        if self._mlx_rm is not None:
            return self._mlx_rm.score_texts(texts, batch_size=self.max_batch_texts)
        import torch

        out: list[float] = []
        for i0 in range(0, len(texts), self.max_batch_texts):
            chunk = texts[i0 : i0 + self.max_batch_texts]
            enc = self._tok(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            ).to(self.device)
            with torch.no_grad():
                logits = self._model(**enc).logits.float()
                if logits.shape[-1] == 1:
                    probs = torch.sigmoid(logits.squeeze(-1))
                else:
                    probs = torch.softmax(logits, dim=-1)[:, -1]
            out.extend(round(float(x), 4) for x in probs.cpu().tolist())
            if self.device == "mps":
                torch.mps.empty_cache()
        return out

    async def _worker(self) -> None:
        while True:
            first = await self._queue.get()
            items = [first]
            total_texts = len(first.texts)
            deadline = asyncio.get_running_loop().time() + self.window_s
            while total_texts < self.max_batch_texts:
                rem = deadline - asyncio.get_running_loop().time()
                if rem <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=rem)
                    items.append(nxt)
                    total_texts += len(nxt.texts)
                except asyncio.TimeoutError:
                    break
            flat = [t for it in items for t in it.texts]
            try:
                scores = await asyncio.to_thread(self._infer_sync, flat)
                off = 0
                for it in items:
                    n = len(it.texts)
                    if not it.fut.done():
                        it.fut.set_result(scores[off : off + n])
                    off += n
            except Exception as exc:
                for it in items:
                    if not it.fut.done():
                        it.fut.set_exception(exc)
