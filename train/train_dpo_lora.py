#!/usr/bin/env python3
"""Optional Stage-2 Anti-Copy Preference (DPO) trainer on top of an SFT LoRA checkpoint.

Given a JSONL of {source, chosen, rejected} rows (e.g., chosen = your target passage,
rejected = an overly literal/copying rollout or literal source), optimizes standard DPO
with an optional SFT anchor weight (--sft-weight).

Important faithfulness note:
  Aggressive DPO against the literal source lowers phrasing overlap, but can increase
  factual drift on dense quantitative text. Always verify outputs on exact number recall,
  entity preservation, and polarity before deploying.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

OPEN_TPL = "<source>\n{source}\n</source>\n<article>\n"
CLOSE_TAG = "\n</article>"


def seq_logprob(model: Any, prompt_ids: list[int], resp_ids: list[int], device: torch.device) -> torch.Tensor:
    ids = torch.tensor([prompt_ids + resp_ids], dtype=torch.long, device=device)
    logits = model(input_ids=ids).logits[:, :-1, :]
    targets = ids[:, 1:]
    lp = F.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    start = max(0, len(prompt_ids) - 1)
    return lp[0, start:].sum()


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-2 DPO LoRA trainer")
    ap.add_argument("--base-model", default="mistralai/Mistral-Nemo-Base-2407")
    ap.add_argument("--sft-adapter", required=True, help="Path to Stage-1 PEFT adapter directory")
    ap.add_argument("--pairs", required=True, help="JSONL with {source, chosen, rejected}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-weight", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []

    raw_pairs = [json.loads(l) for l in Path(args.pairs).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not raw_pairs:
        raise SystemExit("Empty DPO pairs file")

    kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    if args.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    base = AutoModelForCausalLM.from_pretrained(args.base_model, **kwargs)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, args.sft_adapter, is_trainable=True)
    device = next(model.parameters()).device

    # Precompute frozen reference log-probs using adapter disabled? No: ref = initial SFT adapter!
    model.eval()
    cached: list[tuple[list[int], list[int], list[int], float, float]] = []
    with torch.no_grad():
        for r in raw_pairs:
            p_ids = bos + tok.encode(OPEN_TPL.format(source=r["source"].strip()), add_special_tokens=False)
            c_ids = tok.encode(r["chosen"].strip() + CLOSE_TAG, add_special_tokens=False) + eos
            r_ids = tok.encode(r["rejected"].strip() + CLOSE_TAG, add_special_tokens=False) + eos
            if len(p_ids) + max(len(c_ids), len(r_ids)) > 2048:
                continue
            ref_c = float(seq_logprob(model, p_ids, c_ids, device).item())
            ref_r = float(seq_logprob(model, p_ids, r_ids, device).item())
            cached.append((p_ids, c_ids, r_ids, ref_c, ref_r))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    model.train()
    opt.zero_grad()
    idx = 0
    for step in range(1, args.steps + 1):
        tot = 0.0
        for _ in range(args.grad_accum):
            p_ids, c_ids, r_ids, ref_c, ref_r = cached[idx % len(cached)]
            idx += 1
            pol_c = seq_logprob(model, p_ids, c_ids, device)
            pol_r = seq_logprob(model, p_ids, r_ids, device)
            margin = args.beta * ((pol_c - ref_c) - (pol_r - ref_r))
            dpo_loss = -F.logsigmoid(margin)
            sft_loss = -pol_c / max(1, len(c_ids))
            loss = (dpo_loss + args.sft_weight * sft_loss) / args.grad_accum
            loss.backward()
            tot += float(loss.item()) * args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        if step % 20 == 0 or step == args.steps:
            print(f"step {step}/{args.steps}: loss={tot / args.grad_accum:.4f}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    print(f"Saved DPO PEFT adapter to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
