#!/usr/bin/env python3
"""Train a Mistral-Nemo-Base-2407 LoRA voice adapter (SFT) on your own (source, target) pairs.

Uses the exact <source>...</source><article>...</article> prompt format compatible with
cotty_serve, llama.cpp, vLLM, and Hugging Face PEFT. Loss is computed strictly on the
<article> target tokens + EOS (prompt tokens masked with -100).

Usage:
  python3 train/train_sft_lora.py \
    --train ./data/my_voice/train.jsonl \
    --dev ./data/my_voice/dev.jsonl \
    --out ./runs/my_voice_sft \
    --load-in-4bit
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

OPEN_TPL = "<source>\n{source}\n</source>\n<article>\n"
CLOSE_TAG = "\n</article>"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class RewritePairDataset(Dataset):
    def __init__(self, path: Path, tok: Any, max_len: int = 2048) -> None:
        self.items: list[tuple[list[int], list[int]]] = []
        bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
        eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            prompt = OPEN_TPL.format(source=r["source"].strip())
            target = r["target"].strip() + CLOSE_TAG
            p_ids = bos + tok.encode(prompt, add_special_tokens=False)
            t_ids = tok.encode(target, add_special_tokens=False) + eos
            if len(p_ids) + len(t_ids) > max_len:
                continue
            ids = p_ids + t_ids
            labels = [-100] * len(p_ids) + t_ids
            self.items.append((ids, labels))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.items[idx]


def make_collate(pad_id: int):
    def collate(batch: list[tuple[list[int], list[int]]]) -> dict[str, torch.Tensor]:
        ml = max(len(x[0]) for x in batch)
        input_ids, attn_mask, labels = [], [], []
        for ids, labs in batch:
            pad = ml - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            attn_mask.append([1] * len(ids) + [0] * pad)
            labels.append(labs + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


@torch.no_grad()
def eval_loss(model: Any, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        n_tok = int((batch["labels"] != -100).sum().item())
        if n_tok > 0:
            tot_loss += float(out.loss.item()) * n_tok
            tot_tok += n_tok
    model.train()
    return tot_loss / max(1, tot_tok)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train a voice LoRA adapter (SFT)")
    ap.add_argument("--base-model", default="mistralai/Mistral-Nemo-Base-2407")
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=48)
    ap.add_argument("--alpha", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_ds = RewritePairDataset(Path(args.train), tok, args.max_len)
    if len(train_ds) == 0:
        raise SystemExit("No training examples fit within --max-len")
    dev_ds = RewritePairDataset(Path(args.dev), tok, args.max_len) if args.dev and Path(args.dev).is_file() else None

    kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
    if args.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    base = AutoModelForCausalLM.from_pretrained(args.base_model, **kwargs)
    if args.load_in_4bit:
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    collate = make_collate(tok.pad_token_id)
    tr_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dv_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate) if dev_ds else None

    total_steps = max(1, math.ceil(len(tr_loader) / args.grad_accum) * args.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(1, total_steps // 15), total_steps)

    device = next(model.parameters()).device
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_dev = float("inf")

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        running = 0.0
        for step, batch in enumerate(tr_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            running += float(loss.item()) * args.grad_accum
            if step % args.grad_accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        tr_loss = running / max(1, len(tr_loader))
        if dv_loader is not None and len(dev_ds) > 0:
            dv_loss = eval_loss(model, dv_loader, device)
            print(f"epoch {ep}/{args.epochs}: train_loss={tr_loss:.4f} dev_loss={dv_loss:.4f}")
            if dv_loss < best_dev:
                best_dev = dv_loss
                model.save_pretrained(out_dir / "best")
        else:
            print(f"epoch {ep}/{args.epochs}: train_loss={tr_loss:.4f}")
            model.save_pretrained(out_dir / "best")

    model.save_pretrained(out_dir / "last")
    print(f"Saved PEFT adapter to {out_dir / 'best'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
