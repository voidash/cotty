# Train Your Own Voice Adapter From Scratch

Train a personal LoRA writing adapter on top of `mistralai/Mistral-Nemo-Base-2407` using your own `.txt` or `.md` writing — no closed API required.

## Step 1 — Generate `(source, target)` pairs from your own docs

Start any local OpenAI-compatible model (e.g. `Qwen/Qwen2.5-14B-Instruct` via `vLLM`, `llama.cpp`, `MLX`, or `Ollama`), then run:

```bash
python3 train/build_pairs.py \
  --docs-dir ./my_writing \
  --out-dir ./data/my_voice \
  --llm-url http://127.0.0.1:8000/v1 \
  --llm-model Qwen/Qwen2.5-14B-Instruct
```

This creates document-disjoint `train.jsonl` and `dev.jsonl` with exact numeric parity between source and target. Aim for **500+ pairs** for stable voice transfer.

## Step 2 — Train Stage-1 SFT LoRA (`r=48`, `alpha=96`)

```bash
python3 train/train_sft_lora.py \
  --train ./data/my_voice/train.jsonl \
  --dev ./data/my_voice/dev.jsonl \
  --out ./runs/my_voice_sft \
  --load-in-4bit
```

Runs on a single 24 GB GPU with `--load-in-4bit` (or BF16 on 48+ GB GPUs without the flag).

## Step 3 — (Optional) Stage-2 Anti-Copy DPO

Build a `{source, chosen, rejected}` JSONL (e.g., `chosen = target`, `rejected = overly literal SFT rollout`) and run:

```bash
python3 train/train_dpo_lora.py \
  --sft-adapter ./runs/my_voice_sft/best \
  --pairs ./data/my_voice/dpo_pairs.jsonl \
  --out ./runs/my_voice_dpo \
  --load-in-4bit
```

> **Faithfulness tip:** Keep `--steps` conservative and always check exact number recall and entity retention on held-out passages — aggressive anti-copy DPO can trade phrasing overlap for factual drift.

## Step 4 — Serve locally on Apple Silicon MLX

```bash
python3 -m cotty_serve.mlx_gen_server_lowmem \
  --model mlx-community/Mistral-Nemo-Base-2407-4bit \
  --lora my_voice=./runs/my_voice_sft/best \
  --port 8003
```
