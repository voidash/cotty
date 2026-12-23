# Cotty — Open Voice LoRA, Training Recipe & Apple Silicon MLX Inference Stack

Download **Cotty v1** weights directly from Hugging Face ([`voidash/cotty`](https://huggingface.co/voidash/cotty)), run them locally with our optimized multi-LoRA MLX server (`cotty_serve/`), or train your own voice adapter from scratch on your own writing (`train/`).

- **Model weights (PEFT + GGUF):** [huggingface.co/voidash/cotty](https://huggingface.co/voidash/cotty)

## What's in This Repo

- **`cotty_serve/`** — Production Apple Silicon MLX multi-LoRA OpenAI server + orchestrator:
  - `mlx_gen_server.py`: keeps the 4-bit base read-only and stream-merges any active LoRA one projection at a time into zero-overhead 8-bit weights, with shared-prefix KV-cache broadcast across `n` parallel candidates, async GPU pipelining (`mx.async_eval`), pure-GPU sparse DRY sampling (with digit/LaTeX/identifier breakers), and wired Metal memory caps.
  - `mlx_gen_server_lowmem.py`: runtime 4-bit LoRA variant for 16–24 GB Macs.
  - Native PEFT `safetensors` loading **and** GGUF LoRA loading with exact RoPE `q_proj`/`k_proj` inverse permutation (`--unpermute-qk`, on by default).
  - `convert_gguf_to_peft.py`: standalone GGUF → HF PEFT converter (no `gguf` package required).
  - `core.py`, `markdown_doc.py`, `nli_guard.py`, `voice_router.py`, `app.py`: Markdown/LaTeX/code-preserving splitter, deterministic number/entity/polarity guards, and FastAPI orchestrator.
- **`train/`** — End-to-end training recipe on `mistralai/Mistral-Nemo-Base-2407`:
  - `build_pairs.py`: builds document-disjoint `(source, target)` pairs from your own `.txt`/`.md` docs using any local OpenAI-compatible LLM with exact-number parity filtering.
  - `train_sft_lora.py`: QLoRA / BF16 SFT trainer (`r=48`, `alpha=96`, prompt-masked `<source>/<article>` format).
  - `train_dpo_lora.py`: optional Stage-2 anti-copy preference trainer.

- **`cotty_bench/`** — Open dual-sided evaluation benchmark (**302 public synthetic cases** across 10 canonical domains; 98 sealed holdout kept private):
  - **For rewriters (`eval-rewriter`):** exact number/unit recall, number-to-entity binding, polarity & role-swap traps, novel-entity veto, Markdown/code/LaTeX/table preservation, split `struct_o2` vs `term_o2`, and a non-gameable Composite Frontier Score.
  - **For detector builders (`eval-detector`, `compare-detectors`, `prepare-controls`):** ROC-AUC, PR-AUC, TPR@1%/5% FPR, Brier/ECE calibration, evasion-vs-faithfulness matrix, and pre-2022 human-control provenance protocol.
  - **For blind human audits (`blind-packet`, `blind-score`):** SHA-256 committed shuffled M1–M7 packets + Cohen's kappa.

## Quickstart — Run Cotty Locally

```bash
pip install -r requirements.txt
huggingface-cli download voidash/cotty adapter_model.safetensors adapter_config.json --local-dir ./cotty-v1

# Low-memory MLX server (16-24 GB Macs)
python3 -m cotty_serve.mlx_gen_server_lowmem \
  --model mlx-community/Mistral-Nemo-Base-2407-4bit \
  --lora cotty=./cotty-v1 \
  --port 8003

# Send a rewrite request (exact <source>/<article> prompt format)
curl http://127.0.0.1:8003/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "<source>\nYour draft text here...\n</source>\n<article>\n",
    "max_tokens": 512,
    "temperature": 0.8,
    "top_p": 0.95,
    "stop": ["</article>"]
  }'
```

## Quickstart — Train Your Own Voice Adapter

See [`train/README.md`](train/README.md) for the full 3-step pipeline (`build_pairs.py` → `train_sft_lora.py` → `train_dpo_lora.py`).

## Quickstart — Run Cotty-Bench

```bash
cd cotty_bench && pip install -e .
cotty-bench run-baselines
cotty-bench eval-rewriter --bench data/cotty_bench_public_v2.jsonl --preds your_outputs.jsonl
```

## License

Apache-2.0.
