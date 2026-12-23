#!/usr/bin/env python3
"""Convert a Mistral/Llama GGUF LoRA adapter to standard Hugging Face PEFT safetensors.

Includes exact RoPE q/k un-permutation (T_inv) so PEFT / vLLM / transformers / MLX
produce bit-aligned logits matching llama.cpp:
  - GGUF stores attn_q.lora_b and attn_k.lora_b in interleaved RoPE pairs (even/odd).
  - HF PEFT expects split-half RoPE layout: reshape(n_heads, head_dim // 2, 2, rank).swapaxes(1, 2).
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

GGUF_TO_PEFT_PROJ = {
    "attn_q": ("self_attn", "q_proj"),
    "attn_k": ("self_attn", "k_proj"),
    "attn_v": ("self_attn", "v_proj"),
    "attn_output": ("self_attn", "o_proj"),
    "ffn_gate": ("mlp", "gate_proj"),
    "ffn_up": ("mlp", "up_proj"),
    "ffn_down": ("mlp", "down_proj"),
}


def unpermute_qk_lora_b(b_mat: np.ndarray, n_heads: int) -> np.ndarray:
    """Inverse GGUF RoPE interleaving on lora_b of shape (out_dim, rank)."""
    out_dim, rank = b_mat.shape
    head_dim = out_dim // n_heads
    if head_dim * n_heads != out_dim or head_dim % 2 != 0:
        raise ValueError(f"Cannot unpermute shape {b_mat.shape} with n_heads={n_heads}")
    return (
        b_mat.reshape(n_heads, head_dim // 2, 2, rank)
        .swapaxes(1, 2)
        .reshape(out_dim, rank)
    )


def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_gguf_val(f, vtype: int) -> Any:
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype in (0, 1):
        return struct.unpack("<B", f.read(1))[0]
    if vtype in (2, 3):
        return struct.unpack("<H", f.read(2))[0]
    if vtype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == 12:
        return struct.unpack("<d", f.read(8))[0]
    if vtype == 9:
        atype = struct.unpack("<I", f.read(4))[0]
        alen = struct.unpack("<Q", f.read(8))[0]
        return [_read_gguf_val(f, atype) for _ in range(alen)]
    raise ValueError(f"Unsupported GGUF value type {vtype}")


def read_gguf_lora_numpy(gguf_path: str | Path) -> tuple[dict[tuple[int, str], tuple[np.ndarray, np.ndarray]], float, int, dict[str, Any]]:
    """Pure-Python GGUF v2/v3 LoRA reader returning {(layer, proj): (A(r,in), B(out,r))}, alpha, rank, kvs.

    Supports F32 (ggml_type=0), F16 (ggml_type=1), and BF16 (ggml_type=30) tensors.
    """
    p = Path(gguf_path)
    with p.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{p}: not a GGUF file (magic={magic!r})")
        ver = struct.unpack("<I", f.read(4))[0]
        if ver not in (2, 3):
            raise ValueError(f"{p}: unsupported GGUF version {ver}")
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        kvs: dict[str, Any] = {}
        for _ in range(n_kv):
            k = _read_gguf_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            kvs[k] = _read_gguf_val(f, vt)

        tinfos = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
            ggml_type = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            tinfos.append((name, dims, ggml_type, offset))

        align = int(kvs.get("general.alignment", 32))
        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align

        raw_a: dict[tuple[int, str], np.ndarray] = {}
        raw_b: dict[tuple[int, str], np.ndarray] = {}
        rank = 0

        for name, dims, ggml_type, offset in tinfos:
            parts = name.split(".")
            if len(parts) != 5 or parts[0] != "blk" or parts[3] != "weight":
                continue
            proj = parts[2]
            if proj not in GGUF_TO_PEFT_PROJ:
                continue
            # GGUF dims are stored innermost-first (ne0, ne1); numpy row-major shape is reversed (ne1, ne0)
            np_shape = tuple(reversed(dims))
            n_elem = int(np.prod(np_shape))
            f.seek(data_start + offset)
            if ggml_type == 0:  # F32
                arr = np.frombuffer(f.read(n_elem * 4), dtype="<f4").reshape(np_shape).astype(np.float16)
            elif ggml_type == 1:  # F16
                arr = np.frombuffer(f.read(n_elem * 2), dtype="<f2").reshape(np_shape).copy()
            elif ggml_type == 30:  # BF16
                u16 = np.frombuffer(f.read(n_elem * 2), dtype="<u2").reshape(np_shape)
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32).astype(np.float16)
            else:
                raise ValueError(f"Unsupported GGUF tensor type {ggml_type} for {name}")

            key = (int(parts[1]), proj)
            if parts[4] == "lora_a":
                rank = arr.shape[0]
                raw_a[key] = arr
            elif parts[4] == "lora_b":
                raw_b[key] = arr

    if rank <= 0:
        raise RuntimeError(f"No LoRA tensors found in {p}")
    alpha = float(kvs.get("adapter.lora.alpha", float(rank)))
    pairs = {k: (raw_a[k], raw_b[k]) for k in raw_a if k in raw_b}
    return pairs, alpha, rank, kvs


def convert_gguf_to_peft(
    gguf_path: str | Path,
    out_dir: str | Path,
    *,
    base_model: str = "mistralai/Mistral-Nemo-Base-2407",
    n_q_heads: int = 32,
    n_kv_heads: int = 8,
    unpermute_qk: bool = True,
) -> dict[str, Any]:
    pairs, alpha, rank, _kvs = read_gguf_lora_numpy(gguf_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, np.ndarray] = {}
    target_modules: set[str] = set()

    for (layer_idx, proj), (a_np, b_np) in sorted(pairs.items()):
        sub_name, attr_name = GGUF_TO_PEFT_PROJ[proj]
        target_modules.add(attr_name)
        b_out = b_np
        if unpermute_qk and proj == "attn_q":
            b_out = unpermute_qk_lora_b(b_np, n_q_heads)
        elif unpermute_qk and proj == "attn_k":
            b_out = unpermute_qk_lora_b(b_np, n_kv_heads)
        prefix = f"base_model.model.model.layers.{layer_idx}.{sub_name}.{attr_name}"
        tensors[f"{prefix}.lora_A.weight"] = np.ascontiguousarray(a_np, dtype=np.float16)
        tensors[f"{prefix}.lora_B.weight"] = np.ascontiguousarray(b_out, dtype=np.float16)

    sf_path = out / "adapter_model.safetensors"
    save_file(tensors, str(sf_path), metadata={"format": "pt"})

    cfg = {
        "auto_mapping": None,
        "base_model_name_or_path": base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": int(round(alpha)) if abs(alpha - round(alpha)) < 1e-6 else alpha,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": int(rank),
        "revision": None,
        "target_modules": sorted(target_modules),
        "task_type": "CAUSAL_LM",
    }
    cfg_path = out / "adapter_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return {
        "n_tensors": len(tensors),
        "rank": rank,
        "alpha": alpha,
        "target_modules": sorted(target_modules),
        "unpermute_qk": unpermute_qk,
        "safetensors_bytes": sf_path.stat().st_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert GGUF LoRA to standard HF PEFT safetensors")
    ap.add_argument("gguf_path", help="Input .gguf LoRA file")
    ap.add_argument("out_dir", help="Output PEFT directory")
    ap.add_argument("--base-model", default="mistralai/Mistral-Nemo-Base-2407")
    ap.add_argument("--n-q-heads", type=int, default=32)
    ap.add_argument("--n-kv-heads", type=int, default=8)
    ap.add_argument("--no-unpermute-qk", action="store_true")
    args = ap.parse_args()
    info = convert_gguf_to_peft(
        args.gguf_path,
        args.out_dir,
        base_model=args.base_model,
        n_q_heads=args.n_q_heads,
        n_kv_heads=args.n_kv_heads,
        unpermute_qk=not args.no_unpermute_qk,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
