#!/usr/bin/env python3
"""Quantize Bocian-35B-A3B's BF16 embed_tokens (1.02 GB) to symmetric per-channel
INT8 W8A16 (pack-quantized, ~0.51 GB) for vLLM's CompressedTensorsEmbeddingWNA16Int.

Replaces model.language_model.embed_tokens.weight in-place inside its shard
(model-00001-of-00005.safetensors), saving ~0.50 GiB of VRAM and disk space
with >0.9999 cosine similarity.
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def quantize_embed_int8_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 packed into int32 (4 int8 values per int32, +128 offset)."""
    assert w.ndim == 2 and w.shape[1] % 4 == 0
    vocab, hidden = w.shape
    wf = w.to(torch.float32)

    row_max = wf.abs().amax(dim=1, keepdim=True)
    scale = torch.where(row_max > 0, row_max / 127.0, torch.ones_like(row_max))
    scale_bf16 = scale.to(torch.bfloat16)
    scale_eff = scale_bf16.to(torch.float32)

    q = torch.round(wf / scale_eff).clamp(-127, 127).to(torch.int32)
    u = (q + 128).reshape(vocab, hidden // 4, 4)
    packed = (
        u[..., 0]
        | (u[..., 1] << 8)
        | (u[..., 2] << 16)
        | (u[..., 3] << 24)
    ).to(torch.int32).contiguous()

    shape = torch.tensor([vocab, hidden], dtype=torch.int64)
    return packed.cpu(), scale_bf16.contiguous().cpu(), shape


def main() -> None:
    model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/model")
    cfg_path = model_dir / "config.json"
    idx_path = model_dir / "model.safetensors.index.json"

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    key = "model.language_model.embed_tokens.weight"
    if key not in wm:
        print("embed_tokens appears already quantized — nothing to do.")
        return

    for p in (cfg_path, idx_path):
        bak = p.with_suffix(p.suffix + ".pre_embed_bak")
        if not bak.exists():
            shutil.copy2(p, bak)

    shard_name = wm[key]
    shard_path = model_dir / shard_name
    shard_tensors = load_file(str(shard_path))
    w = shard_tensors.pop(key)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Quantizing {key} {tuple(w.shape)} ({w.dtype}) to INT8 on {device}...")
    packed, scale, shape = quantize_embed_int8_channel(w.to(device))

    p0 = packed[:1024].to(torch.int32)
    unpacked = torch.stack(
        [(p0 >> (8 * i)) & 0xFF for i in range(4)], dim=-1
    ).reshape(1024, -1) - 128
    dq = unpacked.to(torch.float32) * scale[:1024].to(torch.float32)
    cos = torch.nn.functional.cosine_similarity(
        w[:1024].float().reshape(1, -1), dq.reshape(1, -1)
    ).item()
    print(f"Round-trip INT8 cosine similarity (1024 rows): {cos:.6f}")
    assert cos > 0.999, f"Unexpectedly low cosine similarity: {cos}"

    pfx = "model.language_model.embed_tokens"
    new_tensors = {
        f"{pfx}.weight_packed": packed,
        f"{pfx}.weight_scale": scale,
        f"{pfx}.weight_shape": shape,
    }
    shard_tensors.update(new_tensors)
    save_file(shard_tensors, str(shard_path))
    print(f"Updated {shard_name}: {shard_path.stat().st_size / 1e9:.3f} GB")

    wm.pop(key)
    for k in new_tensors:
        wm[k] = shard_name
    idx_path.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qc = cfg["quantization_config"]
    qc["ignore"] = [x for x in qc.get("ignore", []) if "embed_tokens" not in x]
    qc["config_groups"]["group_embed_int8"] = {
        "format": "pack-quantized",
        "targets": ["re:.*embed_tokens$"],
        "weights": {
            "num_bits": 8,
            "type": "int",
            "strategy": "channel",
            "symmetric": True,
            "dynamic": False,
        },
        "input_activations": None,
        "output_activations": None,
    }
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print("Updated config.json and model.safetensors.index.json")


if __name__ == "__main__":
    main()
