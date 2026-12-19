#!/usr/bin/env python3
"""Quantize Bocian-35B-A3B's BF16 MTP MoE experts (model_mtp.safetensors)
to NVFP4 (nvfp4-pack-quantized, group_size=16) matching the main model format.

Shrinks model_mtp.safetensors from ~1.72 GB -> ~0.55 GB (~1.16 GiB VRAM saved),
enabling a much larger context window (up to 416K text-only or 288K with Vision) on a single RTX 3090.
Speculative decoding verifies every drafted token against the target model, so
MTP quantization is mathematically lossless on output quality.

Backups (*.bak) of original model_mtp.safetensors, config.json, and
model.safetensors.index.json are created before modifying anything.
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
GROUP_SIZE = 16


def quantize_nvfp4(w: torch.Tensor, global_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D tensor [M, K] to NVFP4 packed uint8 [M, K//2] + FP8 E4M3 scales [M, K//16]."""
    assert w.ndim == 2 and w.shape[1] % GROUP_SIZE == 0
    m, k = w.shape
    wf = w.to(torch.float32).reshape(m, k // GROUP_SIZE, GROUP_SIZE)

    vec_max = wf.abs().amax(dim=-1, keepdim=True)  # [M, K//16, 1]
    scale = (global_scale * (vec_max / 6.0)).clamp(0.0, 448.0)
    scale_fp8 = scale.to(torch.float8_e4m3fn)
    scale_f32 = scale_fp8.to(torch.float32)

    # Effective dequant multiplier per block is scale_f32 / global_scale
    denom = scale_f32 / global_scale
    scaled = torch.where(denom > 0, wf / denom, torch.zeros_like(wf)).clamp(-6.0, 6.0)

    signs = (scaled < 0).to(torch.uint8)
    abs_val = scaled.abs().unsqueeze(-1)  # [M, K//16, 16, 1]
    levels = E2M1_LEVELS.to(wf.device)
    mag = (abs_val - levels).abs().argmin(dim=-1).to(torch.uint8)  # [M, K//16, 16]
    # Zero has sign 0
    signs = torch.where(mag == 0, torch.zeros_like(signs), signs)
    nibbles = (signs << 3) | mag  # [M, K//16, 16]
    nibbles = nibbles.reshape(m, k // 2, 2)
    packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()

    return packed.cpu(), scale_fp8.squeeze(-1).contiguous().cpu()


def dequant_check(packed: torch.Tensor, scale_fp8: torch.Tensor, global_scale: float) -> torch.Tensor:
    low = packed & 0x0F
    high = (packed & 0xF0) >> 4
    nibbles = torch.stack((low, high), dim=-1).reshape(packed.shape[0], -1)
    signs = (nibbles & 0x08).bool()
    mags = (nibbles & 0x07).long()
    vals = E2M1_LEVELS[mags] * torch.where(signs, -1.0, 1.0)
    vals = vals.reshape(packed.shape[0], -1, GROUP_SIZE)
    s = scale_fp8.to(torch.float32).unsqueeze(-1) / global_scale
    return (vals * s).reshape(packed.shape[0], -1)


def main() -> None:
    model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/model")
    mtp_path = model_dir / "model_mtp.safetensors"
    cfg_path = model_dir / "config.json"
    idx_path = model_dir / "model.safetensors.index.json"

    assert mtp_path.exists(), f"Missing {mtp_path}"
    tensors = load_file(str(mtp_path))

    if "mtp.layers.0.mlp.experts.down_proj" not in tensors:
        print("model_mtp.safetensors appears already quantized — nothing to do.")
        return

    # Back up originals once
    for p in (mtp_path, cfg_path, idx_path):
        bak = p.with_suffix(p.suffix + ".bak")
        if not bak.exists():
            shutil.copy2(p, bak)
            print(f"Backed up {p.name} -> {bak.name}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Quantizing 256 MTP MoE experts to NVFP4 on {device}...")

    down_all = tensors.pop("mtp.layers.0.mlp.experts.down_proj")       # [256, 2048, 512]
    gate_up_all = tensors.pop("mtp.layers.0.mlp.experts.gate_up_proj") # [256, 1024, 2048]
    num_experts = down_all.shape[0]
    inter = gate_up_all.shape[1] // 2

    # Unclamped input_global_scale (limit = 6*448 / 1e-3 = 2.68e6) since MTP is BF16-trained
    neutral_in_scale = torch.tensor([1e-3], dtype=torch.float32)

    out_tensors: dict[str, torch.Tensor] = dict(tensors)
    cos_scores = []

    for e in range(num_experts):
        # down_proj
        w_d = down_all[e].to(device)
        max_d = float(w_d.abs().max().item())
        gs_d = (6.0 * 448.0 / max_d) if max_d > 0 else 1.0
        p_d, s_d = quantize_nvfp4(w_d, gs_d)
        pfx_d = f"mtp.layers.0.mlp.experts.{e}.down_proj"
        out_tensors[f"{pfx_d}.weight_packed"] = p_d
        out_tensors[f"{pfx_d}.weight_scale"] = s_d
        out_tensors[f"{pfx_d}.weight_global_scale"] = torch.tensor([gs_d], dtype=torch.float32)
        out_tensors[f"{pfx_d}.input_global_scale"] = neutral_in_scale.clone()

        # gate_proj & up_proj (shared weight_global_scale per expert, as required by vLLM)
        w_g = gate_up_all[e, :inter, :].to(device)
        w_u = gate_up_all[e, inter:, :].to(device)
        max_gu = max(float(w_g.abs().max().item()), float(w_u.abs().max().item()))
        gs_gu = (6.0 * 448.0 / max_gu) if max_gu > 0 else 1.0

        p_g, s_g = quantize_nvfp4(w_g, gs_gu)
        pfx_g = f"mtp.layers.0.mlp.experts.{e}.gate_proj"
        out_tensors[f"{pfx_g}.weight_packed"] = p_g
        out_tensors[f"{pfx_g}.weight_scale"] = s_g
        out_tensors[f"{pfx_g}.weight_global_scale"] = torch.tensor([gs_gu], dtype=torch.float32)
        out_tensors[f"{pfx_g}.input_global_scale"] = neutral_in_scale.clone()

        p_u, s_u = quantize_nvfp4(w_u, gs_gu)
        pfx_u = f"mtp.layers.0.mlp.experts.{e}.up_proj"
        out_tensors[f"{pfx_u}.weight_packed"] = p_u
        out_tensors[f"{pfx_u}.weight_scale"] = s_u
        out_tensors[f"{pfx_u}.weight_global_scale"] = torch.tensor([gs_gu], dtype=torch.float32)
        out_tensors[f"{pfx_u}.input_global_scale"] = neutral_in_scale.clone()

        if e < 4:
            dq = dequant_check(p_d, s_d, gs_d)
            cos = torch.nn.functional.cosine_similarity(
                down_all[e].float().reshape(1, -1), dq.reshape(1, -1)
            ).item()
            cos_scores.append(cos)

    avg_cos = sum(cos_scores) / len(cos_scores)
    print(f"Round-trip NVFP4 cosine similarity (experts 0-3 down_proj): {avg_cos:.5f}")
    assert avg_cos > 0.98, f"Unexpectedly low cosine similarity: {avg_cos}"

    # Save quantized MTP safetensors
    save_file(out_tensors, str(mtp_path))
    new_gb = mtp_path.stat().st_size / 1e9
    print(f"Saved quantized {mtp_path.name}: {new_gb:.3f} GB ({len(out_tensors)} tensors)")

    # Update config.json: remove mtp.layers.0.mlp.experts.* from quantization_config.ignore
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ign = cfg["quantization_config"]["ignore"]
    new_ign = [x for x in ign if not x.startswith("mtp.layers.0.mlp.experts.")]
    removed = len(ign) - len(new_ign)
    cfg["quantization_config"]["ignore"] = new_ign
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Updated config.json (removed {removed} mtp expert entries from ignore)")

    # Update model.safetensors.index.json
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    wm.pop("mtp.layers.0.mlp.experts.down_proj", None)
    wm.pop("mtp.layers.0.mlp.experts.gate_up_proj", None)
    for k in out_tensors:
        wm[k] = "model_mtp.safetensors"
    idx_path.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
    print(f"Updated model.safetensors.index.json ({len(wm)} entries)")


if __name__ == "__main__":
    main()
