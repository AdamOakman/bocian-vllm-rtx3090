#!/usr/bin/env python3
"""Patch vLLM's Marlin NVFP4 linear and MoE paths to apply W4A4 activation
saturation (clamping to +/- 6 * 448 * input_global_scale, or optional full
Triton NVFP4 quant-dequant) on pre-Blackwell GPUs (e.g. Ampere SM86).

Controlled at runtime via env var VLLM_NVFP4_ACT_SAT:
  - "clamp" (default): clamp activations to the NVFP4 W4A4 dynamic range
  - "quant":           full NVFP4 E2M1/E4M3 group-16 quant-dequant via Triton
  - "0" / "off":       disable (stock vLLM Marlin W4A16 behavior)
"""
from pathlib import Path

SITE = Path("/usr/local/lib/python3.14/dist-packages")


def patch_file(rel_path: str, replacements: list[tuple[str, str]]) -> None:
    p = SITE / rel_path
    src = p.read_text(encoding="utf-8")
    for old, new in replacements:
        if new in src:
            continue
        assert old in src, f"Anchor not found in {rel_path}:\n{old[:200]}"
        assert src.count(old) == 1, f"Anchor matched multiple times in {rel_path}"
        src = src.replace(old, new, 1)
    p.write_text(src, encoding="utf-8")
    print(f"Patched {rel_path}")


# 1. Dense linear Marlin NVFP4 kernel
patch_file(
    "vllm/model_executor/kernels/linear/nvfp4/marlin.py",
    [
        (
            "import torch\n",
            "import os\nimport torch\n",
        ),
        (
            "        prepare_fp4_layer_for_marlin(layer)\n",
            """        prepare_fp4_layer_for_marlin(layer)
        mode = os.environ.get("VLLM_NVFP4_ACT_SAT", "clamp").strip().lower()
        if mode not in ("0", "off", "false", "none") and hasattr(
            layer, "input_global_scale"
        ) and layer.input_global_scale is not None:
            layer._nvfp4_act_sat_mode = mode
            layer._nvfp4_act_limit = (
                6.0 * 448.0 * layer.input_global_scale.to(torch.float32)
            ).reshape(())
            logger.info_once(
                "NVFP4 Marlin linear activation saturation enabled (mode=%s)", mode
            )
""",
        ),
        (
            """    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return apply_fp4_marlin_linear(""",
            """    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        act_mode = getattr(layer, "_nvfp4_act_sat_mode", None)
        if act_mode == "clamp":
            lim = layer._nvfp4_act_limit.to(dtype=x.dtype)
            x = torch.clamp(x, min=-lim, max=lim)
        elif act_mode == "quant":
            from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
                ref_nvfp4_quant_dequant,
            )
            orig_shape = x.shape
            x = ref_nvfp4_quant_dequant(
                x.reshape(-1, orig_shape[-1]),
                layer.input_global_scale_inv,
                16,
            ).reshape(orig_shape)
        return apply_fp4_marlin_linear(""",
        ),
    ],
)

# 2. CompressedTensors MoE NVFP4 weight processing (preserve input limits for Marlin)
patch_file(
    "vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w4a4_nvfp4.py",
    [
        (
            "import torch\n",
            "import os\nimport torch\n",
        ),
        (
            """        a13_scale = 1.0 / layer.w13_input_global_scale
        a2_scale = 1.0 / layer.w2_input_global_scale""",
            """        a13_scale = 1.0 / layer.w13_input_global_scale
        a2_scale = 1.0 / layer.w2_input_global_scale
        _orig_a13_scale = a13_scale
        _orig_a2_scale = a2_scale
        _orig_a13_gscale = layer.w13_input_global_scale
        _orig_a2_gscale = layer.w2_input_global_scale""",
        ),
        (
            """        self.moe_kernel.fused_experts.keep_constants(layer)
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)""",
            """        self.moe_kernel.fused_experts.keep_constants(layer)
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)
        _act_mode = os.environ.get("VLLM_NVFP4_ACT_SAT", "clamp").strip().lower()
        if (
            self.nvfp4_backend == NvFp4MoeBackend.MARLIN
            and not self.use_a16
            and not self.per_token_activation
            and _act_mode not in ("0", "off", "false", "none")
        ):
            fe = self.moe_kernel.fused_experts
            fe._nvfp4_act_sat_mode = _act_mode
            fe._nvfp4_a13_limit = (
                (6.0 * 448.0 * _orig_a13_scale.to(torch.float32))
                .max()
                .to(dtype=layer.params_dtype)
                .reshape(())
            )
            fe._nvfp4_a2_limit = (
                (6.0 * 448.0 * _orig_a2_scale.to(torch.float32))
                .to(dtype=layer.params_dtype)
                .reshape(-1)
                .contiguous()
            )
            fe._nvfp4_a13_gscale = (
                _orig_a13_gscale.to(torch.float32).min().reshape(())
            )
            fe._nvfp4_a2_gscale = (
                _orig_a2_gscale.to(torch.float32).reshape(-1).contiguous()
            )
            logger.info_once(
                "NVFP4 Marlin MoE activation saturation enabled (mode=%s)", _act_mode
            )""",
        ),
    ],
)

# 3. MarlinExperts.apply (clamp hidden_states before w13 and act_output before w2)
patch_file(
    "vllm/model_executor/layers/fused_moe/experts/marlin_moe.py",
    [
        (
            """        hidden_states = self._maybe_emulate_act_quant(hidden_states)
        hooked = self._uses_post_gemm2_hook(hidden_states.shape[0])""",
            """        hidden_states = self._maybe_emulate_act_quant(hidden_states)
        _nvfp4_mode = getattr(self, "_nvfp4_act_sat_mode", None)
        if _nvfp4_mode == "clamp":
            _a13_lim = self._nvfp4_a13_limit.to(dtype=hidden_states.dtype)
            hidden_states = torch.clamp(hidden_states, min=-_a13_lim, max=_a13_lim)
        elif _nvfp4_mode == "quant":
            from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
                ref_nvfp4_quant_dequant,
            )
            hidden_states = ref_nvfp4_quant_dequant(
                hidden_states, self._nvfp4_a13_gscale, 16
            )
        hooked = self._uses_post_gemm2_hook(hidden_states.shape[0])""",
        ),
        (
            """                activation=activation,
                activation_func=self.activation,
                activation_config=self.activation_config,""",
            """                activation=activation,
                activation_func=(
                    self._make_nvfp4_act_fn(self.activation)
                    if _nvfp4_mode in ("clamp", "quant")
                    else self.activation
                ),
                activation_config=self.activation_config,""",
        ),
        (
            """    def moe_sum(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:""",
            """    def _make_nvfp4_act_fn(self, base_act_fn):
        mode = self._nvfp4_act_sat_mode
        a2_limit = self._nvfp4_a2_limit
        a2_gscale = self._nvfp4_a2_gscale

        def _wrapped(
            act_enum: MoEActivation,
            act_output: torch.Tensor,
            act_input: torch.Tensor,
            *,
            topk_ids: torch.Tensor | None = None,
            expert_map: torch.Tensor | None = None,
        ) -> None:
            base_act_fn(
                act_enum,
                act_output,
                act_input,
                topk_ids=topk_ids,
                expert_map=expert_map,
            )
            if topk_ids is None:
                return
            flat_ids = topk_ids.reshape(-1)
            if expert_map is not None:
                flat_ids = expert_map[flat_ids]
            safe_ids = flat_ids.clamp(min=0)
            if mode == "clamp":
                lim = a2_limit[safe_ids].to(dtype=act_output.dtype).unsqueeze(-1)
                act_output.clamp_(min=-lim, max=lim)
            elif mode == "quant":
                from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
                    ref_nvfp4_quant_dequant,
                )
                act_output.copy_(
                    ref_nvfp4_quant_dequant(act_output, a2_gscale[safe_ids], 16)
                )

        return _wrapped

    def moe_sum(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:""",
        ),
    ],
)

# 4. ParallelLMHead target matching fallback (e.g. "language_model.lm_head" -> "lm_head")
patch_file(
    "vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py",
    [
        (
            """        if isinstance(layer, ParallelLMHead):
            try:
                quant_scheme = self.get_scheme(layer=layer, layer_name=prefix)
            except ValueError:
                quant_scheme = None
            if quant_scheme is not None:""",
            """        if isinstance(layer, ParallelLMHead):
            try:
                quant_scheme = self.get_scheme(layer=layer, layer_name=prefix)
            except ValueError:
                quant_scheme = None
            if quant_scheme is None and "." in prefix:
                try:
                    quant_scheme = self.get_scheme(
                        layer=layer, layer_name=prefix.rsplit(".", 1)[-1]
                    )
                except ValueError:
                    quant_scheme = None
            if quant_scheme is not None:""",
        ),
    ],
)

# 5. Pass quant_config + prefix to Qwen4ExpModel.embed_tokens (enables INT8/INT4 WNA16 embedding quant)
patch_file(
    "vllm/models/qwen4_exp/nvidia/model.py",
    [
        (
            """            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size, config.hidden_size
            )""",
            """            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )""",
        ),
    ],
)
