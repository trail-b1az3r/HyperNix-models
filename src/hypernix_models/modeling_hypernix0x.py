"""Transformers-facing causal-LM adapter for native HyperNix models."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_hypernix0x import HyperNix0xConfig
from .runtime import load_backend


class HyperNix0xForCausalLM(PreTrainedModel):
    """Wrap a native HyperNix model in the standard Transformers model API."""

    config_class = HyperNix0xConfig
    base_model_prefix = "hypernix"
    main_input_name = "input_ids"
    _supports_cache_class = False
    _no_split_modules = []

    def __init__(self, config: HyperNix0xConfig, backend=None):
        super().__init__(config)
        self.backend = backend
        self._supports_cache_class = False

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, config=None, **kwargs):
        """Load weights through HyperNix's native checkpoint reader."""
        if model_args:
            raise TypeError("HyperNix0xForCausalLM accepts config by keyword only")
        if config is None:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(
                pretrained_model_name_or_path,
                trust_remote_code=False,
            )
        # These are Transformers placement/loading options, not HyperNix
        # checkpoint-reader options. Keep device placement explicit afterward.
        torch_dtype = kwargs.pop("torch_dtype", kwargs.pop("dtype", None))
        device_map = kwargs.pop("device_map", None)
        low_cpu_mem_usage = kwargs.pop("low_cpu_mem_usage", None)
        trust_remote_code = kwargs.pop("trust_remote_code", False)
        if trust_remote_code:
            raise ValueError("HyperNix models do not require trust_remote_code=True")
        kwargs.pop("revision", None)
        kwargs.pop("cache_dir", None)
        kwargs.pop("token", None)
        kwargs.pop("use_safetensors", None)
        kwargs.pop("local_files_only", None)
        kwargs.pop("force_download", None)
        kwargs.pop("resume_download", None)
        kwargs.pop("proxies", None)
        kwargs.pop("subfolder", None)
        kwargs.pop("attn_implementation", None)
        kwargs.pop("quantization_config", None)
        kwargs.pop("max_memory", None)
        kwargs.pop("offload_folder", None)
        kwargs.pop("offload_state_dict", None)
        kwargs.pop("ignore_mismatched_sizes", None)
        kwargs.pop("output_loading_info", None)
        kwargs.pop("weights_only", None)

        backend = load_backend(pretrained_model_name_or_path, **kwargs)
        wrapped = cls(config, backend=backend)
        if torch_dtype not in (None, "auto"):
            dtype = getattr(torch, str(torch_dtype).replace("torch.", ""), torch_dtype)
            if isinstance(dtype, torch.dtype):
                wrapped.to(dtype=dtype)
        if device_map not in (None, "auto"):
            if isinstance(device_map, str):
                raise ValueError(
                    "String device_map values require Accelerate dispatch support; "
                    "load normally and call model.to(device), or install accelerate "
                    "and use device_map='auto' once backend dispatch is supported."
                )
            if isinstance(device_map, dict):
                wrapped.to(next(iter(device_map.values())))
        return wrapped

    def _call_backend(self, **kwargs):
        if self.backend is None:
            raise RuntimeError(
                "No native HyperNix backend is attached. Load with from_pretrained()."
            )
        forward = self.backend.forward if hasattr(self.backend, "forward") else self.backend
        try:
            signature = inspect.signature(forward)
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
                kwargs = {k: v for k, v in kwargs.items() if k in signature.parameters}
        except (TypeError, ValueError):
            pass
        return self.backend(**kwargs)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=True,
        **kwargs,
    ):
        call = dict(kwargs)
        if input_ids is not None:
            call["input_ids"] = input_ids
        if attention_mask is not None:
            call["attention_mask"] = attention_mask
        if position_ids is not None:
            call["position_ids"] = position_ids
        if past_key_values is not None:
            call["past_key_values"] = past_key_values
        if inputs_embeds is not None:
            call["inputs_embeds"] = inputs_embeds
        if labels is not None:
            call["labels"] = labels
        if use_cache is not None:
            call["use_cache"] = use_cache
        output = self._call_backend(**call)

        if isinstance(output, CausalLMOutputWithPast):
            result = output
        elif isinstance(output, dict):
            result = CausalLMOutputWithPast(
                loss=output.get("loss"),
                logits=output.get("logits"),
                past_key_values=output.get("past_key_values", output.get("cache")),
                hidden_states=output.get("hidden_states"),
                attentions=output.get("attentions"),
            )
        elif hasattr(output, "logits"):
            result = CausalLMOutputWithPast(
                loss=getattr(output, "loss", None),
                logits=output.logits,
                past_key_values=getattr(output, "past_key_values", None),
                hidden_states=getattr(output, "hidden_states", None),
                attentions=getattr(output, "attentions", None),
            )
        elif isinstance(output, (tuple, list)):
            result = CausalLMOutputWithPast(
                loss=output[0] if labels is not None and len(output) > 1 else None,
                logits=output[1] if labels is not None and len(output) > 1 else output[0],
                past_key_values=output[2] if len(output) > 2 else None,
            )
        else:
            raise TypeError(f"Unsupported HyperNix forward output: {type(output)!r}")

        if result.logits is None:
            raise RuntimeError("HyperNix backend did not return logits")
        if not return_dict:
            return tuple(v for v in result.to_tuple() if v is not None)
        return result

    def get_input_embeddings(self):
        if self.backend is None:
            return None
        getter = getattr(self.backend, "get_input_embeddings", None)
        if getter:
            return getter()
        for name in ("embed_tokens", "tok_embeddings", "wte", "embedding"):
            value = getattr(self.backend, name, None)
            if isinstance(value, torch.nn.Module):
                return value
        return None

    def set_input_embeddings(self, value):
        if self.backend is None:
            raise RuntimeError("Backend is not loaded")
        setter = getattr(self.backend, "set_input_embeddings", None)
        if setter:
            setter(value)
            return
        raise NotImplementedError("This HyperNix backend does not expose embedding replacement")

    def get_output_embeddings(self):
        if self.backend is None:
            return None
        getter = getattr(self.backend, "get_output_embeddings", None)
        return getter() if getter else getattr(self.backend, "lm_head", None)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        # Correctness-first fallback. A backend may implement its own cache-aware
        # preparation; otherwise recompute the complete prefix each generation step.
        if self.backend is not None and hasattr(self.backend, "prepare_inputs_for_generation"):
            return self.backend.prepare_inputs_for_generation(input_ids, **kwargs)
        return {"input_ids": input_ids, **kwargs}
