"""Optional RMSNorm on latent reasoning hidden states.

`STREAMING_LATENT_NORM_TYPE` controls the behavior:

- ``auto`` (default): enable RMSNorm when the checkpoint contains
  ``latent_step_norm.*`` weights, otherwise disable it.  This makes eval/demo
  work for both plain and RMSNorm-trained checkpoints without extra flags.
- ``rmsnorm``: always attach an RMSNorm (fresh training uses this so the norm
  is learned from the first step).
- ``none``: disable the norm (evaluate a non-RMSNorm checkpoint explicitly).

The norm is attached as ``model.latent_step_norm`` and is saved/loaded through
the standard checkpoint state dict.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn as nn


def _norm_type() -> str:
    return os.environ.get("STREAMING_LATENT_NORM_TYPE", "auto").lower()


def checkpoint_has_latent_norm(model_path: str | None) -> bool:
    """True when a checkpoint directory contains ``latent_step_norm.*`` weights."""
    if not model_path:
        return False
    p = Path(model_path)
    if not p.is_dir():
        return False

    # Fast path: the sharded safetensors index lists every parameter name.
    index = p / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
            if any(k.startswith("latent_step_norm.") for k in weight_map):
                return True
        except Exception:
            pass

    for sf in sorted(p.glob("*.safetensors")):
        try:
            from safetensors import safe_open
        except ImportError:
            break
        try:
            with safe_open(str(sf), framework="pt") as f:
                if any(k.startswith("latent_step_norm.") for k in f.keys()):
                    return True
        except Exception:
            continue

    for bf in sorted(p.glob("*.bin")):
        try:
            sd = torch.load(str(bf), map_location="cpu", weights_only=True)
        except Exception:
            continue
        if any(k.startswith("latent_step_norm.") for k in sd):
            return True
    return False


def resolve_norm_type(model_path: str | None = None) -> str:
    nt = _norm_type()
    if nt == "auto":
        return "rmsnorm" if checkpoint_has_latent_norm(model_path) else "none"
    return nt


def build_latent_step_norm(
    hidden_size: int, norm_type: str | None = None
) -> nn.Module | None:
    nt = (norm_type or _norm_type()).lower()
    if nt in ("none", "auto"):
        return None
    if nt == "rmsnorm":
        return nn.RMSNorm(hidden_size)
    raise ValueError(f"Unknown STREAMING_LATENT_NORM_TYPE: {nt}")


def apply_latent_norm(module: torch.nn.Module, h: torch.Tensor) -> torch.Tensor:
    norm = getattr(module, "latent_step_norm", None)
    if norm is None:
        return h
    needs_squeeze = h.dim() == 1
    if needs_squeeze:
        h = h.unsqueeze(0)
    h = norm(h)
    if needs_squeeze:
        h = h.squeeze(0)
    return h


def load_latent_norm_weights(norm: nn.Module, model_path: str | None) -> None:
    """Load ``latent_step_norm.*`` weights from a checkpoint, if present."""
    if not model_path:
        return
    p = Path(model_path)

    for sf in sorted(p.glob("*.safetensors")):
        try:
            from safetensors import safe_open
        except ImportError:
            return
        try:
            with safe_open(str(sf), framework="pt") as f:
                for key in f.keys():
                    if not key.startswith("latent_step_norm."):
                        continue
                    param_name = key[len("latent_step_norm."):]
                    if hasattr(norm, param_name):
                        getattr(norm, param_name).data.copy_(f.get_tensor(key))
        except Exception:
            continue

    for bf in sorted(p.glob("*.bin")):
        try:
            sd = torch.load(str(bf), map_location="cpu", weights_only=True)
        except Exception:
            continue
        for key, tensor in sd.items():
            if not key.startswith("latent_step_norm."):
                continue
            param_name = key[len("latent_step_norm."):]
            if hasattr(norm, param_name):
                getattr(norm, param_name).data.copy_(tensor)


def ensure_latent_norm(model: torch.nn.Module, model_path: str | None = None) -> None:
    """Attach ``latent_step_norm`` for inference/eval (no DeepSpeed wrapper)."""
    if hasattr(model, "latent_step_norm"):
        return
    hs = getattr(model.config, "hidden_size", None) or getattr(
        model.config.text_config, "hidden_size"
    )
    norm = build_latent_step_norm(int(hs), norm_type=resolve_norm_type(model_path))
    if norm is None:
        return
    model.latent_step_norm = norm
    load_latent_norm_weights(norm, model_path)
    device = next(model.parameters()).device
    norm.to(device=device, dtype=next(model.parameters()).dtype)
