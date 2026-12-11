"""Helpers for resolving the true vocab size of a checkpoint before ``from_pretrained``.

When a checkpoint has been resized in a prior training run, its ``config.json``
may carry a stale ``vocab_size`` (e.g. Qwen2.5-VL-7B reserves 152064 but the
actual embedding is 151672). Reading the embedding tensor's shape directly from
the checkpoint files is the only fully robust way to know.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


_EMBED_KEY_CANDIDATES = (
    "model.language_model.embed_tokens.weight",
    "language_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed_tokens.weight",
)
_LM_HEAD_KEY_CANDIDATES = (
    "lm_head.weight",
    "language_model.lm_head.weight",
    "model.lm_head.weight",
)


def _shape_from_safetensors(shard_path: str, key: str) -> Optional[tuple]:
    try:
        from safetensors import safe_open
    except ImportError:
        return None
    try:
        with safe_open(shard_path, framework="pt") as f:
            if key in f.keys():
                return tuple(f.get_slice(key).get_shape())
    except Exception as err:
        logger.debug("safetensors read failed for %s::%s: %s", shard_path, key, err)
    return None


def _safetensors_weight_map(model_path: str) -> Optional[dict]:
    """Return ``{tensor_key: shard_file}`` for safetensors checkpoints, else None."""
    root = model_path
    single = os.path.join(root, "model.safetensors")
    if os.path.isfile(single):
        return None  # caller should probe the single file directly
    idx_path = os.path.join(root, "model.safetensors.index.json")
    if not os.path.isfile(idx_path):
        return None
    try:
        with open(idx_path, "r") as f:
            idx = json.load(f)
        wm = idx.get("weight_map") or {}
        return wm if wm else None
    except Exception as err:
        logger.debug("failed to read safetensors index: %s", err)
        return None


def _resolve_from_safetensors(model_path: str) -> Optional[int]:
    """Probe safetensors files (single or sharded) for embed_tokens / lm_head shape.

    Reads BOTH ``embed_tokens`` and ``lm_head`` first-match shapes. When they
    differ, prefers ``lm_head`` (the "trained size" for ZeRO-3 checkpoints where
    ``embed_tokens`` may have been kept at its original padded row count while
    ``lm_head`` was saved at tokenizer length) and warns the caller — such a
    checkpoint needs ``scripts/fix_checkpoint_vocab.py`` before it can load.
    """
    single = os.path.join(model_path, "model.safetensors")
    wm = _safetensors_weight_map(model_path)

    def _first(keys):
        if wm is None and os.path.isfile(single):
            for key in keys:
                shape = _shape_from_safetensors(single, key)
                if shape and len(shape) >= 1:
                    return key, int(shape[0])
            return None, None
        if wm is None:
            return None, None
        for key in keys:
            shard_file = wm.get(key)
            if not shard_file:
                continue
            shape = _shape_from_safetensors(os.path.join(model_path, shard_file), key)
            if shape and len(shape) >= 1:
                return key, int(shape[0])
        return None, None

    embed_key, embed_rows = _first(_EMBED_KEY_CANDIDATES)
    lm_key, lm_rows = _first(_LM_HEAD_KEY_CANDIDATES)

    if embed_rows is None and lm_rows is None:
        return None
    if embed_rows is None:
        return lm_rows
    if lm_rows is None:
        return embed_rows
    if embed_rows == lm_rows:
        return embed_rows

    logger.warning(
        "[vocab-sync] checkpoint has asymmetric %s=%d vs %s=%d; preferring lm_head=%d "
        "(this checkpoint likely needs `python scripts/fix_checkpoint_vocab.py %s` to "
        "truncate embed_tokens to match lm_head before loading will succeed)",
        embed_key, embed_rows, lm_key, lm_rows, lm_rows, model_path,
    )
    return lm_rows


def _resolve_from_pytorch_bin(model_path: str) -> Optional[int]:
    """Fallback: load pytorch_model.bin index and peek at shape via ``torch.load``.

    Only used when no safetensors files are present. Loads the shard containing
    the embedding and reads the tensor shape — slower than safetensors but rare.
    """
    try:
        import torch
    except ImportError:
        return None

    def _candidates_from_index(idx_path: str) -> dict:
        try:
            with open(idx_path, "r") as f:
                idx = json.load(f)
            return idx.get("weight_map") or {}
        except Exception:
            return {}

    bin_single = os.path.join(model_path, "pytorch_model.bin")
    bin_idx = os.path.join(model_path, "pytorch_model.bin.index.json")

    targets = list(_EMBED_KEY_CANDIDATES) + list(_LM_HEAD_KEY_CANDIDATES)

    if os.path.isfile(bin_idx):
        wm = _candidates_from_index(bin_idx)
        for key in targets:
            shard_file = wm.get(key)
            if not shard_file:
                continue
            try:
                sd = torch.load(
                    os.path.join(model_path, shard_file),
                    map_location="cpu",
                    weights_only=True,
                )
                t = sd.get(key)
                if t is not None and t.dim() >= 1:
                    return int(t.shape[0])
            except Exception as err:
                logger.debug("torch.load failed for %s: %s", shard_file, err)
        return None

    if os.path.isfile(bin_single):
        try:
            sd = torch.load(bin_single, map_location="cpu", weights_only=True)
        except Exception as err:
            logger.debug("torch.load failed for %s: %s", bin_single, err)
            return None
        for key in targets:
            t = sd.get(key)
            if t is not None and t.dim() >= 1:
                return int(t.shape[0])
    return None


def resolve_checkpoint_vocab_size(model_path: str) -> Optional[int]:
    """Return the actual embedding/vocab size of a checkpoint, or ``None`` if unknown.

    Probes safetensors first (fast — reads shape only, no tensor data), then
    falls back to ``pytorch_model.bin``. Returns ``shape[0]`` of the first
    matching ``embed_tokens`` / ``lm_head`` tensor found.
    """
    if not model_path or not os.path.isdir(model_path):
        return None
    size = _resolve_from_safetensors(model_path)
    if size is not None:
        return size
    return _resolve_from_pytorch_bin(model_path)


def _config_json_vocab_pair(model_path: str) -> tuple[Optional[int], Optional[int]]:
    cfg_path = Path(model_path) / "config.json"
    if not cfg_path.is_file():
        return None, None
    try:
        raw = json.loads(cfg_path.read_text())
    except Exception:
        return None, None
    top = raw.get("vocab_size")
    inner = (raw.get("text_config") or {}).get("vocab_size")
    top = int(top) if isinstance(top, int) else None
    inner = int(inner) if isinstance(inner, int) else None
    return top, inner


def sync_config_vocab_from_checkpoint(model_path: str, config) -> None:
    """Set ``config.vocab_size`` (and ``text_config.vocab_size`` if present) to the
    checkpoint's actual embedding size.

    Strategy:
    1. Read the true embedding shape from the checkpoint files (robust).
    2. If that fails, fall back to the ``max(top, inner)`` heuristic from
       ``config.json`` — matches the previous behavior of the eval/demo path.

    Mutates ``config`` in place. No-op if neither source yields a size.
    """
    actual = resolve_checkpoint_vocab_size(model_path)

    top, inner = _config_json_vocab_pair(model_path)

    if actual is None:
        if isinstance(top, int) and isinstance(inner, int) and top != inner:
            actual = max(top, inner)
            logger.info(
                "[vocab-sync] checkpoint tensor probe failed; falling back to "
                "config.json max(top=%d, inner=%d) = %d",
                top, inner, actual,
            )
        else:
            return

    cur_top = getattr(config, "vocab_size", None)
    cur_inner_obj = getattr(config, "text_config", None)
    cur_inner = getattr(cur_inner_obj, "vocab_size", None) if cur_inner_obj is not None else None

    if cur_top == actual and cur_inner == actual:
        return

    logger.info(
        "[vocab-sync] resolved=%d config_top=%s config_inner=%s -> patching config",
        actual, cur_top, cur_inner,
    )
    config.vocab_size = actual
    if cur_inner_obj is not None:
        try:
            cur_inner_obj.vocab_size = actual
        except Exception:
            pass
