"""
Implicit latent reasoning for streaming inference (generation + sampling).

**Generation** (``generate_with_latent_streaming``): when the previous sampled token
equals ``lr_start_token_id`` and ``num_latent_steps > 0``, run *N* eager forwards with
``inputs_embeds = last_hidden_state`` (coconut-style), then optionally force
``lr_end_token_id``.

**Sampling** (``latent_think_budget_sample*``): think-token budget and optional
post-think suffix (``<silent>`` / ``<response>``).  Dual-protocol path accepts both
``</latent_think>`` and ``</think>``.

Boundary tokens are configurable. For explicit-thinking checkpoints, set
``lr_start_token_id`` / ``lr_end_token_id`` to ``<think>`` /
``</think>`` ids (``explicit-bridge`` mode in ``demo_latent``).
"""

from __future__ import annotations

import time
from typing import Callable, List, Optional, Sequence

import torch

from latentstream.model.inference import StreamingInferenceEngine, StreamingWindowInferenceEngine
from latentstream.model.latent_norm import apply_latent_norm


def _must_answer_now(sample_kwargs: Optional[dict]) -> bool:
    """True on query deadline windows (``allow_deferral=False``)."""
    if not sample_kwargs:
        return False
    return bool(sample_kwargs.get("is_query_window")) and (
        sample_kwargs.get("allow_deferral") is False
    )


def _all_rows_have_token(full_tokens: torch.Tensor, step: int, token_id: int) -> bool:
    if step <= 0:
        return False
    return bool((full_tokens[:, :step] == int(token_id)).any(dim=1).all().item())


def latent_think_budget_sample(
    next_token: torch.Tensor,
    logits: torch.Tensor,
    step: int,
    generated_tokens: torch.Tensor,
    generated_length: torch.Tensor,
    max_think_tokens: int,
    primary_think_end_token_id: int,
    explicit_think_start_token_id: Optional[int] = None,
    explicit_think_end_token_id: Optional[int] = None,
    **kwargs,
) -> torch.Tensor:
    """
    Think-budget sampler aligned with :func:`latentstream.model.inference.think_budget_sample`,
    for latent streaming demos that may mix ``<latent_think>`` and ``<think>``.

    Counts all generated tokens in the chunk (same as ``think_budget_sample``). When the
    budget is exhausted and no think span is closed yet:

    - If ``<think>`` was opened but ``</think>`` is missing, force
      the explicit end token.
    - Otherwise force *primary_think_end_token_id* (typically ``</latent_think>``).

    Args:
        primary_think_end_token_id: Default / latent closing token (``</latent_think>``).
        explicit_think_start_token_id: Optional id for ``<think>``.
        explicit_think_end_token_id: Optional id for ``</think>``.
    """
    del logits  # unused; kept for ``sample`` callback API parity

    device = next_token.device
    batch_size = next_token.shape[0]

    if step > 0:
        history = generated_tokens[:, :step]
        has_primary_end = (history == primary_think_end_token_id).any(dim=1)
        has_explicit_end = torch.zeros(
            batch_size, dtype=torch.bool, device=device
        )
        if explicit_think_end_token_id is not None:
            has_explicit_end = (history == explicit_think_end_token_id).any(dim=1)
        has_any_end = has_primary_end | has_explicit_end
    else:
        has_any_end = torch.zeros(batch_size, dtype=torch.bool, device=device)

    over_budget = generated_length >= max_think_tokens
    force_mask = over_budget & ~has_any_end
    if not force_mask.any():
        return next_token

    force_end_ids = torch.full(
        (batch_size,),
        primary_think_end_token_id,
        dtype=torch.long,
        device=device,
    )
    if (
        step > 0
        and explicit_think_start_token_id is not None
        and explicit_think_end_token_id is not None
    ):
        history = generated_tokens[:, :step]
        explicit_open = (history == explicit_think_start_token_id).any(dim=1)
        explicit_closed = (history == explicit_think_end_token_id).any(dim=1)
        need_explicit_end = force_mask & explicit_open & ~explicit_closed
        force_end_ids = torch.where(
            need_explicit_end,
            torch.tensor(explicit_think_end_token_id, device=device, dtype=torch.long),
            force_end_ids,
        )

    forced = force_end_ids.view(batch_size, 1)
    next_token = torch.where(force_mask.unsqueeze(1), forced, next_token)
    return next_token


def _collect_think_end_token_ids(
    primary_think_end_token_id: int,
    explicit_think_end_token_id: Optional[int] = None,
    extra_think_end_token_ids: Optional[Sequence[int]] = None,
) -> List[int]:
    ids: List[int] = [int(primary_think_end_token_id)]
    if explicit_think_end_token_id is not None:
        eid = int(explicit_think_end_token_id)
        if eid not in ids:
            ids.append(eid)
    if extra_think_end_token_ids:
        for eid in extra_think_end_token_ids:
            eid = int(eid)
            if eid not in ids:
                ids.append(eid)
    return ids


def _first_think_end_positions(
    history: torch.Tensor,
    think_end_token_ids: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    device = history.device
    batch_size, step = history.shape
    if step == 0 or not think_end_token_ids:
        return (
            torch.zeros(batch_size, dtype=torch.bool, device=device),
            torch.zeros(batch_size, dtype=torch.long, device=device),
        )

    step_idx = torch.arange(step, device=device, dtype=torch.long).view(1, -1)
    any_end = torch.zeros(batch_size, step, dtype=torch.bool, device=device)
    for eid in think_end_token_ids:
        any_end |= history == int(eid)

    has_end = any_end.any(dim=1)
    sentinel = torch.full_like(step_idx, step)
    masked = torch.where(any_end, step_idx.expand(batch_size, -1), sentinel)
    end_pos = masked.min(dim=1).values
    return has_end, end_pos


def latent_post_think_suffix_restricted(
    next_token: torch.Tensor,
    logits: torch.Tensor,
    step: int,
    generated_tokens: torch.Tensor,
    generated_length: torch.Tensor,
    think_end_token_ids: Sequence[int],
    primary_think_end_token_id: int,
    eos_token_id: int,
    silent_token_id: int,
    response_token_id: int,
    restricted_token_ids: Optional[list[int]],
    allow_deferral: bool = False,
    is_query_window: bool = True,
    **kwargs,
) -> torch.Tensor:
    """
    Post-think suffix (mirrors :func:`latentstream.model.inference.think_budget_sample_restricted`).

    Fires after **any** closing think token in *think_end_token_ids*
    (``</think>``).
    """
    del generated_length, kwargs

    if step == 0 or not think_end_token_ids:
        return next_token

    device = next_token.device
    history = generated_tokens[:, :step]
    has_end, end_pos = _first_think_end_positions(history, think_end_token_ids)

    must_answer = bool(is_query_window) and not allow_deferral
    if must_answer and (~has_end).any():
        close_t = torch.full_like(next_token, int(primary_think_end_token_id))
        next_token = torch.where((~has_end).unsqueeze(1), close_t, next_token)
        return next_token

    if not has_end.any():
        return next_token

    tokens_after = (step - end_pos - 1) * has_end.long()

    if is_query_window is None or not is_query_window:
        force_silent = has_end & (tokens_after == 0)
        force_eos = has_end & (tokens_after == 1)
        if force_silent.any():
            silent_t = torch.full_like(next_token, silent_token_id)
            next_token = torch.where(force_silent.unsqueeze(1), silent_t, next_token)
        if force_eos.any():
            eos_t = torch.full_like(next_token, eos_token_id)
            next_token = torch.where(force_eos.unsqueeze(1), eos_t, next_token)
    elif not allow_deferral:
        force_response = has_end & (tokens_after == 0)
        force_restricted = has_end & (tokens_after == 1)
        force_eos = has_end & (tokens_after == 2)
        if force_response.any():
            response_t = torch.full_like(next_token, response_token_id)
            next_token = torch.where(
                force_response.unsqueeze(1), response_t, next_token
            )
        if force_restricted.any():
            restricted_ids = torch.tensor(
                restricted_token_ids, device=device, dtype=torch.long
            )
            restricted_logits = logits[:, restricted_ids]
            top1_local = restricted_logits.argmax(dim=-1)
            top1_token = restricted_ids[top1_local]
            next_token = torch.where(
                force_restricted.unsqueeze(1), top1_token.unsqueeze(1), next_token
            )
        if force_eos.any():
            eos_t = torch.full_like(next_token, eos_token_id)
            next_token = torch.where(force_eos.unsqueeze(1), eos_t, next_token)
    else:
        is_past_first = has_end & (tokens_after >= 1)
        if is_past_first.any():
            batch_indices = torch.arange(next_token.size(0), device=device)
            first_token_after = generated_tokens[batch_indices, end_pos + 1]

            path_response = is_past_first & (first_token_after == response_token_id)
            force_restricted = path_response & (tokens_after == 1)
            force_eos_a = path_response & (tokens_after == 2)

            path_silent = is_past_first & (first_token_after == silent_token_id)
            force_eos_b = path_silent & (tokens_after == 1)

            if force_restricted.any():
                restricted_ids = torch.tensor(
                    restricted_token_ids, device=device, dtype=torch.long
                )
                restricted_logits = logits[:, restricted_ids]
                top1_local = restricted_logits.argmax(dim=-1)
                top1_token = restricted_ids[top1_local]
                next_token = torch.where(
                    force_restricted.unsqueeze(1), top1_token.unsqueeze(1), next_token
                )
            if force_eos_a.any():
                eos_t = torch.full_like(next_token, eos_token_id)
                next_token = torch.where(force_eos_a.unsqueeze(1), eos_t, next_token)
            if force_eos_b.any():
                eos_t = torch.full_like(next_token, eos_token_id)
                next_token = torch.where(force_eos_b.unsqueeze(1), eos_t, next_token)

    return next_token


def latent_think_budget_sample_restricted(
    next_token: torch.Tensor,
    logits: torch.Tensor,
    step: int,
    generated_tokens: torch.Tensor,
    generated_length: torch.Tensor,
    max_think_tokens: int,
    primary_think_end_token_id: int,
    eos_token_id: int,
    silent_token_id: int,
    response_token_id: int,
    restricted_token_ids: Optional[list[int]] = None,
    explicit_think_start_token_id: Optional[int] = None,
    explicit_think_end_token_id: Optional[int] = None,
    allow_deferral: bool = False,
    is_query_window: bool = True,
    **kwargs,
) -> torch.Tensor:
    """Think budget (dual-protocol) + post-think suffix for latent MCQ / align-eval."""
    next_token = latent_think_budget_sample(
        next_token=next_token,
        logits=logits,
        step=step,
        generated_tokens=generated_tokens,
        generated_length=generated_length,
        max_think_tokens=max_think_tokens,
        primary_think_end_token_id=primary_think_end_token_id,
        explicit_think_start_token_id=explicit_think_start_token_id,
        explicit_think_end_token_id=explicit_think_end_token_id,
        **kwargs,
    )
    think_end_ids = _collect_think_end_token_ids(
        primary_think_end_token_id,
        explicit_think_end_token_id,
    )
    return latent_post_think_suffix_restricted(
        next_token=next_token,
        logits=logits,
        step=step,
        generated_tokens=generated_tokens,
        generated_length=generated_length,
        think_end_token_ids=think_end_ids,
        primary_think_end_token_id=primary_think_end_token_id,
        eos_token_id=eos_token_id,
        silent_token_id=silent_token_id,
        response_token_id=response_token_id,
        restricted_token_ids=restricted_token_ids,
        allow_deferral=allow_deferral,
        is_query_window=is_query_window,
    )


def resolve_streaming_token_ids(tokenizer) -> dict:
    """Standard special-token ids for latent inference / eval."""
    return {
        "lr_start_token_id": int(tokenizer.convert_tokens_to_ids("<latent_think>")),
        "lr_end_token_id": int(tokenizer.convert_tokens_to_ids("</latent_think>")),
        "explicit_start_token_id": int(
            tokenizer.convert_tokens_to_ids("<think>")
        ),
        "explicit_end_token_id": int(
            tokenizer.convert_tokens_to_ids("</think>")
        ),
        "silent_token_id": int(tokenizer.convert_tokens_to_ids("<silent>")),
        "response_token_id": int(tokenizer.convert_tokens_to_ids("<response>")),
        "eos_token_id": int(tokenizer.convert_tokens_to_ids("<|im_end|>")),
    }


def build_latent_generate_extra_kwargs(
    *,
    num_latent_steps: int,
    lr_start_token_id: int,
    lr_end_token_id: int,
    force_lr_end_after_latent: bool = True,
    force_lr_start_first_token: bool = False,
) -> dict:
    if num_latent_steps <= 0:
        return {}
    out = {
        "num_latent_steps": int(num_latent_steps),
        "lr_start_token_id": int(lr_start_token_id),
        "lr_end_token_id": int(lr_end_token_id),
        "force_lr_end_after_latent": force_lr_end_after_latent,
    }
    if force_lr_start_first_token:
        out["force_lr_start_first_token"] = True
    return out


def _apply_force_lr_start_first_token(
    next_token: torch.Tensor,
    *,
    force_lr_start_first_token: bool,
    latent_active: bool,
    lr_start_id: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Replace step-0 sampled tokens with ``lr_start`` so the latent KV chain always runs."""
    if not (force_lr_start_first_token and latent_active):
        return next_token
    return torch.full(
        (batch_size, 1),
        int(lr_start_id),
        dtype=torch.long,
        device=device,
    )


def build_latent_mcq_sample_kwargs(
    tokenizer,
    *,
    think_budget: int,
    options: list[str],
    num_latent_steps: int = 4,
    lr_start_token_id: Optional[int] = None,
    lr_end_token_id: Optional[int] = None,
    force_lr_start_first_token: bool = False,
) -> tuple[dict, dict]:
    """Returns ``(sample_kwargs, generate_extra_kwargs)`` for ``streaming_video_chat``."""
    tok_ids = resolve_streaming_token_ids(tokenizer)
    lr_start = (
        lr_start_token_id
        if lr_start_token_id is not None
        else tok_ids["lr_start_token_id"]
    )
    lr_end = (
        lr_end_token_id
        if lr_end_token_id is not None
        else tok_ids["lr_end_token_id"]
    )
    strict_option_ids = [
        tokenizer(opt, add_special_tokens=False).input_ids[-1] for opt in options
    ]
    sample_kwargs = {
        "max_think_tokens": think_budget,
        "primary_think_end_token_id": lr_end,
        "explicit_think_start_token_id": tok_ids["explicit_start_token_id"],
        "explicit_think_end_token_id": tok_ids["explicit_end_token_id"],
        "eos_token_id": tok_ids["eos_token_id"],
        "silent_token_id": tok_ids["silent_token_id"],
        "response_token_id": tok_ids["response_token_id"],
        "restricted_token_ids": strict_option_ids,
    }
    generate_extra_kwargs = build_latent_generate_extra_kwargs(
        num_latent_steps=num_latent_steps,
        lr_start_token_id=lr_start,
        lr_end_token_id=lr_end,
        force_lr_start_first_token=force_lr_start_first_token,
    )
    return sample_kwargs, generate_extra_kwargs


def build_latent_free_sample_kwargs(
    tokenizer,
    *,
    think_budget: int,
    num_latent_steps: int = 4,
    lr_start_token_id: Optional[int] = None,
    lr_end_token_id: Optional[int] = None,
    force_lr_start_first_token: bool = False,
) -> tuple[dict, dict]:
    """Free generation: budget only (no post-think suffix forcing)."""
    tok_ids = resolve_streaming_token_ids(tokenizer)
    lr_start = (
        lr_start_token_id
        if lr_start_token_id is not None
        else tok_ids["lr_start_token_id"]
    )
    lr_end = (
        lr_end_token_id
        if lr_end_token_id is not None
        else tok_ids["lr_end_token_id"]
    )
    sample_kwargs = {
        "max_think_tokens": think_budget,
        "primary_think_end_token_id": lr_end,
        "explicit_think_start_token_id": tok_ids["explicit_start_token_id"],
        "explicit_think_end_token_id": tok_ids["explicit_end_token_id"],
    }
    generate_extra_kwargs = build_latent_generate_extra_kwargs(
        num_latent_steps=num_latent_steps,
        lr_start_token_id=lr_start,
        lr_end_token_id=lr_end,
        force_lr_start_first_token=force_lr_start_first_token,
    )
    return sample_kwargs, generate_extra_kwargs


def build_latent_forced_start_sample_kwargs(
    tokenizer,
    *,
    think_budget: int,
    num_latent_steps: int = 4,
    lr_start_token_id: Optional[int] = None,
    lr_end_token_id: Optional[int] = None,
) -> tuple[dict, dict]:
    """Training-aligned demo: every chunk begins with ``<latent_think>`` then latent KV steps."""
    tok_ids = resolve_streaming_token_ids(tokenizer)
    lr_start = (
        lr_start_token_id
        if lr_start_token_id is not None
        else tok_ids["lr_start_token_id"]
    )
    lr_end = (
        lr_end_token_id
        if lr_end_token_id is not None
        else tok_ids["lr_end_token_id"]
    )
    return build_latent_free_sample_kwargs(
        tokenizer,
        think_budget=think_budget,
        num_latent_steps=num_latent_steps,
        lr_start_token_id=lr_start_token_id,
        lr_end_token_id=lr_end_token_id,
        force_lr_start_first_token=True,
    )

def _engine_compute_dtype(engine: StreamingInferenceEngine) -> torch.dtype:
    """Compute dtype for latent hidden-state tensors (GraphDecoder holds this)."""
    return engine.decoder.dtype


def _graph_decode_logits(
    engine: StreamingInferenceEngine,
    next_token: torch.Tensor,
    cur_pos_ids: torch.Tensor,
) -> torch.Tensor:
    """``GraphDecoder.step`` returns ``[B, 1, V]``; latent path uses ``[B, V]``."""
    logits = engine.decoder.step(next_token, cur_pos_ids)
    if logits.ndim == 3:
        logits = logits[:, -1, :]
    return logits


def _eager_forward_one(
    engine: StreamingInferenceEngine,
    *,
    input_ids: Optional[torch.Tensor] = None,
    inputs_embeds: Optional[torch.Tensor] = None,
    position_ids: torch.Tensor,
    need_hidden: bool = True,
):
    out = engine.model(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        past_key_values=engine.decoder.cache,
        use_cache=True,
        attn_cache_seqlens=engine.decoder.cache_seqlens,
        output_hidden_states=need_hidden,
    )
    if need_hidden:
        last_hidden = out.hidden_states[-1][:, -1, :].contiguous()
    else:
        last_hidden = out.logits.new_zeros((out.logits.shape[0], 0))
    logits = out.logits
    if logits.ndim == 3:
        logits = logits[:, -1, :]
    return logits, last_hidden


def _model_hidden_size(engine: StreamingInferenceEngine) -> int:
    cfg = engine.model.config
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
        return int(text_cfg.hidden_size)
    raise AttributeError("Cannot resolve hidden_size from model config.")


def _cache_snapshot(engine: StreamingInferenceEngine) -> dict:
    cache = engine.decoder.cache
    return {
        "k": [t.clone() for t in cache.k_cache],
        "v": [t.clone() for t in cache.v_cache],
        "seqlens": cache.cache_seqlens.clone(),
    }


def _cache_restore_except(engine: StreamingInferenceEngine, snap: dict, keep_idx: int) -> None:
    """Undo KV writes for all batch rows except *keep_idx* (used for partial latent rows)."""
    cache = engine.decoder.cache
    bsz = int(cache.batch_size)
    for layer_i, k_layer in enumerate(cache.k_cache):
        k_snap = snap["k"][layer_i]
        v_snap = snap["v"][layer_i]
        for b in range(bsz):
            if b == keep_idx:
                continue
            k_layer[b].copy_(k_snap[b])
            cache.v_cache[layer_i][b].copy_(v_snap[b])
    for b in range(bsz):
        if b == keep_idx:
            continue
        cache.cache_seqlens[:, b] = snap["seqlens"][:, b]


def _save_kv_write_slots(
    engine: StreamingInferenceEngine, exclude_idx: int
) -> tuple[list[list], list[list], torch.Tensor]:
    """Save only the KV slot at each non-active row's write position (the position
    that ``cache.update`` will overwrite during the next forward)."""
    cache = engine.decoder.cache
    bsz = cache.batch_size
    n_layers = len(cache.k_cache)
    write_pos = cache.cache_seqlens.clone()  # [n_layers, bsz]
    saved_k: list[list] = []
    saved_v: list[list] = []
    for li in range(n_layers):
        k_slots: list = []
        v_slots: list = []
        for b in range(bsz):
            if b == exclude_idx:
                k_slots.append(None)
                v_slots.append(None)
                continue
            p = int(write_pos[li, b].item())
            k_slots.append(cache.k_cache[li][b, :, p, :].clone())  # [num_heads, head_dim]
            v_slots.append(cache.v_cache[li][b, :, p, :].clone())
        saved_k.append(k_slots)
        saved_v.append(v_slots)
    return saved_k, saved_v, write_pos


def _restore_kv_write_slots(
    engine: StreamingInferenceEngine,
    exclude_idx: int,
    saved_k: list[list],
    saved_v: list[list],
    write_pos: torch.Tensor,
) -> None:
    """Undo KV writes for all batch rows except *exclude_idx* by restoring
    only the single slot that was overwritten, and resetting seqlens."""
    cache = engine.decoder.cache
    bsz = cache.batch_size
    n_layers = len(cache.k_cache)
    for li in range(n_layers):
        for b in range(bsz):
            if b == exclude_idx:
                continue
            p = int(write_pos[li, b].item())
            cache.k_cache[li][b, :, p, :] = saved_k[li][b]
            cache.v_cache[li][b, :, p, :] = saved_v[li][b]
        # Restore seqlens for all rows, then fix the active row
        cache.cache_seqlens[li] = write_pos[li]
    # The active row's seqlen should have been incremented by 1 during forward
    for li in range(n_layers):
        cache.cache_seqlens[li, exclude_idx] = write_pos[li, exclude_idx] + 1


def _run_latent_chain_full_batch(
    engine: StreamingInferenceEngine,
    next_token: torch.Tensor,
    cur_pos_ids: torch.Tensor,
    *,
    num_latent_steps: int,
    lr_end_id: int,
    force_lr_end_after_latent: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Latent recurrence on the full engine batch (``B == engine.batch_size``).

    Returns:
        ``(logits, next_token, pos, latent_hiddens)``
        - ``latent_hiddens``: list of K tensors each ``[B, H]`` — the input hidden state
          fed into each latent step (rollout artefacts for GRPO training).
    """
    compute_dtype = _engine_compute_dtype(engine)
    tok = next_token
    pos = cur_pos_ids.clone()
    # Incremental timing: eager first forward (token_id → hidden) vs graph steps.
    _time_chain = getattr(engine, "_time_latent_chain", False)
    _eager_ms = 0.0
    _graph_steps_ms: List[float] = []
    _first_used_graph = False
    # First forward: token_id → hidden. Prefer the dedicated graph when captured;
    # fall back to eager otherwise.
    if getattr(engine.decoder, "token_hidden_captured", False):
        if _time_chain:
            torch.cuda.synchronize()
            _t0 = time.perf_counter()
        logits_3d, h_3d = engine.decoder.step_token_hidden(tok, pos)
        if _time_chain:
            torch.cuda.synchronize()
            _eager_ms = (time.perf_counter() - _t0) * 1000.0
        _first_used_graph = True
        logits_row = logits_3d[:, -1, :] if logits_3d.ndim == 3 else logits_3d
        latent_input = (h_3d[:, 0, :] if h_3d.ndim == 3 else h_3d).to(dtype=compute_dtype)
    else:
        if _time_chain:
            torch.cuda.synchronize()
            _t0 = time.perf_counter()
        logits_row, latent_input = _eager_forward_one(
            engine, input_ids=tok, position_ids=pos
        )
        if _time_chain:
            torch.cuda.synchronize()
            _eager_ms = (time.perf_counter() - _t0) * 1000.0
        latent_input = latent_input.to(dtype=compute_dtype)
        latent_input = apply_latent_norm(engine.model, latent_input)
    pos = pos + 1
    latent_hiddens: list[torch.Tensor] = []
    _collect = getattr(engine, "_collect_latent_hiddens", False)
    for latent_step in range(num_latent_steps):
        if _collect:
            latent_hiddens.append(latent_input.detach().cpu())
        if engine.decoder.embeds_captured:
            if _time_chain:
                torch.cuda.synchronize()
                _gs_t0 = time.perf_counter()
            logits_3d, h_3d = engine.decoder.step_embeds(
                latent_input.unsqueeze(1), pos
            )
            if _time_chain:
                torch.cuda.synchronize()
                _graph_steps_ms.append((time.perf_counter() - _gs_t0) * 1000.0)
            logits_row = logits_3d[:, -1, :] if logits_3d.ndim == 3 else logits_3d
            h = h_3d[:, 0, :] if h_3d.ndim == 3 else h_3d
        else:
            logits_row, h = _eager_forward_one(
                engine, inputs_embeds=latent_input.unsqueeze(1), position_ids=pos
            )
            h = apply_latent_norm(engine.model, h)
        pos = pos + 1
        if latent_step + 1 < num_latent_steps:
            latent_input = h
    if _time_chain:
        engine._last_latent_chain_timing = {
            "eager_ms": _eager_ms,
            "graph_steps_ms": _graph_steps_ms,
            "k_steps": int(num_latent_steps),
            "used_graph": bool(engine.decoder.embeds_captured),
            "first_used_graph": _first_used_graph,
        }
    out_next = next_token.clone()
    if force_lr_end_after_latent:
        out_next.fill_(int(lr_end_id))
    return logits_row, out_next, pos, latent_hiddens


def _run_latent_chain_isolated_row(
    engine: StreamingInferenceEngine,
    idx: int,
    next_token: torch.Tensor,
    cur_pos_ids: torch.Tensor,
    *,
    num_latent_steps: int,
    lr_end_id: int,
    force_lr_end_after_latent: bool,
) -> torch.Tensor:
    """
    Latent chain for one batch row when other rows are not in the latent path.

    Each eager forward uses the full batch tensors (KV cache is fixed ``B``), then
    restores non-active rows from a snapshot so their cache stays unchanged.
    """
    batch_size = int(next_token.shape[0])
    hidden_size = _model_hidden_size(engine)
    compute_dtype = _engine_compute_dtype(engine)
    device = next_token.device

    pos = cur_pos_ids.clone()

    saved_k, saved_v, write_pos = _save_kv_write_slots(engine, exclude_idx=idx)
    logits_full, latent_input_full = _eager_forward_one(
        engine, input_ids=next_token, position_ids=pos
    )
    _restore_kv_write_slots(engine, exclude_idx=idx, saved_k=saved_k, saved_v=saved_v, write_pos=write_pos)
    logits_row = logits_full[idx]
    latent_input = apply_latent_norm(
        engine.model,
        latent_input_full[idx : idx + 1].to(dtype=compute_dtype),
    )
    pos[idx : idx + 1] = pos[idx : idx + 1] + 1

    for _ in range(num_latent_steps):
        emb_full = torch.zeros(
            (batch_size, 1, hidden_size), device=device, dtype=compute_dtype
        )
        emb_full[idx : idx + 1] = latent_input.unsqueeze(1)
        saved_k, saved_v, write_pos = _save_kv_write_slots(engine, exclude_idx=idx)
        logits_full, h_full = _eager_forward_one(
            engine, inputs_embeds=emb_full, position_ids=pos
        )
        _restore_kv_write_slots(engine, exclude_idx=idx, saved_k=saved_k, saved_v=saved_v, write_pos=write_pos)
        logits_row = logits_full[idx]
        latent_input = apply_latent_norm(
            engine.model,
            h_full[idx : idx + 1].to(dtype=compute_dtype),
        )
        pos[idx : idx + 1] = pos[idx : idx + 1] + 1

    cur_pos_ids[idx : idx + 1] = pos[idx : idx + 1]
    return logits_row


def _run_latent_chain_rows(
    engine: StreamingInferenceEngine,
    row_mask: torch.Tensor,
    next_token: torch.Tensor,
    cur_pos_ids: torch.Tensor,
    *,
    num_latent_steps: int,
    lr_end_id: int,
    force_lr_end_after_latent: bool,
) -> tuple[torch.Tensor, torch.Tensor, bool, list[torch.Tensor]]:
    """
    Run coconut-style latent recurrence on rows where *row_mask* is True.

    Returns:
        logits: [B, vocab] with updated rows; untouched rows are zeros.
        next_token: [B, 1] with forced ``lr_end`` on latent rows when configured.
        any_latent: whether any row ran the chain this step.
        latent_hiddens: list of K tensors each [B, H] (CPU, detached) or empty.
    """
    device = next_token.device
    batch_size = next_token.shape[0]
    vocab = engine.model.config.vocab_size
    logits_out = torch.zeros(
        (batch_size, vocab), device=device, dtype=torch.float32
    )
    out_next = next_token.clone()
    row_indices = row_mask.nonzero(as_tuple=True)[0]
    if row_indices.numel() == 0:
        return logits_out, out_next, False, []

    if int(row_indices.numel()) == batch_size:
        logits_b, out_next, pos_new, latent_hiddens = _run_latent_chain_full_batch(
            engine,
            next_token,
            cur_pos_ids,
            num_latent_steps=num_latent_steps,
            lr_end_id=lr_end_id,
            force_lr_end_after_latent=force_lr_end_after_latent,
        )
        cur_pos_ids.copy_(pos_new)
        logits_out.copy_(logits_b.to(dtype=logits_out.dtype))
        return logits_out, out_next, True, latent_hiddens

    for idx in row_indices.tolist():
        logits_row = _run_latent_chain_isolated_row(
            engine,
            int(idx),
            next_token,
            cur_pos_ids,
            num_latent_steps=num_latent_steps,
            lr_end_id=lr_end_id,
            force_lr_end_after_latent=force_lr_end_after_latent,
        )
        logits_out[idx] = logits_row.to(dtype=logits_out.dtype)
        if force_lr_end_after_latent:
            out_next[int(idx), 0] = int(lr_end_id)

    return logits_out, out_next, True, []


@torch.inference_mode()
def generate_with_latent_streaming(
    engine: StreamingInferenceEngine,
    *,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    num_generations: int = 1,
    max_new_tokens: int = 128,
    top_k: int = 50,
    top_p: float = 0.95,
    temperature: float = 1.0,
    repetition_penalty: float = 1.0,
    adjust_position_ids: bool = True,
    sample: Optional[Callable[..., torch.Tensor]] = None,
    sample_kwargs: Optional[dict] = None,
    num_latent_steps: int = 0,
    lr_start_token_id: Optional[int] = None,
    lr_end_token_id: Optional[int] = None,
    force_lr_end_after_latent: bool = True,
    force_lr_start_first_token: bool = False,
) -> List[torch.Tensor]:
    """
    Same contract as :meth:`StreamingInferenceEngine.generate`, plus latent reasoning.

    When ``num_latent_steps > 0`` and both boundary token ids are set, any decode step
    whose input token is ``lr_start_token_id`` runs ``num_latent_steps`` extra forward
    passes using coconut-style latent recurrence:
    step-0 latent input starts from the eager-forward last hidden state of
    ``<latent_think>``, and each subsequent latent input reuses previous step's
    last hidden state. KV grows by
    ``1 + num_latent_steps`` before the closing boundary token (e.g. ``</think>`` when
    aligned with explicit thinking) is applied.

    Per-sequence latent triggering: any row whose previous token equals
    ``lr_start_token_id`` runs the latent chain independently (GRPO ``group_size>1`` safe).

    When ``force_lr_start_first_token`` is True, step 0 is set to ``lr_start_token_id``
    (training-aligned: every assistant chunk opens with ``<latent_think>``).
    """
    latent_active = (
        num_latent_steps > 0
        and lr_start_token_id is not None
        and lr_end_token_id is not None
    )
    if not latent_active:
        # Call base generate directly — outer StreamingWindowInferenceEngineLatent.generate()
        # already did video detection + eviction + will record windows.
        return StreamingInferenceEngine.generate(
            engine,
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            num_generations=num_generations,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            adjust_position_ids=adjust_position_ids,
            sample=sample,
            sample_kwargs=sample_kwargs,
        ), []

    input_bsz = input_ids.shape[0]
    effective_bsz = input_bsz * num_generations
    assert effective_bsz == engine.batch_size, (
        f"Total batch size ({effective_bsz}) must strictly match initialized batch size ({engine.batch_size})."
    )

    position_ids = engine._process_position_ids(
        input_ids=input_ids,
        position_ids=position_ids,
        num_generations=num_generations,
        adjust_position_ids=adjust_position_ids,
    )

    logits = engine.prefill(
        input_ids=input_ids,
        num_generations=num_generations,
        position_ids=position_ids,
        attention_mask=attention_mask,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
    )

    full_tokens = torch.full(
        (effective_bsz, max_new_tokens + 1),
        engine.pad_token_id,
        dtype=torch.long,
        device=engine.device,
    )
    valid_token_lens = torch.zeros(effective_bsz, dtype=torch.long, device=engine.device)

    next_token = engine.sample_one_step(
        logits=logits,
        repetition_penalty=repetition_penalty,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        step=0,
        generated_tokens=full_tokens,
        generated_length=valid_token_lens,
        sample=sample,
        sample_kwargs=sample_kwargs,
    )
    lr_start_id = int(lr_start_token_id)
    lr_end_id = int(lr_end_token_id)
    next_token = _apply_force_lr_start_first_token(
        next_token,
        force_lr_start_first_token=bool(force_lr_start_first_token),
        latent_active=latent_active,
        lr_start_id=lr_start_id,
        batch_size=effective_bsz,
        device=engine.device,
    )
    full_tokens[:, 0] = next_token.squeeze(-1)
    valid_token_lens += 1

    finished = torch.isin(next_token.squeeze(-1), engine.eos_token_ids)
    eos_encoded = torch.zeros((effective_bsz,), dtype=torch.bool, device=engine.device)
    cur_pos_ids = engine._get_next_position_ids(position_ids).unsqueeze(1)

    all_latent_hiddens: list[list[torch.Tensor]] = []

    for step in range(1, max_new_tokens + 1):
        prev_tok = next_token.squeeze(-1)
        latent_rows = latent_active & (prev_tok == lr_start_id)
        all_latent_step = bool(latent_rows.all().item())
        skip_pos_increment_at_end = False

        if latent_rows.any():
            logits, next_token, _, step_hiddens = _run_latent_chain_rows(
                engine,
                latent_rows,
                next_token,
                cur_pos_ids,
                num_latent_steps=num_latent_steps,
                lr_end_id=lr_end_id,
                force_lr_end_after_latent=force_lr_end_after_latent,
            )
            if step_hiddens:
                all_latent_hiddens.append(step_hiddens)
            if all_latent_step:
                skip_pos_increment_at_end = True
            else:
                logits_dec = _graph_decode_logits(engine, next_token, cur_pos_ids)
                logits[~latent_rows] = logits_dec[~latent_rows].to(
                    dtype=logits.dtype
                )
        else:
            logits = _graph_decode_logits(engine, next_token, cur_pos_ids).to(
                dtype=torch.float32
            )

        if step < max_new_tokens:
            sk = sample_kwargs or {}
            resp_id = sk.get("response_token_id")
            force_plain_eos = step == max_new_tokens - 1
            if (
                force_plain_eos
                and _must_answer_now(sk)
                and resp_id is not None
                and not _all_rows_have_token(full_tokens, step, int(resp_id))
            ):
                force_plain_eos = False

            if force_plain_eos:
                next_token = torch.full(
                    (effective_bsz, 1),
                    engine.primary_eos_token_id,
                    dtype=torch.long,
                    device=engine.device,
                )
            elif all_latent_step and force_lr_end_after_latent:
                pass
            else:
                next_token = engine.sample_one_step(
                    logits=logits,
                    repetition_penalty=repetition_penalty,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    step=step,
                    generated_tokens=full_tokens,
                    generated_length=valid_token_lens,
                    sample=sample,
                    sample_kwargs=sample_kwargs,
                )
            full_tokens[:, step] = torch.where(
                finished,
                engine.pad_token_id,
                next_token.squeeze(-1),
            )
            valid_token_lens += ~finished

        engine.decoder.cache.adjust_seqlens(
            torch.where(
                eos_encoded,
                torch.tensor(-1, dtype=torch.int32, device=engine.device),
                torch.tensor(0, dtype=torch.int32, device=engine.device),
            ),
            layer_idx=None,
        )
        if skip_pos_increment_at_end:
            pass
        else:
            cur_pos_ids = cur_pos_ids + (~eos_encoded).long().unsqueeze(1)
        eos_encoded |= finished
        finished |= torch.isin(next_token.squeeze(-1), engine.eos_token_ids)
        if eos_encoded.all():
            break

    assert eos_encoded.all(), (
        "All sequences should end with <eos> and store it in kv_cache for multi-turn streaming."
    )
    engine.next_start_pos = cur_pos_ids.detach().clone()
    generated_tokens = [
        full_tokens[i, :length]
        for i, length in enumerate(valid_token_lens.tolist())
    ]
    return generated_tokens, all_latent_hiddens


class StreamingInferenceEngineLatent(StreamingInferenceEngine):
    """Drop-in :class:`StreamingInferenceEngine` with optional latent reasoning kwargs."""

    @torch.inference_mode()
    def generate(
        self,
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        num_generations: int = 1,
        max_new_tokens: int = 128,
        top_k: int = 50,
        top_p: float = 0.95,
        temperature: float = 1.0,
        repetition_penalty: float = 1.0,
        adjust_position_ids: bool = True,
        sample: Optional[Callable[..., torch.Tensor]] = None,
        sample_kwargs: Optional[dict] = None,
        num_latent_steps: int = 0,
        lr_start_token_id: Optional[int] = None,
        lr_end_token_id: Optional[int] = None,
        force_lr_end_after_latent: bool = True,
        force_lr_start_first_token: bool = False,
    ) -> List[torch.Tensor]:
        generated_tokens, latent_hiddens = generate_with_latent_streaming(
            self,
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            num_generations=num_generations,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            adjust_position_ids=adjust_position_ids,
            sample=sample,
            sample_kwargs=sample_kwargs,
            num_latent_steps=num_latent_steps,
            lr_start_token_id=lr_start_token_id,
            lr_end_token_id=lr_end_token_id,
            force_lr_end_after_latent=force_lr_end_after_latent,
            force_lr_start_first_token=force_lr_start_first_token,
        )
        self._last_latent_hiddens = latent_hiddens
        return generated_tokens


class StreamingWindowInferenceEngineLatent(StreamingWindowInferenceEngine):
    """
    Video sliding-window eviction (:class:`StreamingWindowInferenceEngine`) plus latent
    reasoning (:func:`generate_with_latent_streaming`).
    """

    @torch.inference_mode()
    def generate(
        self,
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        num_generations: int = 1,
        max_new_tokens: int = 128,
        top_k: int = 50,
        top_p: float = 0.95,
        temperature: float = 1.0,
        repetition_penalty: float = 1.0,
        adjust_position_ids: bool = True,
        sample: Optional[Callable[..., torch.Tensor]] = None,
        sample_kwargs: Optional[dict] = None,
        num_latent_steps: int = 0,
        lr_start_token_id: Optional[int] = None,
        lr_end_token_id: Optional[int] = None,
        force_lr_end_after_latent: bool = True,
        force_lr_start_first_token: bool = False,
    ) -> List[torch.Tensor]:
        effective_bsz = input_ids.shape[0] * num_generations
        num_vt, first_pos = self._detect_video_tokens(input_ids, num_generations)
        self._maybe_evict()
        cache_lens_before = self.decoder.cache_seqlens[0, :effective_bsz].clone()

        generated_tokens, latent_hiddens = generate_with_latent_streaming(
            self,
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            num_generations=num_generations,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            adjust_position_ids=adjust_position_ids,
            sample=sample,
            sample_kwargs=sample_kwargs,
            num_latent_steps=num_latent_steps,
            lr_start_token_id=lr_start_token_id,
            lr_end_token_id=lr_end_token_id,
            force_lr_end_after_latent=force_lr_end_after_latent,
            force_lr_start_first_token=force_lr_start_first_token,
        )
        self._last_latent_hiddens = latent_hiddens

        if num_vt.any():
            self._record_video_windows(cache_lens_before, num_vt, first_pos)
        return generated_tokens
