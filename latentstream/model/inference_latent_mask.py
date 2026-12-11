"""
Streaming latent inference with **training-aligned** attention masks (GC-design flex).

Video visibility in the sliding window is enforced only by physical KV eviction on
:class:`~latentstream.model.inference.StreamingWindowInferenceEngine` (width
``video_flex_window_size``, default :data:`~latentstream.model.DEFAULT_VIDEO_FLEX_WINDOW_SIZE`
= 3). Mask builders treat all **remaining** video keys as visible; they do not apply an
extra per-chunk video window in attention.

Non-video rules (prompt / latent step / query / response / answer) follow
``streaming_latent_train_gc_flex`` stage1/stage2 visibility.

Use :func:`create_streaming_window_engine_latent` with ``attention_mode="training_strict"``.
Default ``attention_mode="causal"`` delegates to :mod:`latentstream.model.inference_latent`
(full causal + eviction, CUDA-graph decode).

Speed (vs ``attention_mode=causal``):

- Causal uses FlashAttention KV + CUDA-graph decode; strict uses eager forwards with
  dense masks whenever visibility ≠ full causal (latent K-steps, ``</think>``,
  answer-phase decode).
- Decode steps whose strict mask equals causal on cache (e.g. ``<silent>``) automatically
  use the same FlashAttention KV path.
- ``STREAMING_LATENT_STRICT_LATENT_CAUSAL=1``: opt-in — skip strict masks on K-steps only
  (misaligned with training).
"""

from __future__ import annotations

import os
from typing import Callable, List, Literal, Optional, Union

import torch

from latentstream.model.inference import StreamingInferenceEngine, StreamingWindowInferenceEngine
from latentstream.model.inference_latent import (
    _all_rows_have_token,
    _apply_force_lr_start_first_token,
    _engine_compute_dtype,
    _must_answer_now,
)
from latentstream.model.latent_norm import apply_latent_norm
from latentstream.model.streaming_latent_layout import (
    KIND_PROMPT,
    KIND_VIDEO,
    KIND_LATENT,
    KIND_QUERY,
    KIND_RESPONSE,
    KIND_ANSWER,
    KIND_PAD,
)

ATTENTION_MODE_CAUSAL: Literal["causal"] = "causal"
ATTENTION_MODE_TRAINING_STRICT: Literal["training_strict"] = "training_strict"
AttentionMode = Literal["causal", "training_strict"]

_META_KIND_PROMPT = KIND_PROMPT
_META_KIND_VIDEO = KIND_VIDEO
_META_KIND_LATENT = KIND_LATENT
_META_KIND_QUERY = KIND_QUERY
_META_KIND_RESPONSE = KIND_RESPONSE
_META_KIND_ANSWER = KIND_ANSWER
_KIND_PAD = KIND_PAD


def resolve_attention_mode(mode: Optional[str] = None) -> AttentionMode:
    """Resolve attention mode from argument or ``STREAMING_LATENT_INFERENCE_MASK`` env."""
    if mode is not None:
        m = mode.strip().lower()
    else:
        m = os.environ.get("STREAMING_LATENT_INFERENCE_MASK", "0").strip().lower()
        if m in ("1", "true", "yes"):
            return ATTENTION_MODE_TRAINING_STRICT
        return ATTENTION_MODE_CAUSAL
    if m in (ATTENTION_MODE_CAUSAL, "default", "graph"):
        return ATTENTION_MODE_CAUSAL
    if m in (ATTENTION_MODE_TRAINING_STRICT, "strict", "mask", "training"):
        return ATTENTION_MODE_TRAINING_STRICT
    raise ValueError(
        f"Unknown attention_mode {mode!r}; use {ATTENTION_MODE_CAUSAL!r} or "
        f"{ATTENTION_MODE_TRAINING_STRICT!r}."
    )


def _meta_capacity(engine: StreamingInferenceEngine) -> int:
    return int(getattr(engine, "_latent_meta_capacity", max(4096, engine.decoder.max_len)))


def _ensure_latent_meta_state(engine: StreamingInferenceEngine) -> None:
    if hasattr(engine, "_latent_cache_meta"):
        return
    bsz = int(engine.batch_size)
    cap = max(4096, int(engine.decoder.max_len))
    device = engine.device
    engine._latent_meta_capacity = cap
    engine._latent_cache_meta = [[] for _ in range(bsz)]
    engine._latent_meta_kinds = torch.full((bsz, cap), _KIND_PAD, dtype=torch.long, device=device)
    engine._latent_meta_chunks = torch.full((bsz, cap), -1, dtype=torch.long, device=device)
    engine._latent_meta_steps = torch.full((bsz, cap), -1, dtype=torch.long, device=device)
    engine._latent_meta_len = torch.zeros((bsz,), dtype=torch.long, device=device)
    engine._latent_chunk_ids = torch.full((bsz,), -1, dtype=torch.long, device=device)
    engine._latent_active_chunk_ids = torch.full(
        (bsz,), -1, dtype=torch.long, device=device
    )
    engine._latent_answer_phase = torch.zeros(
        (bsz,), dtype=torch.bool, device=device
    )


def _reset_latent_meta_state(engine: StreamingInferenceEngine) -> None:
    for attr in (
        "_latent_cache_meta",
        "_latent_meta_kinds",
        "_latent_meta_chunks",
        "_latent_meta_steps",
        "_latent_meta_len",
        "_latent_meta_capacity",
        "_latent_chunk_ids",
        "_latent_active_chunk_ids",
        "_latent_answer_phase",
    ):
        if hasattr(engine, attr):
            delattr(engine, attr)


def _grow_meta_capacity(engine: StreamingInferenceEngine) -> None:
    old_cap = _meta_capacity(engine)
    new_cap = old_cap * 2
    bsz = int(engine.batch_size)
    device = engine.device
    nk = torch.full((bsz, new_cap), _KIND_PAD, dtype=torch.long, device=device)
    nc = torch.full((bsz, new_cap), -1, dtype=torch.long, device=device)
    ns = torch.full((bsz, new_cap), -1, dtype=torch.long, device=device)
    nk[:, :old_cap] = engine._latent_meta_kinds
    nc[:, :old_cap] = engine._latent_meta_chunks
    ns[:, :old_cap] = engine._latent_meta_steps
    engine._latent_meta_kinds = nk
    engine._latent_meta_chunks = nc
    engine._latent_meta_steps = ns
    engine._latent_meta_capacity = new_cap


def _truncate_meta_to_cache(engine: StreamingInferenceEngine) -> None:
    _ensure_latent_meta_state(engine)
    cache_lens = engine.decoder.cache_seqlens[0].to(dtype=torch.long)
    for b in range(int(engine.batch_size)):
        cache_len = int(cache_lens[b].item())
        seq = engine._latent_cache_meta[b]
        if len(seq) > cache_len:
            del seq[cache_len:]
        if int(engine._latent_meta_len[b].item()) > cache_len:
            engine._latent_meta_len[b] = cache_len


def _append_meta_row(
    engine: StreamingInferenceEngine,
    b: int,
    *,
    kind: int,
    chunk_id: int,
    latent_step: int,
) -> None:
    pos = int(engine._latent_meta_len[b].item())
    cap = _meta_capacity(engine)
    if pos >= cap:
        _grow_meta_capacity(engine)
    engine._latent_meta_kinds[b, pos] = int(kind)
    engine._latent_meta_chunks[b, pos] = int(chunk_id)
    engine._latent_meta_steps[b, pos] = int(latent_step)
    engine._latent_meta_len[b] = pos + 1
    engine._latent_cache_meta[b].append(
        {
            "kind": int(kind),
            "chunk_id": int(chunk_id),
            "latent_step": int(latent_step),
        }
    )


def _append_meta_rows_batch(
    engine: StreamingInferenceEngine,
    *,
    batch_indices: torch.Tensor,
    kind: int,
    latent_step: int = -1,
) -> None:
    """Vectorized metadata append for multiple batch rows (same kind / latent_step)."""
    _ensure_latent_meta_state(engine)
    if batch_indices.numel() == 0:
        return
    idx = batch_indices.to(dtype=torch.long, device=engine.device).reshape(-1)
    bsz = int(idx.numel())
    pos = engine._latent_meta_len[idx]
    cap = _meta_capacity(engine)
    if int(pos.max().item()) >= cap:
        _grow_meta_capacity(engine)
    chunk_ids = engine._latent_active_chunk_ids[idx]
    engine._latent_meta_kinds[idx, pos] = int(kind)
    engine._latent_meta_chunks[idx, pos] = chunk_ids
    engine._latent_meta_steps[idx, pos] = int(latent_step)
    engine._latent_meta_len[idx] = pos + 1
    for i in range(bsz):
        b = int(idx[i].item())
        engine._latent_cache_meta[b].append(
            {
                "kind": int(kind),
                "chunk_id": int(chunk_ids[i].item()),
                "latent_step": int(latent_step),
            }
        )


def _cache_has_answer_kind(engine: StreamingInferenceEngine) -> bool:
    _ensure_latent_meta_state(engine)
    max_len = int(engine._latent_meta_len.max().item())
    if max_len <= 0:
        return False
    kinds = engine._latent_meta_kinds[:, :max_len]
    return bool((kinds == _META_KIND_ANSWER).any().item())


def _strict_mask_equals_causal(
    allowed: torch.Tensor,
    cache_lens: torch.Tensor,
) -> bool:
    """True when strict key mask matches full causal visibility on cached prefix."""
    if allowed.numel() == 0:
        return True
    cols = torch.arange(allowed.shape[1], device=allowed.device, dtype=torch.long).unsqueeze(0)
    causal = cols <= cache_lens.unsqueeze(1)
    return bool((allowed.bool() == causal).all().item())


def _attention_mask_for_strict_forward(
    engine: StreamingInferenceEngine,
    allowed: torch.Tensor,
    *,
    allow_causal_fastpath: bool,
) -> Optional[torch.Tensor]:
    """Use FlashAttention KV (causal) when strict mask equals causal on cache."""
    if not allow_causal_fastpath or _cache_has_answer_kind(engine):
        return allowed
    cache_lens = engine.decoder.cache_seqlens[0].to(dtype=torch.long, device=allowed.device)
    if _strict_mask_equals_causal(allowed, cache_lens):
        return None
    return allowed


def _strict_latent_steps_use_causal() -> bool:
    """Opt-in fast latent K-steps (causal). Default keeps training-aligned strict masks."""
    return os.environ.get("STREAMING_LATENT_STRICT_LATENT_CAUSAL", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _build_allowed_keys_mask_vectorized(
    engine: StreamingInferenceEngine,
    *,
    query_kinds: Optional[torch.Tensor] = None,
    latent_step: Optional[int] = None,
) -> torch.Tensor:
    """Build ``[B, max_cache_len+1]`` key mask for the current decode query (vectorized)."""
    _ensure_latent_meta_state(engine)
    device = engine.device
    bsz = int(engine.batch_size)
    cache_lens = engine.decoder.cache_seqlens[0].to(dtype=torch.long)
    max_len = int(cache_lens.max().item()) + 1 if cache_lens.numel() else 1
    cap = _meta_capacity(engine)
    key_len = min(max_len, cap)
    k_idx = torch.arange(key_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    valid_k = k_idx < cache_lens.unsqueeze(1)

    k_kind = engine._latent_meta_kinds[:, :key_len]
    k_chunk = engine._latent_meta_chunks[:, :key_len]
    k_step = engine._latent_meta_steps[:, :key_len]
    meta_len = engine._latent_meta_len.unsqueeze(1)
    valid_meta = k_idx < meta_len

    q_chunk = engine._latent_active_chunk_ids.to(dtype=torch.long).unsqueeze(1)
    if latent_step is not None:
        q_kind = torch.full((bsz,), _META_KIND_LATENT, dtype=torch.long, device=device)
        r = int(latent_step)
        k_latent_ok = (k_chunk == q_chunk) & (k_step <= r)
        k_latent_ok = k_latent_ok | ((k_chunk < q_chunk) & (k_step <= r))
        allowed = valid_k & valid_meta & (
            (k_kind == _META_KIND_PROMPT)
            | (k_kind == _META_KIND_VIDEO)
            | ((k_kind == _META_KIND_QUERY) & (k_chunk <= q_chunk))
            | ((k_kind == _META_KIND_LATENT) & k_latent_ok)
        )
    else:
        assert query_kinds is not None
        q_kind = query_kinds.to(device=device, dtype=torch.long).unsqueeze(1)
        k_prompt = k_kind == _META_KIND_PROMPT
        k_video = k_kind == _META_KIND_VIDEO
        k_latent = k_kind == _META_KIND_LATENT
        k_query = k_kind == _META_KIND_QUERY
        k_response = k_kind == _META_KIND_RESPONSE
        k_answer = k_kind == _META_KIND_ANSWER
        k_chunk_le_q = k_chunk <= q_chunk

        is_response = q_kind == _META_KIND_RESPONSE
        is_query = q_kind == _META_KIND_QUERY
        is_answer = q_kind == _META_KIND_ANSWER

        _resp_blind = os.environ.get("STREAMING_LATENT_RESPONSE_BLIND", "0").strip()
        _resp_blind = _resp_blind not in ("0", "", "false", "False")

        allowed_query = k_prompt | k_video | (k_query & k_chunk_le_q)
        if _resp_blind:
            allowed_resp = (
                k_video
                | (k_latent & k_chunk_le_q)
                | (k_response & k_chunk_le_q)
            )
            allowed_answer = k_video | k_latent | k_response | k_answer
        else:
            allowed_resp = (
                k_prompt
                | k_video
                | (k_latent & k_chunk_le_q)
                | (k_query & k_chunk_le_q)
                | (k_response & k_chunk_le_q)
            )
            allowed_answer = k_prompt | k_video | k_latent | k_query | k_response | k_answer
        allowed = torch.where(
            is_response,
            allowed_resp,
            torch.where(is_query, allowed_query, torch.where(is_answer, allowed_answer, k_prompt)),
        )

    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    if key_len > 0:
        mask[:, :key_len] = allowed.to(dtype=torch.long)
    query_pos = cache_lens.clamp(min=0, max=max_len - 1)
    mask.scatter_(1, query_pos.unsqueeze(1), 1)
    return mask


def _append_prefill_metadata(
    engine: StreamingInferenceEngine,
    *,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> None:
    _ensure_latent_meta_state(engine)
    bsz = int(input_ids.shape[0])
    if attention_mask is None:
        valid = torch.ones_like(input_ids, dtype=torch.bool)
    else:
        valid = attention_mask > 0

    video_token_id = getattr(engine, "video_token_id", None)
    has_video_mask = None
    if video_token_id is not None:
        has_video_mask = (input_ids == int(video_token_id)) & valid

    for b in range(bsz):
        chunk_id = int(engine._latent_chunk_ids[b].item()) + 1
        engine._latent_chunk_ids[b] = chunk_id
        engine._latent_active_chunk_ids[b] = chunk_id
        engine._latent_answer_phase[b] = False
        row_valid = valid[b]
        row_ids = input_ids[b]
        row_video = has_video_mask[b] if has_video_mask is not None else None
        for t in range(int(row_ids.shape[0])):
            if not bool(row_valid[t].item()):
                continue
            if row_video is not None and bool(row_video[t].item()):
                _append_meta_row(
                    engine, b, kind=_META_KIND_VIDEO, chunk_id=chunk_id, latent_step=-1
                )
            else:
                _append_meta_row(
                    engine, b, kind=_META_KIND_PROMPT, chunk_id=-1, latent_step=-1
                )


def _append_generated_token_metadata_single(
    engine: StreamingInferenceEngine,
    *,
    batch_idx: int,
    kind: int,
    latent_step: int = -1,
) -> None:
    _ensure_latent_meta_state(engine)
    chunk_id = int(engine._latent_active_chunk_ids[batch_idx].item())
    _append_meta_row(
        engine,
        batch_idx,
        kind=kind,
        chunk_id=chunk_id,
        latent_step=latent_step,
    )


def _apply_window_eviction_to_metadata(
    engine: "StreamingWindowInferenceEngineLatentStrictAttn",
) -> None:
    if not hasattr(engine, "_latent_cache_meta"):
        return
    needs_evict = engine._window_count >= engine.video_flex_window_size
    if not needs_evict.any():
        return
    evict_starts = torch.where(needs_evict, engine._window_starts[:, 0], 0).tolist()
    evict_ends = torch.where(needs_evict, engine._window_ends[:, 0], 0).tolist()
    need = needs_evict.tolist()
    for b in range(engine.batch_size):
        if not need[b]:
            continue
        s, e = int(evict_starts[b]), int(evict_ends[b])
        if e > s:
            del engine._latent_cache_meta[b][s:e]
            n = int(engine._latent_meta_len[b].item())
            if s < n:
                span = e - s
                engine._latent_meta_kinds[b, s : n - span] = engine._latent_meta_kinds[b, e:n].clone()
                engine._latent_meta_chunks[b, s : n - span] = engine._latent_meta_chunks[b, e:n].clone()
                engine._latent_meta_steps[b, s : n - span] = engine._latent_meta_steps[b, e:n].clone()
                engine._latent_meta_len[b] = n - span


def _build_strict_latent_attention_mask(
    engine: StreamingInferenceEngine,
    *,
    latent_step: int,
) -> torch.Tensor:
    """Stage-1 latent query mask; video keys = all remaining after KV eviction."""
    return _build_allowed_keys_mask_vectorized(engine, latent_step=int(latent_step))


def _build_strict_stage2_attention_mask(
    engine: StreamingInferenceEngine,
    *,
    query_kinds: torch.Tensor,
) -> torch.Tensor:
    """Stage-2 decode mask; video keys = all remaining after KV eviction."""
    return _build_allowed_keys_mask_vectorized(engine, query_kinds=query_kinds)


def _infer_decode_query_kinds(
    engine: StreamingInferenceEngine,
    token_ids: torch.Tensor,
    *,
    lr_start_id: int,
    lr_end_id: int,
    response_token_id: Optional[int],
) -> torch.Tensor:
    _ensure_latent_meta_state(engine)
    tok = token_ids.squeeze(-1)
    kinds = torch.full(
        (token_ids.shape[0],), _META_KIND_RESPONSE, dtype=torch.long, device=token_ids.device
    )
    boundary = (tok == lr_start_id) | (tok == lr_end_id)
    kinds = torch.where(
        boundary, torch.full_like(kinds, _META_KIND_QUERY), kinds
    )
    if response_token_id is not None:
        is_response_tok = tok == int(response_token_id)
    else:
        is_response_tok = torch.zeros_like(boundary)
    kinds = torch.where(
        is_response_tok, torch.full_like(kinds, _META_KIND_RESPONSE), kinds
    )
    answer_phase = engine._latent_answer_phase.to(device=token_ids.device)
    kinds = torch.where(
        (~boundary) & (~is_response_tok) & answer_phase,
        torch.full_like(kinds, _META_KIND_ANSWER),
        kinds,
    )
    return kinds


def _update_answer_phase_state(
    engine: StreamingInferenceEngine,
    token_ids: torch.Tensor,
    *,
    lr_start_id: int,
    lr_end_id: int,
    response_token_id: Optional[int],
) -> None:
    _ensure_latent_meta_state(engine)
    tok = token_ids.squeeze(-1)
    boundary = (tok == lr_start_id) | (tok == lr_end_id)
    if response_token_id is not None:
        is_response_tok = tok == int(response_token_id)
    else:
        is_response_tok = torch.zeros_like(boundary)
    engine._latent_answer_phase = torch.where(
        boundary,
        torch.zeros_like(engine._latent_answer_phase),
        engine._latent_answer_phase,
    )
    engine._latent_answer_phase = torch.where(
        is_response_tok,
        torch.ones_like(engine._latent_answer_phase),
        engine._latent_answer_phase,
    )


def _build_prefill_attention_mask(
    *,
    engine: StreamingInferenceEngine,
    input_ids: torch.Tensor,
    current_attention_mask: Optional[torch.Tensor],
    current_seq_len: int,
) -> torch.Tensor:
    """Prefill type mask (prompt/video only). Video window = KV eviction only."""
    device = engine.device
    cache_lens = engine.decoder.cache_seqlens[0].to(dtype=torch.long, device=device)
    bsz = int(cache_lens.shape[0])
    _ensure_latent_meta_state(engine)
    if current_attention_mask is None:
        cur_mask = torch.ones((bsz, current_seq_len), dtype=torch.bool, device=device)
    else:
        cur_mask = current_attention_mask.to(device=device) > 0

    video_token_id = getattr(engine, "video_token_id", None)
    cur_kind = torch.full(
        (bsz, current_seq_len), _META_KIND_PROMPT, dtype=torch.long, device=device
    )
    if video_token_id is not None:
        cur_kind = torch.where(
            input_ids.to(device=device) == int(video_token_id),
            torch.full_like(cur_kind, _META_KIND_VIDEO),
            cur_kind,
        )

    t_len = int(current_seq_len)
    max_h = int(cache_lens.max().item()) if cache_lens.numel() else 0
    max_total = max_h + t_len
    if max_total == 0:
        return torch.zeros((bsz, 0), dtype=torch.long, device=device)

    k_col = torch.arange(max_total, device=device, dtype=torch.long).unsqueeze(0)
    h = cache_lens.unsqueeze(1)
    in_hist = k_col < h
    in_chunk = (k_col >= h) & (k_col < h + t_len)

    k_kind = torch.full((bsz, max_total), -1, dtype=torch.long, device=device)
    if max_h > 0:
        hist_cols = min(max_h, _meta_capacity(engine))
        k_kind[:, :hist_cols] = engine._latent_meta_kinds[:, :hist_cols]

    chunk_t = (k_col - h).clamp(min=0, max=max(t_len - 1, 0)).long()
    gathered = cur_kind.gather(1, chunk_t)
    valid_chunk_key = cur_mask.gather(1, chunk_t) & in_chunk
    k_kind = torch.where(
        in_hist,
        k_kind,
        torch.where(valid_chunk_key, gathered, torch.full_like(k_kind, -1)),
    )

    t_idx = torch.arange(t_len, device=device, dtype=torch.long).unsqueeze(0)
    q_abs = h + t_idx
    q_kind = cur_kind
    k_kind_q = k_kind.unsqueeze(1)
    q_kind_q = q_kind.unsqueeze(2)
    causal = k_col.unsqueeze(1) <= q_abs.unsqueeze(2)

    k_prompt = k_kind_q == _META_KIND_PROMPT
    k_video_ok = (k_kind_q == _META_KIND_PROMPT) | (k_kind_q == _META_KIND_VIDEO)
    allowed = torch.where(
        q_kind_q == _META_KIND_PROMPT,
        k_prompt,
        torch.where(q_kind_q == _META_KIND_VIDEO, k_video_ok, torch.zeros_like(causal)),
    )
    allowed = allowed & causal & cur_mask.unsqueeze(2)
    return allowed.any(dim=1).to(dtype=torch.long)


def _prefill_with_streaming_attention_mask(
    engine: StreamingInferenceEngine,
    *,
    input_ids: torch.Tensor,
    num_generations: int,
    position_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    pixel_values_videos: Optional[torch.Tensor],
    video_grid_thw: Optional[torch.Tensor],
    logits_to_keep: int = 1,
) -> torch.Tensor:
    (
        input_ids,
        attention_mask,
        pixel_values_videos,
        video_grid_thw,
    ) = engine._expand_inputs(
        input_ids,
        attention_mask,
        pixel_values_videos,
        video_grid_thw,
        num_generations,
    )
    if input_ids.shape[0] != engine.batch_size:
        raise ValueError(
            f"Input batch {input_ids.shape[0]} != engine batch {engine.batch_size}"
        )

    current_seq_len = int(input_ids.shape[1])
    full_attention_mask = _build_prefill_attention_mask(
        engine=engine,
        input_ids=input_ids,
        current_attention_mask=attention_mask,
        current_seq_len=current_seq_len,
    )
    logits = engine.model(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=full_attention_mask,
        past_key_values=engine.decoder.cache,
        use_cache=True,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        logits_to_keep=logits_to_keep,
        attn_cache_seqlens=engine.decoder.cache_seqlens,
    ).logits

    if attention_mask is not None:
        current_valid_lengths = attention_mask.sum(dim=1).to(
            dtype=torch.int32, device=input_ids.device
        )
        delta = current_valid_lengths - current_seq_len
        engine.decoder.cache.adjust_seqlens(delta, layer_idx=None)
    _append_prefill_metadata(engine, input_ids=input_ids, attention_mask=attention_mask)
    _truncate_meta_to_cache(engine)
    return logits


def _eager_forward_one(
    engine: StreamingInferenceEngine,
    *,
    input_ids: Optional[torch.Tensor] = None,
    inputs_embeds: Optional[torch.Tensor] = None,
    position_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    need_hidden: bool = True,
    allow_causal_fastpath: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if attention_mask is not None:
        attention_mask = _attention_mask_for_strict_forward(
            engine,
            attention_mask,
            allow_causal_fastpath=allow_causal_fastpath,
        )

    out = engine.model(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=engine.decoder.cache,
        use_cache=True,
        attn_cache_seqlens=engine.decoder.cache_seqlens,
        output_hidden_states=need_hidden,
    )
    if need_hidden:
        last_hidden = out.hidden_states[-1][:, -1, :].contiguous()
    else:
        last_hidden = out.logits[:, :0]
    logits = out.logits
    if logits.ndim == 3:
        logits = logits[:, -1, :]
    return logits, last_hidden


def _run_latent_chain_full_batch_mask(
    engine: StreamingInferenceEngine,
    next_token: torch.Tensor,
    cur_pos_ids: torch.Tensor,
    *,
    num_latent_steps: int,
    lr_end_id: int,
    force_lr_end_after_latent: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched latent chain with vectorized strict masks."""
    from latentstream.model.inference_latent import _engine_compute_dtype

    compute_dtype = _engine_compute_dtype(engine)
    device = next_token.device
    bsz = int(next_token.shape[0])
    qk = torch.full((bsz,), _META_KIND_QUERY, dtype=torch.long, device=device)
    boundary_attn = _build_strict_stage2_attention_mask(engine, query_kinds=qk)
    tok = next_token
    pos = cur_pos_ids.clone()
    logits_row, latent_input = _eager_forward_one(
        engine,
        input_ids=tok,
        position_ids=pos,
        attention_mask=boundary_attn,
        need_hidden=True,
        allow_causal_fastpath=False,
    )
    all_rows = torch.arange(bsz, device=device, dtype=torch.long)
    _append_meta_rows_batch(
        engine, batch_indices=all_rows, kind=_META_KIND_QUERY, latent_step=-1
    )
    pos = pos + 1
    latent_input = latent_input.to(dtype=compute_dtype)
    latent_input = apply_latent_norm(engine.model, latent_input)
    for latent_step in range(num_latent_steps):
        latent_attn = _build_strict_latent_attention_mask(engine, latent_step=latent_step)
        logits_row, h = _eager_forward_one(
            engine,
            inputs_embeds=latent_input.unsqueeze(1),
            position_ids=pos,
            attention_mask=latent_attn,
            need_hidden=True,
            allow_causal_fastpath=False,
        )
        _append_meta_rows_batch(
            engine,
            batch_indices=all_rows,
            kind=_META_KIND_LATENT,
            latent_step=latent_step,
        )
        pos = pos + 1
        if latent_step + 1 < num_latent_steps:
            latent_input = apply_latent_norm(engine.model, h)
    out_next = next_token.clone()
    if force_lr_end_after_latent:
        out_next.fill_(int(lr_end_id))
    return logits_row, out_next, pos


def _run_latent_chain_rows_mask(
    engine: StreamingInferenceEngine,
    row_mask: torch.Tensor,
    next_token: torch.Tensor,
    cur_pos_ids: torch.Tensor,
    *,
    num_latent_steps: int,
    lr_start_id: int,
    lr_end_id: int,
    force_lr_end_after_latent: bool,
    response_token_id: Optional[int],
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Latent KV chain for rows in *row_mask* (strict stage-1 masks on every K sub-step)."""
    del lr_start_id, response_token_id
    device = next_token.device
    batch_size = int(next_token.shape[0])
    vocab = engine.model.config.vocab_size
    logits_out = torch.zeros((batch_size, vocab), device=device, dtype=torch.float32)
    out_next = next_token.clone()
    row_indices = row_mask.nonzero(as_tuple=True)[0]
    if row_indices.numel() == 0:
        return logits_out, out_next, False

    if _strict_latent_steps_use_causal():
        from latentstream.model.inference_latent import _run_latent_chain_rows as _run_causal

        logits_c, out_c, _ = _run_causal(
            engine,
            row_mask,
            next_token,
            cur_pos_ids,
            num_latent_steps=num_latent_steps,
            lr_end_id=lr_end_id,
            force_lr_end_after_latent=force_lr_end_after_latent,
        )
        for idx in row_indices.tolist():
            _append_generated_token_metadata_single(
                engine, batch_idx=int(idx), kind=_META_KIND_QUERY, latent_step=-1
            )
            for r in range(num_latent_steps):
                _append_generated_token_metadata_single(
                    engine, batch_idx=int(idx), kind=_META_KIND_LATENT, latent_step=r
                )
        return logits_c.to(dtype=torch.float32), out_c, True

    if int(row_indices.numel()) == batch_size:
        logits_b, out_b, pos_new = _run_latent_chain_full_batch_mask(
            engine,
            next_token,
            cur_pos_ids,
            num_latent_steps=num_latent_steps,
            lr_end_id=lr_end_id,
            force_lr_end_after_latent=force_lr_end_after_latent,
        )
        cur_pos_ids.copy_(pos_new)
        return logits_b.to(dtype=torch.float32), out_b, True

    from latentstream.model.inference_latent import (
        _engine_compute_dtype,
        _run_latent_chain_isolated_row,
    )

    compute_dtype = _engine_compute_dtype(engine)
    for idx in row_indices.tolist():
        row_sl = slice(idx, idx + 1)
        tok = next_token[row_sl]
        pos = cur_pos_ids[row_sl].clone()
        qk = torch.tensor([_META_KIND_QUERY], device=device, dtype=torch.long)
        boundary_attn = _build_strict_stage2_attention_mask(engine, query_kinds=qk)[row_sl]
        logits_row, latent_input = _eager_forward_one(
            engine,
            input_ids=tok,
            position_ids=pos,
            attention_mask=boundary_attn,
            need_hidden=True,
            allow_causal_fastpath=False,
        )
        _append_generated_token_metadata_single(
            engine, batch_idx=idx, kind=_META_KIND_QUERY, latent_step=-1
        )
        pos = pos + 1
        latent_input = latent_input.to(dtype=compute_dtype)
        latent_input = apply_latent_norm(engine.model, latent_input)
        for latent_step in range(num_latent_steps):
            latent_attn = _build_strict_latent_attention_mask(
                engine, latent_step=latent_step
            )[row_sl]
            logits_row, h = _eager_forward_one(
                engine,
                inputs_embeds=latent_input.unsqueeze(1),
                position_ids=pos,
                attention_mask=latent_attn,
                need_hidden=True,
                allow_causal_fastpath=False,
            )
            _append_generated_token_metadata_single(
                engine,
                batch_idx=idx,
                kind=_META_KIND_LATENT,
                latent_step=latent_step,
            )
            pos = pos + 1
            if latent_step + 1 < num_latent_steps:
                latent_input = apply_latent_norm(engine.model, h)
        cur_pos_ids[row_sl] = pos
        logits_out[idx] = logits_row[0]
        if force_lr_end_after_latent:
            out_next[row_sl] = lr_end_id

    return logits_out, out_next, True


def _decode_rows_with_mask(
    engine: StreamingInferenceEngine,
    next_token: torch.Tensor,
    cur_pos_ids: torch.Tensor,
    *,
    lr_start_id: int,
    lr_end_id: int,
    response_token_id: Optional[int],
    row_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    query_kinds = _infer_decode_query_kinds(
        engine,
        next_token,
        lr_start_id=lr_start_id,
        lr_end_id=lr_end_id,
        response_token_id=response_token_id,
    )
    decode_attn = _build_strict_stage2_attention_mask(engine, query_kinds=query_kinds)
    logits, _ = _eager_forward_one(
        engine,
        input_ids=next_token,
        position_ids=cur_pos_ids,
        attention_mask=decode_attn,
        need_hidden=False,
        allow_causal_fastpath=True,
    )
    for b in range(next_token.shape[0]):
        if row_mask is not None and not bool(row_mask[b].item()):
            continue
        _append_generated_token_metadata_single(
            engine, batch_idx=b, kind=int(query_kinds[b].item()), latent_step=-1
        )
    _update_answer_phase_state(
        engine,
        next_token,
        lr_start_id=lr_start_id,
        lr_end_id=lr_end_id,
        response_token_id=response_token_id,
    )
    return logits


@torch.inference_mode()
def generate_with_latent_streaming_strict_mask(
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
    latent_active = (
        num_latent_steps > 0
        and lr_start_token_id is not None
        and lr_end_token_id is not None
    )
    if not latent_active:
        # K=0 with training_strict masks: run without latent boundary tokens.
        # lr_start/end may be None; use -1 sentinels so boundary checks never match.
        lr_start_token_id = -1
        lr_end_token_id = -1

    input_bsz = input_ids.shape[0]
    effective_bsz = input_bsz * num_generations
    assert effective_bsz == engine.batch_size

    _ensure_latent_meta_state(engine)
    position_ids = engine._process_position_ids(
        input_ids=input_ids,
        position_ids=position_ids,
        num_generations=num_generations,
        adjust_position_ids=adjust_position_ids,
    )

    logits = _prefill_with_streaming_attention_mask(
        engine,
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

    response_token_id = (
        int(sample_kwargs["response_token_id"])
        if sample_kwargs and "response_token_id" in sample_kwargs
        else None
    )

    for step in range(1, max_new_tokens + 1):
        prev_tok = next_token.squeeze(-1)
        latent_rows = prev_tok == lr_start_id
        all_latent_step = bool(latent_rows.all().item())
        skip_pos_increment_at_end = False

        if latent_rows.any():
            logits = torch.zeros(
                (effective_bsz, engine.model.config.vocab_size),
                device=engine.device,
                dtype=torch.float32,
            )
            logits_lat, next_token, _ = _run_latent_chain_rows_mask(
                engine,
                latent_rows,
                next_token,
                cur_pos_ids,
                num_latent_steps=num_latent_steps,
                lr_start_id=lr_start_id,
                lr_end_id=lr_end_id,
                force_lr_end_after_latent=force_lr_end_after_latent,
                response_token_id=response_token_id,
            )
            logits[latent_rows] = logits_lat[latent_rows]
            if not all_latent_step:
                non_latent = ~latent_rows
                logits_dec = _decode_rows_with_mask(
                    engine,
                    next_token,
                    cur_pos_ids,
                    lr_start_id=lr_start_id,
                    lr_end_id=lr_end_id,
                    response_token_id=response_token_id,
                    row_mask=non_latent,
                )
                logits[non_latent] = logits_dec[non_latent]
            else:
                skip_pos_increment_at_end = True
        else:
            logits = _decode_rows_with_mask(
                engine,
                next_token,
                cur_pos_ids,
                lr_start_id=lr_start_id,
                lr_end_id=lr_end_id,
                response_token_id=response_token_id,
            )

        if step < max_new_tokens:
            force_plain_eos = step == max_new_tokens - 1
            sk = sample_kwargs or {}
            resp_id = sk.get("response_token_id")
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
                finished, engine.pad_token_id, next_token.squeeze(-1)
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
        if not skip_pos_increment_at_end:
            cur_pos_ids = cur_pos_ids + (~eos_encoded).long().unsqueeze(1)
        _truncate_meta_to_cache(engine)
        eos_encoded |= finished
        finished |= torch.isin(next_token.squeeze(-1), engine.eos_token_ids)
        if eos_encoded.all():
            break

    assert eos_encoded.all()
    engine.next_start_pos = cur_pos_ids.detach().clone()
    return [
        full_tokens[i, :length]
        for i, length in enumerate(valid_token_lens.tolist())
    ]


class StreamingInferenceEngineLatentStrictAttn(StreamingInferenceEngine):
    """Latent engine with training-aligned masks (eager forwards only)."""

    def reset(self):
        super().reset()
        _reset_latent_meta_state(self)

    @torch.inference_mode()
    def generate(self, **kwargs) -> List[torch.Tensor]:
        _ensure_latent_meta_state(self)
        return generate_with_latent_streaming_strict_mask(self, **kwargs)


class StreamingWindowInferenceEngineLatentStrictAttn(StreamingWindowInferenceEngine):
    """Sliding-window video eviction + strict training masks."""

    def reset(self):
        super().reset()
        _reset_latent_meta_state(self)

    @torch.inference_mode()
    def generate(self, **kwargs) -> List[torch.Tensor]:
        _ensure_latent_meta_state(self)
        effective_bsz = kwargs["input_ids"].shape[0] * kwargs.get("num_generations", 1)
        num_vt, first_pos = self._detect_video_tokens(
            kwargs["input_ids"], kwargs.get("num_generations", 1)
        )
        _apply_window_eviction_to_metadata(self)
        self._maybe_evict()
        cache_lens_before = self.decoder.cache_seqlens[0, :effective_bsz].clone()

        outputs = generate_with_latent_streaming_strict_mask(self, **kwargs)

        if num_vt.any():
            self._record_video_windows(cache_lens_before, num_vt, first_pos)
        return outputs


# Backward-compatible alias within this module
StreamingWindowInferenceEngineLatent = StreamingWindowInferenceEngineLatentStrictAttn
StreamingInferenceEngineLatent = StreamingInferenceEngineLatentStrictAttn


def create_streaming_window_engine_latent(
    model: torch.nn.Module,
    *,
    attention_mode: Union[AttentionMode, str] = ATTENTION_MODE_CAUSAL,
    batch_size: int,
    max_len: int,
    num_hidden_layers: int,
    num_key_value_heads: int,
    head_dim: int,
    vocab_size: int,
    pad_token_id: int,
    eos_token_ids: Union[int, list[int]],
    video_token_id: int,
    video_flex_window_size: int,
    hidden_size: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> Union[
    "StreamingWindowInferenceEngineLatentStrictAttn",
    "latentstream.model.inference_latent.StreamingWindowInferenceEngineLatent",
]:
    """
    Factory: ``causal`` → :mod:`inference_latent` (graph decode, full causal).
    ``training_strict`` → this module (type masks + eager decode).
    """
    mode = resolve_attention_mode(
        attention_mode if isinstance(attention_mode, str) else str(attention_mode)
    )
    common = dict(
        model=model,
        batch_size=batch_size,
        max_len=max_len,
        num_hidden_layers=num_hidden_layers,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        pad_token_id=pad_token_id,
        eos_token_ids=eos_token_ids,
        video_token_id=video_token_id,
        video_flex_window_size=video_flex_window_size,
        hidden_size=hidden_size,
        dtype=dtype,
        device=device,
    )
    if mode == ATTENTION_MODE_TRAINING_STRICT:
        return StreamingWindowInferenceEngineLatentStrictAttn(**common)
    from latentstream.model.inference_latent import StreamingWindowInferenceEngineLatent

    return StreamingWindowInferenceEngineLatent(**common)
