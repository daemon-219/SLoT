"""
Optimized latent GC-design flex training path.

This module keeps the same forward semantics as
``streaming_latent_train_gc_flex.streaming_latent_gc_design_flex_training_step``
but replaces visibility construction with a fully vectorized batch implementation.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

import latentstream.model.streaming_latent_train_gc_flex as base
from latentstream.model.latent_norm import apply_latent_norm
from latentstream.model.streaming_latent_layout import _use_attn_impl


def _is_rank0() -> bool:
    if not torch.distributed.is_available():
        return True
    if not torch.distributed.is_initialized():
        return True
    return int(torch.distributed.get_rank()) == 0


def _should_use_mask_mod_for_len(seq_len: int) -> bool:
    """Decide mask strategy. Always FlexAttention by default.

    Env ``STREAMING_LATENT_MASK_MOD``:
      "1"/"true"  = always FlexAttention (default)
      "0"/"false" = always dense bool
      "auto"      = dense bool for L <= threshold, FlexAttention for longer

    Env ``STREAMING_LATENT_MASK_MOD_THRESHOLD`` (only for auto): default 2048.
    """
    v = os.environ.get("STREAMING_LATENT_MASK_MOD", "1").strip().lower()
    if v in ("0", "false", "no"):
        return False
    if v == "auto":
        threshold = int(os.environ.get("STREAMING_LATENT_MASK_MOD_THRESHOLD", "2048"))
        return seq_len > threshold
    return True


def _empty_cache_after_stage1_enabled() -> bool:
    """Scheme 1B: clear CUDA cache after stage-1, before stage-2 (``STREAMING_LATENT_EMPTY_CACHE``)."""
    v = os.environ.get("STREAMING_LATENT_EMPTY_CACHE", "after_stage1").strip().lower()
    if v in ("0", "false", "no", "off", "none"):
        return False
    if v in ("1", "true", "yes", "all"):
        return True
    return "after_stage1" in v


def _maybe_empty_cache_after_stage1() -> None:
    if not _empty_cache_after_stage1_enabled():
        return
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    try:
        from deepslyme.utils.accelerator import empty_cache

        empty_cache()
    except ImportError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _stage1_checkpoint_enabled() -> bool:
    """Opt-in stage-1 outer gradient checkpointing (``STREAMING_LATENT_STAGE1_CHECKPOINT``)."""
    v = os.environ.get("STREAMING_LATENT_STAGE1_CHECKPOINT", "0").strip().lower()
    return v in ("1", "true", "yes")


def _flex_forward_gc(
    module: torch.nn.Module,
    sub_inputs: torch.Tensor,
    sub_pos: torch.Tensor,
    *,
    tag: str,
    seq_meta: Sequence[Sequence[base.DesignTokenMeta]],
    lens: Sequence[int],
    W: int,
    mode: str,
    num_chunks: Optional[Dict[int, int]] = None,
    use_checkpoint: bool = False,
) -> Tuple[torch.Tensor, float, float]:
    """Run one flex LM forward with scheme-A block mask or legacy dense bool fallback.

    When ``use_checkpoint=True`` and gradients are enabled, wraps the forward in
    ``torch.utils.checkpoint.checkpoint`` so that intermediate activations are
    freed and recomputed during backward.

    Returns:
        ``(hidden, mask_build_ms, forward_ms)``.
    """
    t_mask0 = time.perf_counter()
    sub_lmax = max(lens) if lens else 0
    if _should_use_mask_mod_for_len(sub_lmax):
        vbm = base.build_latent_gc_block_mask(
            module,
            seq_meta,
            lens,
            W=int(W),
            mode=mode,
            num_chunks=num_chunks,
        )
        mask_ms = (time.perf_counter() - t_mask0) * 1000.0
        t_fwd0 = time.perf_counter()

        def _fwd_fn(inputs, pos):
            return base._flex_model_forward(
                module, inputs, pos, block_mask=vbm, tag=tag,
            )

        try:
            if use_checkpoint and torch.is_grad_enabled():
                import torch.utils.checkpoint as ckpt
                hidden = ckpt.checkpoint(_fwd_fn, sub_inputs, sub_pos, use_reentrant=False)
            else:
                hidden = _fwd_fn(sub_inputs, sub_pos)
        finally:
            del vbm
        return hidden, mask_ms, (time.perf_counter() - t_fwd0) * 1000.0
    sub_vis = _build_visibility_bool_vectorized(
        seq_meta,
        lens,
        W=int(W),
        device=sub_inputs.device,
        mode=mode,
        num_chunks=num_chunks,
    )
    mask_ms = (time.perf_counter() - t_mask0) * 1000.0
    t_fwd0 = time.perf_counter()

    def _fwd_fn_vis(inputs, pos):
        return base._flex_model_forward(
            module, inputs, pos, sub_vis=sub_vis, tag=tag,
        )

    try:
        if use_checkpoint and torch.is_grad_enabled():
            import torch.utils.checkpoint as ckpt
            hidden = ckpt.checkpoint(_fwd_fn_vis, sub_inputs, sub_pos, use_reentrant=False)
        else:
            hidden = _fwd_fn_vis(sub_inputs, sub_pos)
    finally:
        del sub_vis
    return hidden, mask_ms, (time.perf_counter() - t_fwd0) * 1000.0


def _assert_global_uniform_k(local_k: int, device: torch.device) -> int:
    """Ensure all distributed ranks run the same stage-1 forward count."""
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return int(local_k)
    k_t = torch.tensor([int(local_k)], device=device, dtype=torch.long)
    k_min = k_t.clone()
    k_max = k_t.clone()
    torch.distributed.all_reduce(k_min, op=torch.distributed.ReduceOp.MIN)
    torch.distributed.all_reduce(k_max, op=torch.distributed.ReduceOp.MAX)
    kmin = int(k_min.item())
    kmax = int(k_max.item())
    if kmin != kmax:
        raise RuntimeError(
            "Distributed forward inconsistency detected: "
            f"latent_steps_k differs across ranks (min={kmin}, max={kmax}, local={int(local_k)}). "
            "This would desynchronize ZeRO-3 parameter gathers."
        )
    return int(local_k)


def _slice_mrope_span_fast(
    position_ids: torch.Tensor,
    bsz: int,
    b: int,
    start: int,
    end: int,
) -> torch.Tensor:
    if position_ids.dim() == 2:
        return position_ids[b, start:end].unsqueeze(0)
    d0, d1 = position_ids.shape[0], position_ids.shape[1]
    if d0 == 3 and d1 == bsz:
        return position_ids[:, b, start:end]
    if d0 == bsz and d1 == 3:
        return position_ids[b, :, start:end]
    raise ValueError(f"unsupported position_ids shape={tuple(position_ids.shape)}")


def _gather_mrope_tokens_fast(
    position_ids: torch.Tensor,
    bsz: int,
    b: int,
    token_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather MRoPE positions for arbitrary token indices, shape [3, N] (or [1, N])."""
    if token_indices.numel() == 0:
        if position_ids.dim() == 2:
            return position_ids.new_empty((1, 0))
        return position_ids.new_empty((3, 0))
    if position_ids.dim() == 2:
        return position_ids[b].index_select(0, token_indices).unsqueeze(0)
    d0, d1 = position_ids.shape[0], position_ids.shape[1]
    if d0 == 3 and d1 == bsz:
        return position_ids[:, b, :].index_select(1, token_indices)
    if d0 == bsz and d1 == 3:
        return position_ids[b].index_select(1, token_indices)
    raise ValueError(f"unsupported position_ids shape={tuple(position_ids.shape)}")


def _lookup_sorted_token_embeds(
    token_ids: torch.Tensor,
    sorted_unique_token_ids: torch.Tensor,
    sorted_unique_embeds: torch.Tensor,
) -> torch.Tensor:
    """Vectorized token->embed lookup via searchsorted on sorted unique ids."""
    if token_ids.numel() == 0:
        return sorted_unique_embeds[:0]
    idx = torch.searchsorted(sorted_unique_token_ids, token_ids)
    return sorted_unique_embeds.index_select(0, idx)


def _build_stage_static_prefix(
    layout,
    input_ids: torch.Tensor,
    module: torch.nn.Module,
    position_ids: torch.Tensor,
    prompt_embeds: Dict[int, torch.Tensor],
    video_embeds: Dict[Tuple[int, int], torch.Tensor],
    bsz: int,
) -> Dict[str, Any]:
    bsz_ctx = base._position_ids_batch_size(position_ids)
    hidden = int(next(iter(prompt_embeds.values())).shape[-1])
    dt = next(iter(prompt_embeds.values())).dtype
    dev = next(iter(prompt_embeds.values())).device

    lens: List[int] = []
    meta_rows: List[List[base.DesignTokenMeta]] = []
    for b in range(bsz):
        ln = int(layout.prompt_meta[b].length)
        for c in range(layout.num_chunks[b]):
            ln += int(layout.video_meta[(b, c)].length)
            ln += int(layout.query_meta[(b, c)].length)
        lens.append(ln)
    ml = max(lens) if lens else 0

    static_inputs = torch.zeros((bsz, ml, hidden), device=dev, dtype=dt)
    static_pos = torch.zeros((bsz, 3, ml), device=dev, dtype=position_ids.dtype)

    # (batch, packed_start, query_span_start, query_span_end) — filled after one batched embed.
    query_jobs: List[Tuple[int, int, int, int]] = []

    for b in range(bsz):
        cur = 0
        meta_b: List[base.DesignTokenMeta] = []
        pm = layout.prompt_meta[b]
        pe = prompt_embeds[b]
        if pm.length > 0:
            static_inputs[b, cur : cur + pm.length] = pe
            static_pos[b, :, cur : cur + pm.length] = _slice_mrope_span_fast(
                position_ids, bsz_ctx, b, pm.logical_start_pos, pm.logical_end_pos
            )
            meta_b.extend(
                [
                    base.DesignTokenMeta(
                        "prompt", b, None, None, t, pm.logical_start_pos + t
                    )
                    for t in range(pm.length)
                ]
            )
            cur += pm.length
        for c in range(layout.num_chunks[b]):
            vm = layout.video_meta[(b, c)]
            ve = video_embeds[(b, c)]
            # Must match ``lens`` above: always count video + query per chunk. If a chunk has
            # zero-length video, still pack ``query``; skipping both desyncs ``static_lens`` vs
            # ``meta`` and can break ``_meta_to_tensors`` / distributed collectives.
            if vm.length > 0:
                static_inputs[b, cur : cur + vm.length] = ve
                static_pos[b, :, cur : cur + vm.length] = _slice_mrope_span_fast(
                    position_ids, bsz_ctx, b, vm.logical_start_pos, vm.logical_end_pos
                )
                meta_b.extend(
                    [
                        base.DesignTokenMeta(
                            "video", b, c, None, t, vm.logical_start_pos + t
                        )
                        for t in range(vm.length)
                    ]
                )
                cur += vm.length
            qm = layout.query_meta[(b, c)]
            if qm.length > 0:
                qs, qe = qm.logical_start_pos, qm.logical_end_pos
                query_jobs.append((b, cur, qs, qe))
                static_pos[b, :, cur : cur + qm.length] = _slice_mrope_span_fast(
                    position_ids, bsz_ctx, b, qs, qe
                )
                meta_b.extend(
                    [
                        base.DesignTokenMeta(
                            "query", b, c, None, t, qs + t
                        )
                        for t in range(qm.length)
                    ]
                )
                cur += qm.length
        meta_rows.append(meta_b)

    # ZeRO-3: one ``get_input_embeddings`` call per rank per step. Per-chunk calls differ in
    # count across ranks (chunk / query lengths) and can deadlock parameter gathers.
    emb_w = module.get_input_embeddings()
    dummy_id = input_ids.reshape(-1)[:1].to(dtype=torch.long)
    if query_jobs:
        q_parts = [input_ids[b, qs:qe] for (b, _cur, qs, qe) in query_jobs]
        all_q_ids = torch.cat([dummy_id, *q_parts], dim=0)
    else:
        all_q_ids = dummy_id
    all_q_emb = emb_w(all_q_ids).to(dtype=dt)
    ptr = 1  # index 0 is a dummy token so every rank runs one identical embed path
    for (b, cur, qs, qe) in query_jobs:
        L = int(qe - qs)
        static_inputs[b, cur : cur + L] = all_q_emb[ptr : ptr + L]
        ptr += L
    latent_steps_rows: List[torch.Tensor] = []
    latent_chunks_rows: List[torch.Tensor] = []
    latent_pos_rows: List[torch.Tensor] = []
    latent_prefix_counts_rows: List[torch.Tensor] = []
    latent_exact_counts_rows: List[torch.Tensor] = []
    for b in range(bsz):
        nc = int(layout.num_chunks[b])
        k_b = 0
        for c in range(nc):
            k_b = max(k_b, len(layout.latent_runs[(b, c)]))
        if k_b <= 0:
            latent_steps_rows.append(torch.empty((0,), device=dev, dtype=torch.long))
            latent_chunks_rows.append(torch.empty((0,), device=dev, dtype=torch.long))
            latent_pos_rows.append(torch.empty((0,), device=dev, dtype=torch.long))
            latent_prefix_counts_rows.append(torch.empty((0,), device=dev, dtype=torch.long))
            latent_exact_counts_rows.append(torch.empty((0,), device=dev, dtype=torch.long))
            continue

        steps_b: List[int] = []
        chunks_b: List[int] = []
        pos_b: List[int] = []
        exact_counts: List[int] = []
        for r in range(k_b):
            n_r = 0
            for c in range(nc):
                if r >= len(layout.latent_runs[(b, c)]):
                    continue
                n_r += 1
                lm = layout.latent_meta[(b, c, r)]
                steps_b.append(r)
                chunks_b.append(c)
                pos_b.append(int(lm.logical_start_pos))
            exact_counts.append(n_r)
        prefix_counts: List[int] = []
        running = 0
        for n_r in exact_counts:
            running += int(n_r)
            prefix_counts.append(running)

        latent_steps_rows.append(
            torch.tensor(steps_b, device=dev, dtype=torch.long)
        )
        latent_chunks_rows.append(
            torch.tensor(chunks_b, device=dev, dtype=torch.long)
        )
        latent_pos_rows.append(torch.tensor(pos_b, device=dev, dtype=torch.long))
        latent_prefix_counts_rows.append(
            torch.tensor(prefix_counts, device=dev, dtype=torch.long)
        )
        latent_exact_counts_rows.append(
            torch.tensor(exact_counts, device=dev, dtype=torch.long)
        )

    return {
        "inputs": static_inputs,
        "pos": static_pos,
        "lens": lens,
        "meta": meta_rows,
        "latent_steps": latent_steps_rows,
        "latent_chunks": latent_chunks_rows,
        "latent_pos": latent_pos_rows,
        "latent_prefix_counts": latent_prefix_counts_rows,
        "latent_exact_counts": latent_exact_counts_rows,
    }


def _build_latent_step_sequence_fast(
    layout,
    position_ids: torch.Tensor,
    latent_bank: Dict[Tuple[int, int, int], torch.Tensor],
    step: int,
    bsz: int,
    static_prefix: Dict[str, Any],
    *,
    include_open_tokens: bool = False,
    open_only: bool = False,
    input_ids: Optional[torch.Tensor] = None,
    module: Optional[torch.nn.Module] = None,
) -> Tuple[torch.Tensor, torch.Tensor, List[List[base.DesignTokenMeta]], List[Tuple[int, int, int]], List[Tuple[int, int, int]], List[int]]:
    static_inputs = static_prefix["inputs"]
    static_pos = static_prefix["pos"]
    static_lens: List[int] = static_prefix["lens"]
    static_meta: List[List[base.DesignTokenMeta]] = static_prefix["meta"]
    latent_steps_rows: List[torch.Tensor] = static_prefix["latent_steps"]
    latent_chunks_rows: List[torch.Tensor] = static_prefix["latent_chunks"]
    latent_pos_rows: List[torch.Tensor] = static_prefix["latent_pos"]
    latent_prefix_counts_rows: List[torch.Tensor] = static_prefix["latent_prefix_counts"]
    latent_exact_counts_rows: List[torch.Tensor] = static_prefix["latent_exact_counts"]
    hidden_size = int(static_inputs.shape[-1])
    bsz_ctx = base._position_ids_batch_size(position_ids)

    n_open_per_b: List[int] = []
    open_info: List[List[Tuple[int, int, int]]] = []
    if include_open_tokens:
        for b in range(bsz):
            opens_b: List[Tuple[int, int, int]] = []
            for c in range(layout.num_chunks[b]):
                lrun = layout.latent_runs[(b, c)]
                if lrun and int(lrun[0]) - 1 >= 0:
                    opens_b.append((b, c, int(lrun[0]) - 1))
            open_info.append(opens_b)
            n_open_per_b.append(len(opens_b))
    else:
        for b in range(bsz):
            open_info.append([])
            n_open_per_b.append(0)

    lens: List[int] = []
    for b in range(bsz):
        ln = int(static_lens[b]) + n_open_per_b[b]
        if not open_only:
            prefix_counts_b = latent_prefix_counts_rows[b]
            if prefix_counts_b.numel() > 0:
                s = min(int(step), int(prefix_counts_b.numel()) - 1)
                ln += int(prefix_counts_b[s].item())
        lens.append(ln)
    ml = max(lens) if lens else 0

    dev = static_inputs.device
    dt = static_inputs.dtype
    meta_list: List[List[base.DesignTokenMeta]] = []
    current_indices: List[Tuple[int, int, int]] = []
    open_indices: List[Tuple[int, int, int]] = []

    open_embeds_map: Dict[int, torch.Tensor] = static_prefix.get("open_embeds_map", None)
    if open_embeds_map is None and include_open_tokens and input_ids is not None and module is not None:
        # Fallback path (should not normally be hit after _precompute_open_embeds)
        all_open_tids: List[int] = []
        for b_opens in open_info:
            for (b, c, lp_open) in b_opens:
                all_open_tids.append(int(input_ids[b, lp_open].item()))
        if all_open_tids:
            emb_w = module.get_input_embeddings()
            uniq_tids = sorted(set(all_open_tids))
            tid_tensor = torch.tensor(uniq_tids, device=input_ids.device, dtype=torch.long)
            tid_embeds = emb_w(tid_tensor).to(dtype=dt)
            open_embeds_map = {tid: tid_embeds[i] for i, tid in enumerate(uniq_tids)}
        else:
            open_embeds_map = {}

    # Build per-batch inputs via list+cat to preserve grad_fn through bank dict entries.
    batch_inputs: List[torch.Tensor] = []
    batch_pos: List[torch.Tensor] = []

    for b in range(bsz):
        parts: List[torch.Tensor] = []
        pos_parts: List[torch.Tensor] = []

        # Static prefix
        sl = int(static_lens[b])
        parts.append(static_inputs[b, :sl])
        pos_parts.append(static_pos[b, :, :sl])
        meta_b = list(static_meta[b])

        # Open tokens
        for (ob, oc, lp_open) in open_info[b]:
            tid = int(input_ids[ob, lp_open].item())
            parts.append(open_embeds_map[tid].unsqueeze(0))
            pos_parts.append(_gather_mrope_tokens_fast(
                position_ids, bsz_ctx, b, torch.tensor([lp_open], device=dev, dtype=torch.long)
            ))
            meta_b.append(base.DesignTokenMeta("latent", b, oc, -1, 0, lp_open))
            open_indices.append((b, oc, int(sum(p.shape[0] for p in parts) - 1)))

        # Latent steps from bank dict (preserves grad_fn)
        if not open_only:
            steps_b = latent_steps_rows[b]
            chunks_b = latent_chunks_rows[b]
            pos_b = latent_pos_rows[b]
            prefix_counts_b = latent_prefix_counts_rows[b]
            exact_counts_b = latent_exact_counts_rows[b]
            if steps_b.numel() > 0 and prefix_counts_b.numel() > 0:
                s = min(int(step), int(prefix_counts_b.numel()) - 1)
                n_prefix = int(prefix_counts_b[s].item())
                n_exact = int(exact_counts_b[s].item()) if exact_counts_b.numel() > s else 0
                if n_prefix > 0:
                    steps_pref = steps_b[:n_prefix]
                    chunks_pref = chunks_b[:n_prefix]
                    pos_pref = pos_b[:n_prefix]
                    for i in range(n_prefix):
                        cc = int(chunks_pref[i].item())
                        rr = int(steps_pref[i].item())
                        key = (b, cc, rr)
                        if key in latent_bank:
                            parts.append(latent_bank[key].unsqueeze(0))
                        else:
                            parts.append(torch.zeros(1, hidden_size, device=dev, dtype=dt))
                    pos_parts.append(_gather_mrope_tokens_fast(
                        position_ids, bsz_ctx, b, pos_pref
                    ))
                    for i in range(n_prefix):
                        rr = int(steps_pref[i].item())
                        cc = int(chunks_pref[i].item())
                        lp = int(pos_pref[i].item())
                        meta_b.append(base.DesignTokenMeta("latent", b, cc, rr, 0, lp))
                    if n_exact > 0:
                        cur_before_latent = int(sum(p.shape[0] for p in parts) - n_prefix)
                        start_cur = cur_before_latent + n_prefix - n_exact
                        chunks_cur = chunks_pref[n_prefix - n_exact : n_prefix]
                        for i in range(n_exact):
                            current_indices.append((b, int(chunks_cur[i].item()), start_cur + i))

        inputs_b = torch.cat(parts, dim=0)
        pos_b_cat = torch.cat(pos_parts, dim=1)
        batch_inputs.append(inputs_b)
        batch_pos.append(pos_b_cat)
        meta_list.append(meta_b)

    inputs = torch.nn.utils.rnn.pad_sequence(batch_inputs, batch_first=True)
    pos = torch.nn.utils.rnn.pad_sequence(
        [p.permute(1, 0) for p in batch_pos], batch_first=True,
    ).permute(0, 2, 1)
    return inputs, pos.permute(1, 0, 2).contiguous(), meta_list, current_indices, open_indices, lens


def _build_teacher_forcing_sequence_fast(
    module: torch.nn.Module,
    batch: Dict[str, Any],
    layout,
    answer_meta: Dict[int, Optional[base.BlockMeta]],
    static_prefix: Dict[str, Any],
    latent_bank: Optional[Dict[Tuple[int, int, int], torch.Tensor]],
    K: int,
    bsz: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[base.DesignTokenMeta]], List[int], Optional[torch.Tensor]]:
    input_ids = batch["input_ids"]
    labels_full = batch["labels"]
    position_ids = batch["position_ids"]
    emb_w = module.get_input_embeddings()
    dt = emb_w.weight.dtype
    bsz_ctx = base._position_ids_batch_size(position_ids)

    static_inputs = static_prefix["inputs"]
    static_pos = static_prefix["pos"]
    static_lens: List[int] = static_prefix["lens"]
    static_meta: List[List[base.DesignTokenMeta]] = static_prefix["meta"]
    hidden_size = int(static_inputs.shape[-1])
    dev = static_inputs.device

    lens: List[int] = []
    for b in range(bsz):
        ln = int(static_lens[b])
        for c in range(layout.num_chunks[b]):
            lrun = layout.latent_runs[(b, c)]
            if lrun and int(lrun[0]) > 0:
                ln += 1
        for r_ in range(K):
            for c in range(layout.num_chunks[b]):
                if r_ < len(layout.latent_runs[(b, c)]):
                    ln += 1
        for c in range(layout.num_chunks[b]):
            rm = layout.response_meta[(b, c)]
            rl = int(rm.length)
            ln += rl
        lens.append(ln)
    ml = max(lens) if lens else 0

    labels = torch.full((bsz, ml), -100, device=dev, dtype=torch.long)
    loss_weights_full = batch.get("loss_weights")
    need_weights = loss_weights_full is not None
    packed_loss_weights = torch.ones((bsz, ml), device=dev, dtype=dt) if need_weights else None
    meta_list: List[List[base.DesignTokenMeta]] = []

    # Build inputs via per-batch list+cat to preserve grad_fn through bank dict
    # entries and token embeddings (avoids in-place assignment into leaf tensors).
    batch_inputs: List[torch.Tensor] = []
    batch_pos: List[torch.Tensor] = []

    for b in range(bsz):
        needed_prev_tokens: List[int] = []
        latent_think_tokens: List[int] = []
        latent_close_tokens: List[int] = []
        latent_close_pos: Dict[int, int] = {}
        for c in range(layout.num_chunks[b]):
            lrun = layout.latent_runs[(b, c)]
            if lrun:
                lp_open = int(lrun[0]) - 1
                if lp_open >= 0:
                    latent_think_tokens.append(int(input_ids[b, lp_open].item()))
                    close_pos = int(lrun[-1]) + 1
                    latent_close_pos[c] = close_pos
                    latent_close_tokens.append(int(input_ids[b, close_pos].item()))
            rm = layout.response_meta[(b, c)]
            rs, re = rm.logical_start_pos, rm.logical_end_pos
            if rm.length > 0:
                for lp in range(rs, re):
                    needed_prev_tokens.append(int(input_ids[b, lp].item()))

        prev_tok_ids_sorted = torch.empty(
            (0,), device=input_ids.device, dtype=torch.long
        )
        prev_tok_embeds_sorted = torch.empty(
            (0, hidden_size), device=dev, dtype=dt
        )
        all_needed: List[int] = list(needed_prev_tokens) + latent_think_tokens + latent_close_tokens
        if all_needed:
            uniq_prev = torch.tensor(
                sorted(set(all_needed)),
                device=input_ids.device,
                dtype=torch.long,
            )
            prev_tok_ids_sorted = uniq_prev
            prev_tok_embeds_sorted = emb_w(uniq_prev).to(dtype=dt)

        parts: List[torch.Tensor] = []
        pos_parts: List[torch.Tensor] = []
        sl = int(static_lens[b])

        # Static prefix
        parts.append(static_inputs[b, :sl])
        pos_parts.append(static_pos[b, :, :sl])
        meta_b = list(static_meta[b])

        # Label the \n before the first assistant token in static_prefix so
        # the model learns to predict <think> (implicit) or <think>
        # (explicit) from query context — matching standard SFT where the HF
        # loss shift naturally supervises this boundary.
        sp_off = int(layout.prompt_meta[b].length)
        for c in range(layout.num_chunks[b]):
            sp_off += int(layout.video_meta[(b, c)].length)
            qm = layout.query_meta[(b, c)]
            sp_off += int(qm.length)
            if qm.length <= 0:
                continue
            lrun = layout.latent_runs[(b, c)]
            if lrun and int(lrun[0]) > 0:
                labels[b, sp_off - 1] = input_ids[b, int(lrun[0]) - 1]
            else:
                rm = layout.response_meta[(b, c)]
                if rm.length > 0:
                    labels[b, sp_off - 1] = input_ids[b, rm.logical_start_pos]

        for c in range(layout.num_chunks[b]):
            lrun = layout.latent_runs[(b, c)]
            if not lrun:
                continue
            lp_open = int(lrun[0]) - 1
            if lp_open < 0:
                continue
            lt_tok_id = input_ids[b, lp_open : lp_open + 1]
            parts.append(_lookup_sorted_token_embeds(
                lt_tok_id, prev_tok_ids_sorted, prev_tok_embeds_sorted
            ))
            pos_parts.append(_gather_mrope_tokens_fast(
                position_ids, bsz_ctx, b,
                torch.tensor([lp_open], device=dev, dtype=torch.long),
            ))
            cur_off = int(sum(p.shape[0] for p in parts) - 1)
            labels[b, cur_off] = -100
            meta_b.append(base.DesignTokenMeta("latent", b, c, -1, 0, lp_open))

        for r_ in range(K):
            for c in range(layout.num_chunks[b]):
                if r_ >= len(layout.latent_runs[(b, c)]):
                    continue
                lm = layout.latent_meta[(b, c, r_)]
                lp = lm.logical_start_pos
                if latent_bank is None:
                    raise RuntimeError("latent_bank is required when K > 0")
                key = (b, c, r_)
                if key in latent_bank:
                    parts.append(latent_bank[key].unsqueeze(0))
                else:
                    parts.append(torch.zeros(1, hidden_size, device=dev, dtype=dt))
                pos_parts.append(_gather_mrope_tokens_fast(
                    position_ids, bsz_ctx, b,
                    torch.tensor([lp], device=dev, dtype=torch.long),
                ))
                cur_off = int(sum(p.shape[0] for p in parts) - 1)
                if (
                    _last_latent_step_label()
                    and r_ == len(layout.latent_runs[(b, c)]) - 1
                ):
                    close_p = int(layout.latent_runs[(b, c)][-1]) + 1
                    labels[b, cur_off] = labels_full[b, close_p]
                meta_b.append(base.DesignTokenMeta("latent", b, c, r_, 0, lp))

        for c in range(layout.num_chunks[b]):
            rm = layout.response_meta[(b, c)]
            rs, re = rm.logical_start_pos, rm.logical_end_pos
            if rm.length <= 0:
                continue
            close_pos = latent_close_pos.get(c)
            cur_idx = torch.arange(rs, re, device=input_ids.device)
            cur_tok = input_ids[b].index_select(0, cur_idx)
            resp_emb = _lookup_sorted_token_embeds(
                cur_tok, prev_tok_ids_sorted, prev_tok_embeds_sorted
            )
            parts.append(resp_emb)
            pos_parts.append(_slice_mrope_span_fast(position_ids, bsz_ctx, b, rs, re))
            cur_start = int(sum(p.shape[0] for p in parts) - rm.length)
            src_end = min(re + 1, labels_full.shape[1])
            n_lab = src_end - (rs + 1)
            if n_lab > 0:
                labels[b, cur_start : cur_start + n_lab] = labels_full[b, rs + 1 : src_end]
                if packed_loss_weights is not None and loss_weights_full is not None:
                    packed_loss_weights[b, cur_start : cur_start + n_lab] = loss_weights_full[b, rs + 1 : src_end]

            for t in range(rm.length):
                lp = rs + t
                if close_pos is not None and lp == close_pos:
                    # ``^</think>^^ `` ^â†' latent close anchor
                    meta_b.append(base.DesignTokenMeta("latent", b, c, K, 0, lp))
                else:
                    meta_b.append(base.DesignTokenMeta("response", b, c, None, t, lp))

        inputs_b = torch.cat(parts, dim=0)
        pos_b_cat = torch.cat(pos_parts, dim=1)
        batch_inputs.append(inputs_b)
        batch_pos.append(pos_b_cat)
        meta_list.append(meta_b)

    inputs = torch.nn.utils.rnn.pad_sequence(batch_inputs, batch_first=True)
    pos = torch.nn.utils.rnn.pad_sequence(
        [p.permute(1, 0) for p in batch_pos], batch_first=True,
    ).permute(0, 2, 1)
    return inputs, pos.permute(1, 0, 2).contiguous(), labels, meta_list, lens, packed_loss_weights


def _build_visibility_bool_vectorized(
    seq_meta: Sequence[Sequence[base.DesignTokenMeta]],
    seq_lengths: Sequence[int],
    *,
    W: int,
    device: torch.device,
    mode: str,
    num_chunks: Optional[Dict[int, int]] = None,
    new_query_tokens: int = 0,
    query_start_per_b: Optional[List[int]] = None,
) -> torch.Tensor:
    """Build boolean visibility matrix for stage1/stage2 in a batched, vectorized way.

    Args:
        seq_meta: Per-batch token metadata for the packed sequence.
        seq_lengths: Valid sequence lengths before padding.
        W: Sliding video window size.
        device: Target device for mask tensors.
        mode: ``"stage1"`` or ``"stage2"`` visibility rules.
        num_chunks: Required in ``stage2`` to compute answer-anchor window.
        new_query_tokens: If >0, only compute visibility for the last
            ``new_query_tokens`` query positions, returning ``[B, N, L]``
            instead of ``[B, L, L]``.  Ignored when ``query_start_per_b`` is set.
        query_start_per_b: Per-sample start positions (in the full packed sequence)
            for the query tokens.  When provided, ``N = max(seq_lengths[b] - start)``
            and each sample's query rows are gathered from its actual positions
            instead of using a uniform tail slice.  Used for incremental KV-cache
            forwards where different samples have different past lengths.

    Returns:
        Bool tensor where ``True`` means key token is visible to query token.
    """
    kinds, chunks, steps, toks, valid = base._meta_to_tensors(seq_meta, seq_lengths, device)
    B, L_max = kinds.shape

    if query_start_per_b is not None:
        N = max(int(seq_lengths[b]) - int(query_start_per_b[b]) for b in range(B))
        if N <= 0:
            return torch.zeros((B, 0, L_max), dtype=torch.bool, device=device)
        q_idx = torch.zeros((B, N), dtype=torch.long, device=device)
        q_valid_mask = torch.zeros((B, N), dtype=torch.bool, device=device)
        for b in range(B):
            s = int(query_start_per_b[b])
            e = int(seq_lengths[b])
            n = max(0, e - s)
            if n > 0:
                q_idx[b, :n] = torch.arange(s, e, device=device)
                q_valid_mask[b, :n] = True
        q_kind = kinds.gather(1, q_idx)[:, :, None]
        q_chunk = chunks.gather(1, q_idx)[:, :, None]
        q_step = steps.gather(1, q_idx)[:, :, None]
        q_tok = toks.gather(1, q_idx)[:, :, None]
        valid_qk = q_valid_mask[:, :, None] & valid[:, None, :]
    else:
        N = int(new_query_tokens) if new_query_tokens > 0 else L_max
        q_kind = kinds[:, -N:, None] if new_query_tokens > 0 else kinds[:, :, None]
        q_chunk = chunks[:, -N:, None] if new_query_tokens > 0 else chunks[:, :, None]
        q_step = steps[:, -N:, None] if new_query_tokens > 0 else steps[:, :, None]
        q_tok = toks[:, -N:, None] if new_query_tokens > 0 else toks[:, :, None]
        valid_qk = (valid[:, -N:, None] if new_query_tokens > 0 else valid[:, :, None]) & valid[:, None, :]

    k_kind = kinds[:, None, :]
    k_chunk = chunks[:, None, :]
    k_step = steps[:, None, :]
    k_tok = toks[:, None, :]

    k_prompt = k_kind == base._KIND_PROMPT
    k_video = k_kind == base._KIND_VIDEO
    k_latent = k_kind == base._KIND_LATENT
    k_query = k_kind == base._KIND_QUERY
    k_response = k_kind == base._KIND_RESPONSE
    k_answer = k_kind == base._KIND_ANSWER

    q_prompt = q_kind == base._KIND_PROMPT
    q_video = q_kind == base._KIND_VIDEO
    q_latent = q_kind == base._KIND_LATENT
    q_query = q_kind == base._KIND_QUERY
    q_response = q_kind == base._KIND_RESPONSE
    q_answer = q_kind == base._KIND_ANSWER

    tok_le = k_tok <= q_tok
    q_win_lo = torch.clamp(q_chunk - int(W) + 1, min=0)
    k_in_q_window = (k_chunk >= q_win_lo) & (k_chunk <= q_chunk)
    k_before_q_chunk = k_chunk < q_chunk
    k_same_chunk = k_chunk == q_chunk
    k_step_lt_q = k_step < q_step
    k_step_eq_q = k_step == q_step

    visible = torch.zeros((B, N, L_max), dtype=torch.bool, device=device)
    visible |= q_prompt & k_prompt & tok_le
    visible |= q_video & (
        k_prompt | (k_video & k_in_q_window & (k_before_q_chunk | (k_same_chunk & tok_le)))
    )
    visible |= q_latent & (
        k_prompt
        | (k_video & k_in_q_window)
        | (k_query & (k_chunk <= q_chunk))
        | (
            k_latent
            & (
                (k_same_chunk & k_step_eq_q)
                | (k_same_chunk & k_step_lt_q)
                | (k_before_q_chunk & (k_step_lt_q | k_step_eq_q))
            )
        )
    )
    visible |= q_query & (
        k_prompt
        | (k_video & k_in_q_window)
        | (k_query & (k_before_q_chunk | (k_same_chunk & tok_le)))
    )
    if mode == "stage2":
        q_after_latent = q_tok >= 0
        _use_resp_blind = _use_response_blind()
        visible |= q_response & (
            (k_prompt if not _use_resp_blind else torch.zeros_like(k_prompt))
            | (k_video & k_in_q_window)
            | (k_latent & (k_chunk <= q_chunk) & q_after_latent)
            | ((k_query & (k_chunk <= q_chunk)) if not _use_resp_blind else torch.zeros_like(k_query))
            | (k_response & (k_before_q_chunk | (k_same_chunk & tok_le)))
        )
        if num_chunks is None:
            raise ValueError("num_chunks is required in stage2 visibility")
        anchor = torch.tensor(
            [int(num_chunks.get(b, 0)) - 1 for b in range(B)],
            device=device,
            dtype=torch.long,
        ).view(B, 1, 1)
        a_win_lo = torch.clamp(anchor - int(W) + 1, min=0)
        a_can_see_video = k_video & (k_chunk >= a_win_lo) & (k_chunk <= anchor) & (anchor >= 0)
        visible |= q_answer & ((k_prompt if not _use_resp_blind else torch.zeros_like(k_prompt)) | a_can_see_video | k_latent | (k_query if not _use_resp_blind else torch.zeros_like(k_query)) | k_response | (k_answer & tok_le))
    elif mode != "stage1":
        raise ValueError(f"unknown mode: {mode}")

    return visible & valid_qk


def _stage1_latent_step_forward_flex_parallel(
    module: torch.nn.Module,
    layout,
    position_ids: torch.Tensor,
    static_prefix: Dict[str, Any],
    latent_bank: Dict[Tuple[int, int, int], torch.Tensor],
    step: int,
    W: int,
    bsz: int,
    stage1_detach_prompt_video: bool = False,
    *,
    include_open_tokens: bool = False,
    open_only: bool = False,
    input_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, list[Tuple[int, int, int]], Optional[torch.Tensor], Optional[list[Tuple[int, int, int]]], Dict[str, float]]:
    """Run one stage-1 latent step with vectorized visibility.

    When ``include_open_tokens=True``, the packed sequence also contains
    ``<think>`` open tokens (``latent_step=-1``).  Their hidden
    states are extracted and returned as ``open_hidden``.

    Returns:
        ``(h_flat, order, open_hidden, open_order, timing)``
        - ``h_flat``: ``[N_active, H]`` hidden vectors for current-step latent tokens.
        - ``order``: ``(batch_id, chunk_id, packed_idx)`` per row.
        - ``open_hidden``: ``[N_open, H]`` hidden at open-token positions (or ``None``).
        - ``open_order``: ``(batch_id, chunk_id, packed_idx)`` per open row (or ``None``).
    """
    t0 = time.perf_counter()
    inputs_embeds, pos_in, seq_meta, current_indices, open_indices, lens = _build_latent_step_sequence_fast(
        layout,
        position_ids,
        latent_bank,
        step,
        bsz,
        static_prefix,
        include_open_tokens=include_open_tokens,
        open_only=open_only,
        input_ids=input_ids,
        module=module if include_open_tokens else None,
    )
    t1 = time.perf_counter()
    sub_lmax = max(lens)
    sub_inputs = inputs_embeds[:, :sub_lmax]
    sub_pos = pos_in[:, :, :sub_lmax]
    if stage1_detach_prompt_video:
        static_lens: List[int] = static_prefix["lens"]
        if static_lens:
            # Safer than torch.where broadcast on large 3D tensors under ZeRO/flex kernels:
            # clone once, then detach each sample's static prompt/video prefix in place.
            sub_inputs = sub_inputs.clone()
            for b_idx, s_len in enumerate(static_lens):
                s = int(s_len)
                if s <= 0:
                    continue
                if s > sub_lmax:
                    s = sub_lmax
                sub_inputs[b_idx, :s] = sub_inputs[b_idx, :s].detach()
    t2 = time.perf_counter()
    sub_hidden, mask_build_ms, forward_ms = _flex_forward_gc(
        module,
        sub_inputs,
        sub_pos,
        tag=f"stage1.step{step}(flex,opt)",
        seq_meta=seq_meta,
        lens=lens,
        W=W,
        mode="stage1",
        use_checkpoint=_stage1_checkpoint_enabled(),
    )
    t4 = time.perf_counter()
    row_batch = torch.tensor([b for b, _, _ in current_indices], device=sub_hidden.device, dtype=torch.long)
    row_index = torch.tensor([idx for _, _, idx in current_indices], device=sub_hidden.device, dtype=torch.long)
    rows = sub_hidden[row_batch, row_index, :].contiguous()
    if rows.numel():
        rows = apply_latent_norm(module, rows)

    open_hidden: Optional[torch.Tensor] = None
    open_order: Optional[list[Tuple[int, int, int]]] = None
    if open_indices:
        ob = torch.tensor([b for b, _, _ in open_indices], device=sub_hidden.device, dtype=torch.long)
        oi = torch.tensor([idx for _, _, idx in open_indices], device=sub_hidden.device, dtype=torch.long)
        open_hidden = apply_latent_norm(module, sub_hidden[ob, oi, :].contiguous())
        open_order = open_indices
        del ob, oi
    else:
        apply_latent_norm(
            module,
            torch.zeros(1, rows.shape[-1], device=rows.device, dtype=rows.dtype),
        )


    del sub_hidden, row_batch, row_index
    timing = {
        "seq_build_ms": (t1 - t0) * 1000.0,
        "slice_ms": (t2 - t1) * 1000.0,
        "mask_build_ms": float(mask_build_ms),
        "forward_ms": float(forward_ms),
        "total_ms": (t4 - t0) * 1000.0,
    }
    return rows, current_indices, open_hidden, open_order, timing


def _build_sdpa_attention_mask(
    vis_bool: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Convert ``[B, Q, KV]`` bool visibility to ``[B, 1, Q, KV]`` SDPA additive float mask."""
    return torch.where(
        vis_bool.unsqueeze(1),
        torch.zeros((), dtype=dtype, device=vis_bool.device),
        torch.full((), torch.finfo(dtype).min, dtype=dtype, device=vis_bool.device),
    )


from contextlib import contextmanager


@contextmanager
def _temporary_gradient_checkpointing_off(module: torch.nn.Module):
    """Disable HF gradient checkpointing on ALL sub-modules temporarily.

    HF registers per-layer hooks via ``gradient_checkpointing_enable`` that
    force ``use_cache=False``.  We walk the full module tree, disable every
    module that has ``gradient_checkpointing=True``, then re-enable on exit.
    """
    disabled: list[torch.nn.Module] = []
    for m in module.modules():
        if getattr(m, "gradient_checkpointing", False):
            m.gradient_checkpointing_disable()
            disabled.append(m)
    try:
        yield
    finally:
        for m in disabled:
            m.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )


def _sdpa_forward_with_cache(
    module: torch.nn.Module,
    sub_inputs: torch.Tensor,
    sub_pos: torch.Tensor,
    *,
    seq_meta: Sequence[Sequence[base.DesignTokenMeta]],
    lens: Sequence[int],
    W: int,
    mode: str,
    num_chunks: Optional[Dict[int, int]] = None,
    past_key_values: Any = None,
    query_start_per_b: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, Any]:
    """Run one SDPA forward with ``use_cache=True``.

    Args:
        query_start_per_b: Per-sample full-sequence positions where the query
            tokens begin.  When provided, each sample's query rows are gathered
            from its actual positions (correct when samples have different past
            lengths).  When ``None``, the full mask ``[B, L, L]`` is built.
        past_key_values: HF-compatible cache object from a previous forward.

    Returns:
        ``(last_hidden_state, updated_past_key_values)``
    """
    vis = _build_visibility_bool_vectorized(
        seq_meta, lens, W=int(W), device=sub_inputs.device, mode=mode, num_chunks=num_chunks,
        query_start_per_b=query_start_per_b,
    )
    # Pad mask KV dimension to actual SDPA key length (past_len + current_len).
    # When max(prev_lens) and max(new_tokens) come from different samples,
    # L_max = max(sr_lens) can be smaller than past_len + current_len.
    if past_key_values is not None:
        past_len = past_key_values.get_seq_length()
        kv_target = past_len + sub_inputs.shape[1]
        if vis.shape[-1] < kv_target:
            B, N = vis.shape[:2]
            pad = torch.zeros((B, N, kv_target - vis.shape[-1]), dtype=torch.bool, device=vis.device)
            vis = torch.cat([vis, pad], dim=-1)
    attn_mask = _build_sdpa_attention_mask(vis, sub_inputs.dtype)
    del vis
    with _use_attn_impl(module, "sdpa"), _temporary_gradient_checkpointing_off(module):
        out = module.model(
            inputs_embeds=sub_inputs,
            position_ids=sub_pos,
            attention_mask=attn_mask,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
            output_hidden_states=False,
        )
    return out.last_hidden_state, out.past_key_values


def _use_sdpa_kv_stage1() -> bool:
    """Opt-in SDPA + past_key_values for stage-1 (``STREAMING_LATENT_SDPA_KV``)."""
    v = os.environ.get("STREAMING_LATENT_SDPA_KV", "0").strip().lower()
    return v in ("1", "true", "yes")


def _last_latent_step_label() -> bool:
    """Supervise the last latent step to predict ``</think>`` (``STREAMING_LATENT_LAST_STEP_LABEL``)."""
    v = os.environ.get("STREAMING_LATENT_LAST_STEP_LABEL", "0").strip().lower()
    return v in ("1", "true", "yes")



def _run_latent_reasoning_sdpa_kv(
    module: torch.nn.Module,
    input_ids: torch.Tensor,
    layout,
    position_ids: torch.Tensor,
    prompt_embeds: Dict[int, torch.Tensor],
    video_embeds: Dict[Tuple[int, int], torch.Tensor],
    static_prefix: Dict[str, Any],
    K: int,
    W: int,
    bsz: int,
    stage1_detach_prompt_video: bool = False,
    global_step: int = -1,
) -> Tuple[Dict[Tuple[int, int, int], torch.Tensor], Dict[str, Any]]:
    """SDPA+KV cache stage-1 matching inference latent chain exactly.

    1. Prefill: prefix + open tokens → bank[:,:,0] + past_kv
    2. K incremental steps: only new latent tokens each step,
       using bank[:,:,0..K-1] as inputs, storing outputs in bank[:,:,1..K].

    Enabled by ``STREAMING_LATENT_SDPA_KV=1``.
    """
    stage_t0 = time.perf_counter()
    per_step_timing: list[Dict[str, Any]] = []
    hidden_size = base._infer_hidden_size(prompt_embeds, video_embeds)
    cmax = max((int(layout.num_chunks.get(b, 0)) for b in range(bsz)), default=0)
    if cmax <= 0:
        return (
            {},
            {"stage1_total_ms": 0.0, "stage1_per_step": [], "stage1_path": "sdpa_kv"},
        )

    dev = next(iter(prompt_embeds.values())).device
    dt = next(iter(prompt_embeds.values())).dtype
    bank: Dict[Tuple[int, int, int], torch.Tensor] = {}

    # --- Prefill: open tokens only → bank[:,:,0] ---
    t0 = time.perf_counter()
    s_open_inputs, s_open_pos, s_open_meta, _, s_open_indices, s_open_lens = \
        _build_latent_step_sequence_fast(
            layout, position_ids, bank, step=0, bsz=bsz, static_prefix=static_prefix,
            include_open_tokens=True, open_only=True, input_ids=input_ids, module=module,
        )
    sub_lmax = max(s_open_lens)
    s_open_inputs_trim = s_open_inputs[:, :sub_lmax]
    s_open_pos_trim = s_open_pos[:, :, :sub_lmax]

    # Pass 1: grad + no cache (HF checkpointing safe, low memory)
    # NOTE: do NOT use _use_attn_impl("sdpa") here — the context manager would
    # restore the original attn impl after exit, but HF's per-layer gradient
    # checkpoint recomputes during backward, when the original impl is active again.
    # This causes a CheckpointError (different saved tensor count).  Instead, rely on
    # the default "streaming_attention" → flex_attention_forward, which falls back to
    # native F.scaled_dot_product_attention when video_block_mask is None.
    vis = _build_visibility_bool_vectorized(
        s_open_meta, s_open_lens, W=int(W), device=dev, mode="stage1",
    )
    attn_mask = _build_sdpa_attention_mask(vis, s_open_inputs_trim.dtype)
    del vis
    out = module.model(
        inputs_embeds=s_open_inputs_trim,
        position_ids=s_open_pos_trim,
        attention_mask=attn_mask,
        use_cache=False,
        return_dict=True,
        output_hidden_states=False,
    )
    s_open_hidden = out.last_hidden_state

    # Pass 2: populate KV cache under no_grad (no activation storage, ~21 GB KV only)
    with torch.no_grad():
        _, past_kv = _sdpa_forward_with_cache(
            module, s_open_inputs_trim, s_open_pos_trim,
            seq_meta=s_open_meta, lens=s_open_lens, W=W, mode="stage1",
        )
    t1 = time.perf_counter()

    if s_open_indices:
        for (b, c, idx_in_seq) in s_open_indices:
            bank[(int(b), int(c), 0)] = apply_latent_norm(
                module, s_open_hidden[int(b), int(idx_in_seq), :].contiguous()
            )
    else:
        apply_latent_norm(
            module,
            torch.zeros(
                1,
                s_open_hidden.shape[-1],
                device=s_open_hidden.device,
                dtype=s_open_hidden.dtype,
            ),
        )
    del s_open_hidden
    per_step_timing.append({
        "step": -1,
        "active_chunk_count": len(s_open_indices),
        "seq_build_ms": (t1 - t0) * 1000.0,
        "forward_ms": 0.0,  # included in seq_build for prefill
        "total_ms": (t1 - t0) * 1000.0,
        "path": "sdpa_kv_prefill_open",
    })

    # --- K incremental latent steps ---
    prev_meta = s_open_meta
    prev_lens = s_open_lens
    for r in range(K):
        t0r = time.perf_counter()
        sr_inputs, sr_pos, sr_meta, sr_current, _, sr_lens = _build_latent_step_sequence_fast(
            layout, position_ids, bank, step=r, bsz=bsz, static_prefix=static_prefix,
            include_open_tokens=True, input_ids=input_ids, module=module,
        )
        new_tokens_per_b = [sr_lens[b] - prev_lens[b] for b in range(bsz)]
        max_new = max(new_tokens_per_b) if new_tokens_per_b else 0
        if max_new <= 0:
            prev_meta = sr_meta
            prev_lens = sr_lens
            per_step_timing.append({
                "step": r, "active_chunk_count": 0,
                "total_ms": 0.0, "path": "sdpa_kv_incremental_skip",
            })
            continue

        sub_lmax_r = max(sr_lens)
        new_inputs = torch.zeros((bsz, max_new, hidden_size), device=dev, dtype=dt)
        new_pos = torch.zeros((bsz, 3, max_new), device=dev, dtype=position_ids.dtype)
        for b in range(bsz):
            n = new_tokens_per_b[b]
            if n > 0:
                start = sr_lens[b] - n
                new_inputs[b, :n] = sr_inputs[b, start:sr_lens[b]]
                new_pos[b, :, :n] = sr_pos[:, b, start:sr_lens[b]]
        t1r = time.perf_counter()

        new_pos_qwen = new_pos.permute(1, 0, 2).contiguous()
        step_hidden, past_kv = _sdpa_forward_with_cache(
            module, new_inputs, new_pos_qwen,
            seq_meta=sr_meta, lens=sr_lens, W=W, mode="stage1",
            past_key_values=past_kv, query_start_per_b=list(prev_lens),
        )
        t2r = time.perf_counter()

        if sr_current:
            _norm_applied = False
            for (b, c, idx_in_seq), h_vec in zip(sr_current, step_hidden):
                new_start = sr_lens[int(b)] - new_tokens_per_b[int(b)]
                local_idx = int(idx_in_seq) - new_start
                if 0 <= local_idx < int(step_hidden.shape[1]):
                    bank[(int(b), int(c), int(r) + 1)] = apply_latent_norm(
                        module, step_hidden[int(b), local_idx, :].contiguous()
                    )
                    _norm_applied = True
            if not _norm_applied:
                apply_latent_norm(
                    module, torch.zeros(1, hidden_size, device=dev, dtype=dt)
                )
        else:
            apply_latent_norm(
                module, torch.zeros(1, hidden_size, device=dev, dtype=dt)
            )

        del step_hidden, new_inputs, sr_inputs
        prev_meta = sr_meta
        prev_lens = sr_lens
        per_step_timing.append({
            "step": r,
            "active_chunk_count": len(sr_current),
            "seq_build_ms": (t1r - t0r) * 1000.0,
            "forward_ms": (t2r - t1r) * 1000.0,
            "total_ms": (t2r - t0r) * 1000.0,
            "path": "sdpa_kv_incremental",
            "new_tokens": max_new,
        })

    stage_t1 = time.perf_counter()
    return bank, {
        "stage1_total_ms": (stage_t1 - stage_t0) * 1000.0,
        "stage1_per_step": per_step_timing,
        "stage1_path": "sdpa_kv",
    }


def _precompute_open_embeds(
    module: torch.nn.Module,
    layout,
    input_ids: torch.Tensor,
    static_prefix: Dict[str, Any],
    bsz: int,
    target_dtype: torch.dtype,
) -> None:
    """Precompute <think> token embeddings once and cache in static_prefix.

    Avoids calling ``module.get_input_embeddings()`` inside every K-loop iteration,
    which would trigger redundant ZeRO-3 all-gather parameter collects.
    """
    all_open_tids: List[int] = []
    for b in range(bsz):
        for c in range(int(layout.num_chunks.get(b, 0))):
            lrun = layout.latent_runs.get((b, c))
            if lrun:
                lp_open = int(lrun[0]) - 1
                if lp_open >= 0:
                    all_open_tids.append(int(input_ids[b, lp_open].item()))
    if not all_open_tids:
        static_prefix["open_embeds_map"] = {}
        return
    emb_w = module.get_input_embeddings()
    uniq_tids = sorted(set(all_open_tids))
    tid_tensor = torch.tensor(uniq_tids, device=input_ids.device, dtype=torch.long)
    tid_embeds = emb_w(tid_tensor).to(dtype=target_dtype)
    static_prefix["open_embeds_map"] = {tid: tid_embeds[i] for i, tid in enumerate(uniq_tids)}


def _run_latent_reasoning_flex_parallel(
    module: torch.nn.Module,
    input_ids: torch.Tensor,
    layout,
    position_ids: torch.Tensor,
    prompt_embeds: Dict[int, torch.Tensor],
    video_embeds: Dict[Tuple[int, int], torch.Tensor],
    static_prefix: Dict[str, Any],
    K: int,
    W: int,
    bsz: int,
    stage1_detach_prompt_video: bool = False,
    global_step: int = -1,
) -> Tuple[Dict[Tuple[int, int, int], torch.Tensor], Dict[str, Any], Optional[Dict[Tuple[int, int], torch.Tensor]]]:
    """Run the full latent-reasoning loop and build the latent vector bank.

    Matches inference's coconut-style latent chain exactly:

    1. Forward prefix + ``<think>`` tokens → hidden stored in ``bank[:,:,0]``.
    2. For r in 0..K-1: forward prefix + open + latent steps 0..r,
       using ``bank[:,:,0..r]`` as inputs, store result in ``bank[:,:,r+1]``.

    After the loop, ``bank[:,:,i]`` for i=0..K holds the hidden states produced
    by each successive coconut step, matching the sequential KV-cache forwards
    in inference.

    When ``STREAMING_LATENT_SDPA_KV=1``, routes to the SDPA+KV cache path for
    ~4x stage-1 speedup.
    """
    if "open_embeds_map" not in static_prefix:
        _precompute_open_embeds(
            module, layout, input_ids, static_prefix, bsz,
            next(iter(prompt_embeds.values())).dtype,
        )
    if _use_sdpa_kv_stage1():
        bank, timings = _run_latent_reasoning_sdpa_kv(
            module, input_ids, layout, position_ids,
            prompt_embeds, video_embeds, static_prefix,
            K, W, bsz, stage1_detach_prompt_video, global_step,
        )
        return bank, timings
    stage_t0 = time.perf_counter()
    per_step_timing: list[Dict[str, Any]] = []
    hidden_size = base._infer_hidden_size(prompt_embeds, video_embeds)
    cmax = max((int(layout.num_chunks.get(b, 0)) for b in range(bsz)), default=0)
    if cmax <= 0:
        return (
            {},
            {
                "stage1_total_ms": 0.0,
                "stage1_per_step": [],
            },
        )

    dev = next(iter(prompt_embeds.values())).device
    dt = next(iter(prompt_embeds.values())).dtype
    # bank[(b,c,0)] = h_open from <think> forward
    # bank[(b,c,1..K)] = outputs from latent steps 0..K-1
    bank: Dict[Tuple[int, int, int], torch.Tensor] = {}

    # --- Step -1 (pre-forward): open tokens only → bank[:,:,0] ---
    _, _, open_hidden, open_order, _ = _stage1_latent_step_forward_flex_parallel(
        module,
        layout,
        position_ids,
        static_prefix,
        bank,
        0,
        W,
        bsz,
        stage1_detach_prompt_video=bool(stage1_detach_prompt_video),
        include_open_tokens=True,
        open_only=True,
        input_ids=input_ids,
    )
    if open_hidden is not None and open_order:
        for i, (b, c, _idx) in enumerate(open_order):
            bank[(int(b), int(c), 0)] = open_hidden[i]

    # --- K latent steps with bank inputs ---
    for r in range(K):
        h_flat, order, _, _, step_t = _stage1_latent_step_forward_flex_parallel(
            module,
            layout,
            position_ids,
            static_prefix,
            bank,
            r,
            W,
            bsz,
            stage1_detach_prompt_video=bool(stage1_detach_prompt_video),
            include_open_tokens=True,
            input_ids=input_ids,
        )
        step_t["step"] = int(r)
        step_t["active_chunk_count"] = int(len(order))
        per_step_timing.append(step_t)

        if order:
            for (b, c, _idx), h in zip(order, h_flat):
                bank[(int(b), int(c), int(r) + 1)] = h
    stage_t1 = time.perf_counter()
    return bank, {
        "stage1_total_ms": (stage_t1 - stage_t0) * 1000.0,
        "stage1_per_step": per_step_timing,
    }


def _teacher_forcing_forward_flex_parallel(
    module: torch.nn.Module,
    batch: Dict[str, Any],
    layout,
    answer_meta,
    static_prefix: Dict[str, Any],
    latent_bank: Optional[Dict[Tuple[int, int, int], torch.Tensor]],
    K: int,
    W: int,
    bsz: int,
    compute_loss_breakdown: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run stage-2 teacher forcing with vectorized visibility and compute CE loss.

    This path preserves baseline semantics: packed stage-2 sequence construction is reused
    from ``base.build_teacher_forcing_sequence``; only stage-2 visibility building is
    replaced with the vectorized implementation in this module.
    """
    t0 = time.perf_counter()
    inputs_embeds, pos_in, labels, seq_meta, lens, packed_loss_weights = _build_teacher_forcing_sequence_fast(
        module,
        batch,
        layout,
        answer_meta,
        static_prefix,
        latent_bank,
        K,
        bsz,
    )
    t1 = time.perf_counter()
    sub_lmax = max(lens)
    sub_inputs = inputs_embeds[:, :sub_lmax]
    sub_pos = pos_in[:, :, :sub_lmax]
    sub_labels = labels[:, :sub_lmax]
    sub_num_chunks = {i: int(layout.num_chunks.get(i, 0)) for i in range(bsz)}
    t2 = time.perf_counter()
    hidden, mask_build_ms, forward_ms = _flex_forward_gc(
        module,
        sub_inputs,
        sub_pos,
        tag="stage2(flex,opt)",
        seq_meta=seq_meta,
        lens=lens,
        W=W,
        mode="stage2",
        num_chunks=sub_num_chunks,
    )
    t4 = time.perf_counter()
    valid_mask = sub_labels.ne(-100)
    if valid_mask.any():
        hidden_valid = hidden[valid_mask]
        labels_valid = sub_labels[valid_mask]
    else:
        hidden_valid = hidden[:, :1, :].reshape(-1, hidden.size(-1))
        labels_valid = sub_labels[:, :1].reshape(-1)
    logits_valid = module.lm_head(hidden_valid)
    num_classes = int(logits_valid.size(-1))
    ce_weight = batch.get("ce_weight")
    ce_weight_arg: Optional[torch.Tensor] = None
    if ce_weight is not None:
        # Keep loss weighting semantics aligned with original SFT collator.
        w = ce_weight.to(device=logits_valid.device, dtype=logits_valid.dtype)
        # Collator may use ``text_config.vocab_size`` while ``lm_head`` matches padded / full
        # embedding vocab (e.g. Qwen2.5-VL); ``F.cross_entropy`` requires len(weight) == C.
        if w.numel() != num_classes:
            if w.numel() < num_classes:
                w_full = torch.ones(num_classes, device=w.device, dtype=w.dtype)
                w_full[: w.numel()] = w
                ce_weight_arg = w_full
            else:
                ce_weight_arg = w[:num_classes].contiguous()
        else:
            ce_weight_arg = w

    # Diagnostic: show exact loss computation positions
    _show_seq_env = os.environ.get("STREAMING_LATENT_GC_DESIGN_SHOW_SEQ", "0").strip()
    if _show_seq_env not in ("0", "") and _is_rank0():
        _show_every = int(_show_seq_env) if _show_seq_env.isdigit() and int(_show_seq_env) > 1 else 1
        _gs = batch.get("_global_step", 0)
        if _gs % _show_every == 0:
            input_ids = batch["input_ids"]
            tokenizer_obj = batch.get("_tokenizer")
            with torch.no_grad():
                for b in range(min(bsz, 1)):
                    print(f"\n[show_latent_seq] step={_gs} b={b}, packed_len={lens[b]}, "
                          f"supervised={int(valid_mask[b].sum())}, "
                          f"ce_weight={'yes' if ce_weight_arg is not None else 'no'}")
                    print(f"  input=emb(tok[p]) at MRoPE=p, label=tok[p+1], loss NO shift")
                    print(f"  --- Supervised positions (hidden[j] -> label) ---")
                    count = 0
                    sup_idx = 0
                    for j in range(lens[b]):
                        lab = int(sub_labels[b, j].item())
                        if lab == -100:
                            continue
                        meta = seq_meta[b][j] if j < len(seq_meta[b]) else None
                        kind = meta.kind if meta else "?"
                        orig_pos = meta.logical_pos if meta else -1
                        tok_at_pos = int(input_ids[b, orig_pos].item()) if orig_pos >= 0 else -1
                        actual_input = tok_at_pos
                        # ce_weight for this label + per-token packed_loss_weights
                        w_val = float(ce_weight_arg[lab].item()) if ce_weight_arg is not None and lab < ce_weight_arg.numel() else 1.0
                        if packed_loss_weights is not None and j < packed_loss_weights.shape[1]:
                            w_val *= float(packed_loss_weights[b, j].item())
                        # Top prediction from logits
                        top_pred = int(logits_valid[sup_idx].argmax().item())
                        if tokenizer_obj is not None:
                            actual_str = tokenizer_obj.decode([actual_input]) if actual_input >= 0 else "?"
                            lab_str = tokenizer_obj.decode([lab])
                            pred_str = tokenizer_obj.decode([top_pred])
                        else:
                            actual_str = str(actual_input)
                            lab_str = str(lab)
                            pred_str = str(top_pred)
                        correct = "✓" if top_pred == lab else "✗"
                        print(f"  [{j:4d}] kind={kind:8s} pos={orig_pos:5d} "
                              f"emb_in={actual_input:6d}({actual_str!r:12s}) → "
                              f"label={lab:6d}({lab_str!r:12s}) "
                              f"pred={top_pred:6d}({pred_str!r:12s}) {correct} "
                              f"w={w_val:.2f}")
                        sup_idx += 1
                        count += 1
                        if count >= 100:
                            print(f"  ... (showing first 100 of {int(valid_mask[b].sum())})")
                            break
                    print()

    if valid_mask.any():
        if packed_loss_weights is not None:
            sub_weights = packed_loss_weights[:, :sub_lmax]
            weights_valid = sub_weights[valid_mask]
            per_token_ce = F.cross_entropy(
                logits_valid, labels_valid, weight=ce_weight_arg, reduction="none",
            )
            loss = (per_token_ce * weights_valid).sum() / weights_valid.sum().clamp(min=1e-8)
        else:
            loss = F.cross_entropy(
                logits_valid, labels_valid, weight=ce_weight_arg, reduction="mean",
            )
    else:
        loss = torch.zeros((), device=sub_inputs.device, dtype=inputs_embeds.dtype)

    loss_breakdown: Optional[Dict[str, float]] = None
    if compute_loss_breakdown and valid_mask.any():
        with torch.no_grad():
            per_token_ce = F.cross_entropy(
                logits_valid, labels_valid, reduction="none"
            )
            tokenizer_obj = batch.get("_tokenizer")
            silent_id = None
            response_id_bd = None
            lr_end_id = None
            eos_id_bd = None
            newline_id = 198
            if tokenizer_obj is not None:
                silent_id = tokenizer_obj.convert_tokens_to_ids("<silent>")
                response_id_bd = tokenizer_obj.convert_tokens_to_ids("<response>")
                lr_end_id = tokenizer_obj.convert_tokens_to_ids("</latent_think>")
                eos_id_bd = tokenizer_obj.convert_tokens_to_ids("<|im_end|>")

            format_token_ids = set()
            for _fid in [silent_id, response_id_bd, lr_end_id, eos_id_bd, newline_id]:
                if _fid is not None and (tokenizer_obj is None or _fid != tokenizer_obj.unk_token_id):
                    format_token_ids.add(int(_fid))

            is_format = torch.zeros_like(labels_valid, dtype=torch.bool)
            for fid in format_token_ids:
                is_format |= (labels_valid == fid)

            is_answer = torch.zeros_like(labels_valid, dtype=torch.bool)
            if response_id_bd is not None and eos_id_bd is not None:
                in_ans = False
                for i in range(labels_valid.shape[0]):
                    lab = int(labels_valid[i].item())
                    if lab == int(response_id_bd):
                        in_ans = True
                    elif in_ans and lab != int(eos_id_bd) and lab not in format_token_ids:
                        is_answer[i] = True
                    if lab == int(eos_id_bd):
                        in_ans = False

            is_content = ~is_format & ~is_answer

            loss_breakdown = {}
            if is_format.any():
                loss_breakdown["loss_format"] = float(per_token_ce[is_format].mean().item())
                loss_breakdown["n_format"] = int(is_format.sum().item())
            else:
                loss_breakdown["loss_format"] = 0.0
                loss_breakdown["n_format"] = 0
            if is_answer.any():
                loss_breakdown["loss_answer"] = float(per_token_ce[is_answer].mean().item())
                loss_breakdown["n_answer"] = int(is_answer.sum().item())
            else:
                loss_breakdown["loss_answer"] = 0.0
                loss_breakdown["n_answer"] = 0
            if is_content.any():
                loss_breakdown["loss_content"] = float(per_token_ce[is_content].mean().item())
                loss_breakdown["n_content"] = int(is_content.sum().item())
            else:
                loss_breakdown["loss_content"] = 0.0
                loss_breakdown["n_content"] = 0
            loss_breakdown["loss_total"] = float(per_token_ce.mean().item())
            del per_token_ce

    t5 = time.perf_counter()
    del hidden, valid_mask, hidden_valid, labels_valid, logits_valid
    timing = {
        "seq_build_ms": (t1 - t0) * 1000.0,
        "slice_ms": (t2 - t1) * 1000.0,
        "mask_build_ms": float(mask_build_ms),
        "forward_ms": float(forward_ms),
        "loss_ms": (t5 - t4) * 1000.0,
        "stage2_total_ms": (t5 - t0) * 1000.0,
    }
    if loss_breakdown is not None:
        timing["loss_breakdown"] = loss_breakdown
    return loss.to(dtype=inputs_embeds.dtype), timing


def _summarize_chunk_mix(layout, bsz: int) -> Dict[str, Any]:
    per_sample = []
    total_chunks = 0
    implicit_chunks = 0
    explicit_chunks = 0
    for b in range(bsz):
        nc = int(layout.num_chunks.get(b, 0))
        imp_b = 0
        for c in range(nc):
            has_latent = len(layout.latent_runs.get((b, c), [])) > 0
            if has_latent:
                imp_b += 1
        exp_b = nc - imp_b
        total_chunks += nc
        implicit_chunks += imp_b
        explicit_chunks += exp_b
        per_sample.append(
            {
                "batch_idx": int(b),
                "total_chunks": int(nc),
                "implicit_chunks": int(imp_b),
                "explicit_chunks": int(exp_b),
            }
        )
    implicit_ratio = (float(implicit_chunks) / float(total_chunks)) if total_chunks > 0 else 0.0
    return {
        "total_chunks": int(total_chunks),
        "implicit_chunks": int(implicit_chunks),
        "explicit_chunks": int(explicit_chunks),
        "implicit_ratio": float(implicit_ratio),
        "explicit_ratio": float(1.0 - implicit_ratio if total_chunks > 0 else 0.0),
        "per_sample": per_sample,
    }


def _use_response_blind() -> bool:
    """Whether to blind RESPONSE/ANSWER from PROMPT/QUERY (``STREAMING_LATENT_RESPONSE_BLIND``).

    When enabled (default off), RESPONSE and ANSWER tokens lose direct visibility
    of PROMPT and QUERY tokens, forcing information flow through reasoning tokens
    (LATENT).
    """
    return os.environ.get("STREAMING_LATENT_RESPONSE_BLIND", "0").strip() not in ("0", "", "false", "False")


def _latent_k_warmup_steps() -> int:
    return int(os.environ.get("STREAMING_LATENT_K_WARMUP_STEPS", "0"))


def _latent_k_warmup_ratio() -> float:
    return float(os.environ.get("STREAMING_LATENT_K_WARMUP_RATIO", "0.6"))


def streaming_latent_gc_design_flex_parallel_training_step(
    module: torch.nn.Module,
    batch: Dict[str, Any],
    *,
    latent_token_id: int,
    sliding_window: int,
    model_type: str,
    tokenizer: Any = None,
    debug_profile: bool = False,
    debug_profile_every: int = 1,
    global_step: Optional[int] = None,
    return_debug: bool = False,
    stage1_detach_prompt_video: bool = False,
) -> Any:
    """End-to-end optimized training step for latent GC-design flex branch.

    Compared with baseline ``streaming_latent_gc_design_flex_training_step``, this function
    keeps the same model/data semantics and loss definition, but uses vectorized visibility
    construction in both stage-1 latent reasoning and stage-2 teacher forcing.
    """
    del model_type
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    video_mask = batch["video_mask"]
    position_ids = batch["position_ids"]
    bsz, seq_len = input_ids.shape
    ltid = int(batch["latent_token_id"]) if "latent_token_id" in batch else int(latent_token_id)
    layout = base._build_layout(
        input_ids=input_ids,
        labels=labels,
        video_mask=video_mask,
        latent_token_id=ltid,
    )
    W = int(sliding_window)
    K = base._assert_uniform_k(layout, bsz)
    K = _assert_global_uniform_k(K, input_ids.device)
    _gs = int(-1 if global_step is None else global_step)

    k_warmup_abs = _latent_k_warmup_steps()
    k_warmup_ratio = _latent_k_warmup_ratio()
    if k_warmup_abs > 0:
        warmup_steps = k_warmup_abs
    elif k_warmup_ratio > 0.0:
        _max_steps = int(batch.get("_max_steps", 0) or 0)
        warmup_steps = int(k_warmup_ratio * _max_steps) if _max_steps > 0 else 0
    else:
        warmup_steps = 0

    if warmup_steps > 0 and _gs >= 0 and K > 0:
        effective_K = int(K * min(1.0, _gs / warmup_steps))
    else:
        effective_K = K

    stage0_t0 = time.perf_counter()
    prompt_embeds, video_embeds, _, _ = base.prepare_prompt_video_embeddings(module, batch, layout)
    static_prefix = _build_stage_static_prefix(
        layout, input_ids, module, position_ids, prompt_embeds, video_embeds, bsz
    )
    answer_meta = base._build_answer_meta(layout, labels, bsz, seq_len)
    stage0_t1 = time.perf_counter()
    bank: Optional[Dict[Tuple[int, int, int], torch.Tensor]] = None
    stage1_timing: Dict[str, Any] = {
        "stage1_total_ms": 0.0,
        "stage1_per_step": [],
    }
    if effective_K > 0:
        bank, stage1_timing = _run_latent_reasoning_flex_parallel(
            module,
            input_ids,
            layout,
            position_ids,
            prompt_embeds,
            video_embeds,
            static_prefix,
            effective_K,
            W,
            bsz,
            stage1_detach_prompt_video=bool(stage1_detach_prompt_video),
            global_step=_gs,
        )
        _maybe_empty_cache_after_stage1()
    # Compute loss breakdown every debug_profile_every steps
    if tokenizer is not None:
        batch["_tokenizer"] = tokenizer
    should_breakdown = bool(debug_profile) and (
        global_step is None or int(global_step) % max(1, int(debug_profile_every)) == 0
    )
    _show_seq_env = os.environ.get("STREAMING_LATENT_GC_DESIGN_SHOW_SEQ", "0").strip()
    if _show_seq_env not in ("0", "") and tokenizer is not None:
        batch["_global_step"] = int(global_step) if global_step is not None else 0
    loss, stage2_timing = _teacher_forcing_forward_flex_parallel(
        module,
        batch,
        layout,
        answer_meta,
        static_prefix,
        bank,
            effective_K,
            W,
            bsz,
            compute_loss_breakdown=should_breakdown and tokenizer is not None,
        )
    batch.pop("_tokenizer", None)
    chunk_mix = _summarize_chunk_mix(layout, bsz)
    stage1_total_ms = stage1_timing.get("stage1_total_ms", 0.0)
    stage2_total_ms = stage2_timing.get("stage2_total_ms", 0.0)
    profile = {
        "step": int(-1 if global_step is None else global_step),
        "K": int(K),
        "effective_K": int(effective_K),
        "K_warmup": int(warmup_steps),
        "chunks": chunk_mix.get("total_chunks", 0),
        "implicit_ratio": chunk_mix.get("implicit_ratio", 0.0),
        "ms": {
            "s0": round((stage0_t1 - stage0_t0) * 1000.0),
            "s1": round(stage1_total_ms),
            "s2": round(stage2_total_ms),
            "total": round((stage0_t1 - stage0_t0) * 1000.0 + stage1_total_ms + stage2_total_ms),
        },
    }
    loss_breakdown = stage2_timing.get("loss_breakdown")
    if loss_breakdown:
        profile["loss"] = {
            "format": round(loss_breakdown["loss_format"], 4),
            "answer": round(loss_breakdown.get("loss_answer", 0.0), 4),
            "content": round(loss_breakdown["loss_content"], 4),
            "total": round(loss_breakdown["loss_total"], 4),
            "n_fmt": loss_breakdown["n_format"],
            "n_ans": loss_breakdown.get("n_answer", 0),
            "n_cont": loss_breakdown["n_content"],
        }
    should_log = bool(debug_profile) and (
        global_step is None or int(global_step) % max(1, int(debug_profile_every)) == 0
    )
    if should_log and not _is_rank0():
        should_log = False
    if return_debug:
        return loss, (profile if should_log else None)
    return loss


def latent_gc_flex_train_step_opt(
    module: torch.nn.Module,
    batch: Dict[str, Any],
    *,
    latent_token_id: int,
    sliding_window: int,
    model_type: str,
    tokenizer: Any = None,
    debug_profile: bool = False,
    debug_profile_every: int = 1,
    global_step: Optional[int] = None,
    return_debug: bool = False,
    stage1_detach_prompt_video: bool = False,
) -> Any:
    """Clear alias for optimized GC-design flex latent training step."""
    return streaming_latent_gc_design_flex_parallel_training_step(
        module,
        batch,
        latent_token_id=latent_token_id,
        sliding_window=sliding_window,
        model_type=model_type,
        tokenizer=tokenizer,
        debug_profile=debug_profile,
        debug_profile_every=debug_profile_every,
        global_step=global_step,
        return_debug=return_debug,
        stage1_detach_prompt_video=stage1_detach_prompt_video,
    )


def log_latent_gc_flex_train_step_opt(batch: Dict[str, Any], loss: torch.Tensor) -> None:
    base.log_latent_gc_design_training_step(batch, loss)

