"""
Gradient-checkpoint streaming latent forward per ``gradient_checkpoint_streaming_latent_design.md``.

- No KV cache / no ``past_key_values`` / ``use_cache=False``
- Stage 0: prompt + video embeddings only (no LM)
- Stage 1: ``K`` LM forwards (strict-parallel latent visibility, dense mask)
- Stage 2: one teacher-forcing LM forward (response + optional answer), CE loss

"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from latentstream.model.streaming_latent_layout import (
    BatchLayout,
    BlockMeta,
    TokenMeta as S1TokenMeta,
    KIND_PROMPT,
    KIND_VIDEO,
    KIND_LATENT,
    KIND_QUERY,
    KIND_RESPONSE,
    KIND_ANSWER,
    KIND_THINK,
    KIND_PAD,
    _use_attn_impl,
    _build_layout,
    _build_s1_seq,
    _mrope_token,
    _position_ids_batch_size,
    _slice_video_pixels,
)
from torch.nn.attention.flex_attention import BlockMask

from latentstream.model.streaming_attention import (
    build_stage3_response_block_mask,
    create_mask,
    generate_latent_gc_mask_mod,
)


@dataclass(frozen=True)
class DesignTokenMeta:
    """Metadata for one packed token used when building visibility masks."""

    kind: str
    batch_id: int
    chunk_id: Optional[int]
    latent_step: Optional[int]
    token_idx: int
    logical_pos: int


def _num_latent_steps(layout: BatchLayout, b: int) -> int:
    nc = layout.num_chunks.get(b, 0)
    if nc == 0:
        return 0
    return len(layout.latent_runs[(b, 0)])


def _assert_uniform_k(layout: BatchLayout, bsz: int) -> int:
    ks = [_num_latent_steps(layout, b) for b in range(bsz) if layout.num_chunks.get(b, 0) > 0]
    if not ks:
        return 0
    k0 = ks[0]
    for k in ks[1:]:
        if k != k0:
            raise ValueError(f"latent steps must match across batch rows, got {ks}")
    return k0


def _build_answer_meta(
    layout: BatchLayout,
    labels: torch.Tensor,
    bsz: int,
    seq_len: int,
) -> Dict[int, Optional[BlockMeta]]:
    out: Dict[int, Optional[BlockMeta]] = {}
    for b in range(bsz):
        nc = layout.num_chunks.get(b, 0)
        if nc == 0:
            out[b] = None
            continue
        le = layout.response_meta[(b, nc - 1)].logical_end_pos
        if le >= seq_len:
            out[b] = None
            continue
        tail = labels[b, le:]
        if tail.numel() == 0 or (tail == -100).all():
            out[b] = None
            continue
        out[b] = BlockMeta(
            "answer", b, None, None, seq_len - le, le, seq_len,
        )
    return out


def prepare_prompt_video_embeddings(
    module: torch.nn.Module,
    batch: Dict[str, Any],
    layout: BatchLayout,
) -> Tuple[Dict[int, torch.Tensor], Dict[Tuple[int, int], torch.Tensor], List[List[S1TokenMeta]], List[int]]:
    """Build prompt/video embeddings once and split them by (batch, chunk)."""
    input_ids = batch["input_ids"]
    position_ids = batch["position_ids"]
    video_mask_raw = batch["video_mask"]
    pix_all = batch.get("pixel_values_videos")
    grid_all = batch.get("video_grid_thw")
    bsz = input_ids.shape[0]

    s1_ids, s1_pos, s1_vm, s1_meta, s1_lens = _build_s1_seq(
        input_ids, position_ids, video_mask_raw, layout,
    )
    dev = s1_ids.device
    dt = module.get_input_embeddings().weight.dtype

    embeds = module.get_input_embeddings()(s1_ids).to(dtype=dt)

    if pix_all is not None and grid_all is not None:
        pix_parts, grid_parts = [], []
        for b in range(bsz):
            nc = layout.num_chunks[b]
            if nc <= 0:
                continue
            g0 = layout.clip_global_index[(b, 0)]
            g1 = layout.clip_global_index[(b, nc - 1)] + 1
            p, g = _slice_video_pixels(pix_all, grid_all, g0, g1)
            if p is not None:
                pix_parts.append(p)
                grid_parts.append(g)
        if pix_parts:
            pix_cat = torch.cat(pix_parts, 0)
            grid_cat = torch.cat(grid_parts, 0)
            vis_dtype = (
                module.visual.get_dtype()
                if hasattr(module.visual, "get_dtype")
                else next(module.visual.parameters()).dtype
            )
            vid_emb = module.visual(pix_cat.type(vis_dtype), grid_thw=grid_cat)
            vid_emb = vid_emb.to(embeds.dtype)
            n_ph = int(s1_vm.sum().item())
            n_ft = vid_emb.shape[0]
            if n_ph != n_ft:
                raise ValueError(f"design stage0: video placeholders={n_ph} != features={n_ft}")
            mask3d = s1_vm.unsqueeze(-1).expand_as(embeds)
            embeds = embeds.masked_scatter(mask3d, vid_emb)
            del pix_cat, grid_cat, vid_emb, mask3d
        del pix_parts, grid_parts

    prompt_embeds: Dict[int, torch.Tensor] = {}
    video_embeds: Dict[Tuple[int, int], torch.Tensor] = {}

    for b in range(bsz):
        lb = int(s1_lens[b])
        row = embeds[b, :lb]
        meta_b = s1_meta[b]
        p_start, p_end = None, None
        v_bounds: Dict[int, List[int]] = {}
        for i, m in enumerate(meta_b):
            if m.kind == "prompt":
                if p_start is None:
                    p_start = i
                p_end = i
            elif m.kind == "video" and m.chunk_id is not None:
                bound = v_bounds.get(int(m.chunk_id))
                if bound is None:
                    v_bounds[int(m.chunk_id)] = [i, i]
                else:
                    bound[1] = i

        if p_start is not None and p_end is not None:
            prompt_embeds[b] = row[p_start : p_end + 1].contiguous()
        for c, (j0, j1) in v_bounds.items():
            video_embeds[(b, c)] = row[j0 : j1 + 1].contiguous()

    return prompt_embeds, video_embeds, s1_meta, s1_lens


def _ensure_hidden_vec(x: torch.Tensor, hidden_size: int, *, tag: str) -> torch.Tensor:
    if x.dim() == 2 and x.shape[0] == 1:
        x = x[0]
    if x.dim() != 1:
        raise ValueError(f"{tag}: expected 1D hidden vector, got shape={tuple(x.shape)}")
    if int(x.shape[0]) != int(hidden_size):
        raise ValueError(
            f"{tag}: hidden size mismatch, got {int(x.shape[0])}, expected {int(hidden_size)}"
        )
    return x


def _infer_hidden_size(
    prompt_embeds: Dict[int, torch.Tensor],
    video_embeds: Dict[Tuple[int, int], torch.Tensor],
) -> int:
    for v in prompt_embeds.values():
        if v.dim() == 2 and v.shape[-1] > 0:
            return int(v.shape[-1])
    for v in video_embeds.values():
        if v.dim() == 2 and v.shape[-1] > 0:
            return int(v.shape[-1])
    raise ValueError("cannot infer hidden size from prompt/video embeddings")


def build_latent_step_sequence(
    layout: BatchLayout,
    position_ids: torch.Tensor,
    prompt_embeds: Dict[int, torch.Tensor],
    video_embeds: Dict[Tuple[int, int], torch.Tensor],
    latent_input_bank: Dict[Tuple[int, int, int], torch.Tensor],
    step: int,
    bsz: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[List[DesignTokenMeta]], List[Tuple[int, int, int]], List[int]]:
    """Pack one stage-1 step input with r-major latent ordering."""
    bsz_ctx = _position_ids_batch_size(position_ids)
    meta_list: List[List[DesignTokenMeta]] = []
    current_indices: List[Tuple[int, int, int]] = []

    hidden_size = _infer_hidden_size(prompt_embeds, video_embeds)
    lens: List[int] = []
    for b in range(bsz):
        ln = int(layout.prompt_meta[b].length)
        for c in range(layout.num_chunks[b]):
            ln += int(layout.video_meta[(b, c)].length)
        for r_ in range(step + 1):
            for c in range(layout.num_chunks[b]):
                if r_ < len(layout.latent_runs[(b, c)]):
                    ln += 1
        lens.append(ln)

    ml = max(lens)
    dev = next(iter(prompt_embeds.values())).device
    dt = next(iter(prompt_embeds.values())).dtype
    padded = torch.zeros(bsz, ml, hidden_size, device=dev, dtype=dt)
    pos_pad = torch.zeros(bsz, 3, ml, device=dev, dtype=position_ids.dtype)

    for b in range(bsz):
        meta_b: List[DesignTokenMeta] = []
        cur = 0

        pm = layout.prompt_meta[b]
        pe = prompt_embeds[b]
        for t in range(pm.length):
            lp = pm.logical_start_pos + t
            padded[b, cur] = _ensure_hidden_vec(pe[t], hidden_size, tag=f"stage1.prompt[b={b},t={t}]")
            pos_pad[b, :, cur] = _mrope_token(position_ids, bsz_ctx, b, lp)
            meta_b.append(DesignTokenMeta("prompt", b, None, None, t, lp))
            cur += 1

        for c in range(layout.num_chunks[b]):
            vm = layout.video_meta[(b, c)]
            ve = video_embeds[(b, c)]
            for t in range(vm.length):
                lp = vm.logical_start_pos + t
                padded[b, cur] = _ensure_hidden_vec(ve[t], hidden_size, tag=f"stage1.video[b={b},c={c},t={t}]")
                pos_pad[b, :, cur] = _mrope_token(position_ids, bsz_ctx, b, lp)
                meta_b.append(DesignTokenMeta("video", b, c, None, t, lp))
                cur += 1

        for r_ in range(step + 1):
            for c in range(layout.num_chunks[b]):
                if r_ >= len(layout.latent_runs[(b, c)]):
                    continue
                lm = layout.latent_meta[(b, c, r_)]
                lp = lm.logical_start_pos
                x = latent_input_bank[(b, c, r_)]
                padded[b, cur] = _ensure_hidden_vec(x, hidden_size, tag=f"stage1.latent[b={b},c={c},r={r_}]")
                pos_pad[b, :, cur] = _mrope_token(position_ids, bsz_ctx, b, lp)
                meta_b.append(DesignTokenMeta("latent", b, c, r_, 0, lp))
                idx = cur
                if r_ == step:
                    current_indices.append((b, c, idx))
                cur += 1

        meta_list.append(meta_b)

    pos_qwen = pos_pad.permute(1, 0, 2).contiguous()
    return padded, pos_qwen, meta_list, current_indices, lens


def build_teacher_forcing_sequence(
    module: torch.nn.Module,
    batch: Dict[str, Any],
    layout: BatchLayout,
    answer_meta: Dict[int, Optional[BlockMeta]],
    prompt_embeds: Dict[int, torch.Tensor],
    video_embeds: Dict[Tuple[int, int], torch.Tensor],
    latent_input_bank: Dict[Tuple[int, int, int], torch.Tensor],
    K: int,
    bsz: int,
    seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[DesignTokenMeta]], List[int]]:
    """Pack stage-2 input: prompt, videos, queries, latents, responses, and optional answer."""
    input_ids = batch["input_ids"]
    labels_full = batch["labels"]
    position_ids = batch["position_ids"]
    bsz_ctx = _position_ids_batch_size(position_ids)
    emb_w = module.get_input_embeddings()
    dt = emb_w.weight.dtype

    meta_list: List[List[DesignTokenMeta]] = []
    # Under ZeRO-3, local embedding shards can report hidden_size=0 on some ranks.
    hidden_size = _infer_hidden_size(prompt_embeds, video_embeds)
    lens: List[int] = []
    for b in range(bsz):
        ln = int(layout.prompt_meta[b].length)
        for c in range(layout.num_chunks[b]):
            ln += int(layout.video_meta[(b, c)].length)
            ln += int(layout.query_meta[(b, c)].length)
            lrun = layout.latent_runs[(b, c)]
            if lrun and int(lrun[0]) > 0:
                ln += 1
        for r_ in range(K):
            for c in range(layout.num_chunks[b]):
                if r_ < len(layout.latent_runs[(b, c)]):
                    ln += 1
        for c in range(layout.num_chunks[b]):
            ln += int(layout.response_meta[(b, c)].length)
        am = answer_meta.get(b)
        if am is not None:
            ln += int(am.length)
        lens.append(ln)

    ml = max(lens)
    dev = next(iter(prompt_embeds.values())).device
    padded = torch.zeros(bsz, ml, hidden_size, device=dev, dtype=dt)
    pos_pad = torch.zeros(bsz, 3, ml, device=dev, dtype=position_ids.dtype)
    labels_pad = torch.full((bsz, ml), -100, device=dev, dtype=torch.long)

    for b in range(bsz):
        meta_b: List[DesignTokenMeta] = []
        cur = 0

        pm = layout.prompt_meta[b]
        for t in range(pm.length):
            lp = pm.logical_start_pos + t
            padded[b, cur] = _ensure_hidden_vec(prompt_embeds[b][t], hidden_size, tag=f"stage2.prompt[b={b},t={t}]")
            pos_pad[b, :, cur] = _mrope_token(position_ids, bsz_ctx, b, lp)
            meta_b.append(DesignTokenMeta("prompt", b, None, None, t, lp))
            cur += 1

        for c in range(layout.num_chunks[b]):
            vm = layout.video_meta[(b, c)]
            ve = video_embeds[(b, c)]
            for t in range(vm.length):
                lp = vm.logical_start_pos + t
                padded[b, cur] = _ensure_hidden_vec(ve[t], hidden_size, tag=f"stage2.video[b={b},c={c},t={t}]")
                pos_pad[b, :, cur] = _mrope_token(position_ids, bsz_ctx, b, lp)
                meta_b.append(DesignTokenMeta("video", b, c, None, t, lp))
                cur += 1

        # ZeRO-3 safety: avoid per-token embedding lookup (different counts across ranks
        # can mismatch parameter-gather collectives). Build a per-sample token->embed map
        # with one batched embedding call.
        needed_prev_tokens: List[int] = []
        for c in range(layout.num_chunks[b]):
            qm = layout.query_meta[(b, c)]
            if qm.length > 0:
                for t in range(qm.length):
                    lp = qm.logical_start_pos + t
                    prev_tok = int(input_ids[b, lp - 1].item()) if lp > 0 else int(input_ids[b, lp].item())
                    needed_prev_tokens.append(prev_tok)
            rm = layout.response_meta[(b, c)]
            if rm.length <= 0:
                continue
            for t in range(rm.length):
                lp = rm.logical_start_pos + t
                prev_tok = int(input_ids[b, lp - 1].item()) if lp > 0 else int(input_ids[b, lp].item())
                needed_prev_tokens.append(prev_tok)
        am = answer_meta.get(b)
        if am is not None and am.length > 0:
            for t in range(am.length):
                lp = am.logical_start_pos + t
                prev_tok = int(input_ids[b, lp - 1].item()) if lp > 0 else int(input_ids[b, lp].item())
                needed_prev_tokens.append(prev_tok)

        latent_open_pos: Dict[int, int] = {}
        latent_close_pos: Dict[int, int] = {}
        for c in range(layout.num_chunks[b]):
            lrun = layout.latent_runs[(b, c)]
            if not lrun:
                continue
            lp_open = int(lrun[0]) - 1
            if lp_open < 0:
                continue
            latent_open_pos[c] = lp_open
            latent_close_pos[c] = int(lrun[-1]) + 1
            prev_tok = int(input_ids[b, lp_open - 1].item()) if lp_open > 0 else int(input_ids[b, lp_open].item())
            needed_prev_tokens.append(prev_tok)

        prev_tok_embed: Dict[int, torch.Tensor] = {}
        if needed_prev_tokens:
            uniq_prev = sorted(set(needed_prev_tokens))
            prev_tok_tensor = torch.tensor(uniq_prev, device=input_ids.device, dtype=torch.long)
            prev_tok_embeds = emb_w(prev_tok_tensor).to(dtype=dt)
            prev_tok_embed = {tok: prev_tok_embeds[i] for i, tok in enumerate(uniq_prev)}

        # Add ``<think>`` opening token supervision before latent slots.
        # Mark it as a latent anchor step (-1) so later latent steps can attend to it.
        for c in range(layout.num_chunks[b]):
            qm = layout.query_meta[(b, c)]
            if qm.length <= 0:
                continue
            qs, qe = qm.logical_start_pos, qm.logical_end_pos
            for t in range(qm.length):
                lp = qs + t
                tid = int(input_ids[b, lp].item())
                prev_tok = int(input_ids[b, lp - 1].item()) if lp > 0 else tid
                padded[b, cur] = _ensure_hidden_vec(
                    prev_tok_embed[prev_tok],
                    hidden_size,
                    tag=f"stage2.query[b={b},c={c},t={t}]",
                )
                pos_pad[b, :, cur] = _mrope_token(position_ids, bsz_ctx, b, lp)
                meta_b.append(DesignTokenMeta("query", b, c, None, t, lp))
                # Query tokens are context-only in stage2: never optimized by CE.
                labels_pad[b, cur] = -100
                cur += 1

        # Add ``<think>`` opening token supervision before latent slots.
        # Mark it as a latent anchor step (-1) so later latent steps can attend to it.
        for c in range(layout.num_chunks[b]):
            lp_open = latent_open_pos.get(c)
            if lp_open is None:
                continue
            prev_tok = int(input_ids[b, lp_open - 1].item()) if lp_open > 0 else int(input_ids[b, lp_open].item())
            padded[b, cur] = _ensure_hidden_vec(
                prev_tok_embed[prev_tok],
                hidden_size,
                tag=f"stage2.latent_think_open[b={b},c={c}]",
            )
            pos_pad[b, :, cur] = _mrope_token(position_ids, bsz_ctx, b, lp_open)
            meta_b.append(DesignTokenMeta("latent", b, c, -1, 0, lp_open))
            labels_pad[b, cur] = int(labels_full[b, lp_open].item())
            cur += 1

        for r_ in range(K):
            for c in range(layout.num_chunks[b]):
                if r_ >= len(layout.latent_runs[(b, c)]):
                    continue
                lm = layout.latent_meta[(b, c, r_)]
                lp = lm.logical_start_pos
                padded[b, cur] = _ensure_hidden_vec(
                    latent_input_bank[(b, c, r_)],
                    hidden_size,
                    tag=f"stage2.latent[b={b},c={c},r={r_}]",
                )
                pos_pad[b, :, cur] = _mrope_token(position_ids, bsz_ctx, b, lp)
                meta_b.append(DesignTokenMeta("latent", b, c, r_, 0, lp))
                cur += 1

        for c in range(layout.num_chunks[b]):
            rm = layout.response_meta[(b, c)]
            rs, re = rm.logical_start_pos, rm.logical_end_pos
            if rm.length <= 0:
                continue
            close_pos = latent_close_pos.get(c)
            # NOTE:
            # response_meta contains all post-latent tokens in this chunk, which now includes:
            #   </think><think> ... </think><response>... or <silent>
            # Therefore explicit <think> tokens are trained in stage2 and share the exact
            # same attention visibility policy as response tokens.
            for t in range(rm.length):
                lp = rs + t
                tid = int(input_ids[b, lp].item())
                prev_tok = int(input_ids[b, lp - 1].item()) if lp > 0 else tid
                padded[b, cur] = _ensure_hidden_vec(
                    prev_tok_embed[prev_tok],
                    hidden_size,
                    tag=f"stage2.response[b={b},c={c},t={t}]",
                )
                pos_pad[b, :, cur] = _mrope_token(position_ids, bsz_ctx, b, lp)
                if close_pos is not None and lp == close_pos:
                    # ``</think>`` is treated as the closing latent anchor (step K).
                    meta_b.append(DesignTokenMeta("latent", b, c, K, 0, lp))
                else:
                    meta_b.append(DesignTokenMeta("response", b, c, None, t, lp))
                labels_pad[b, cur] = int(labels_full[b, lp].item())
                cur += 1

        if am is not None and am.length > 0:
            rs, re = am.logical_start_pos, am.logical_end_pos
            for t in range(am.length):
                lp = rs + t
                prev_tok = int(input_ids[b, lp - 1].item()) if lp > 0 else int(input_ids[b, lp].item())
                padded[b, cur] = _ensure_hidden_vec(
                    prev_tok_embed[prev_tok],
                    hidden_size,
                    tag=f"stage2.answer[b={b},t={t}]",
                )
                pos_pad[b, :, cur] = _mrope_token(position_ids, bsz_ctx, b, lp)
                meta_b.append(DesignTokenMeta("answer", b, None, None, t, lp))
                labels_pad[b, cur] = int(labels_full[b, lp].item())
                cur += 1

        meta_list.append(meta_b)

    pos_qwen = pos_pad.permute(1, 0, 2).contiguous()
    return padded, pos_qwen, labels_pad, meta_list, lens


_KIND_PROMPT = KIND_PROMPT
_KIND_VIDEO = KIND_VIDEO
_KIND_LATENT = KIND_LATENT
_KIND_QUERY = KIND_QUERY
_KIND_RESPONSE = KIND_RESPONSE
_KIND_ANSWER = KIND_ANSWER
_KIND_THINK = KIND_THINK
_KIND_PAD = KIND_PAD


def _kind_to_id(kind: str) -> int:
    if kind == "prompt":
        return _KIND_PROMPT
    if kind == "video":
        return _KIND_VIDEO
    if kind == "latent":
        return _KIND_LATENT
    if kind == "query":
        return _KIND_QUERY
    if kind == "response":
        return _KIND_RESPONSE
    if kind == "answer":
        return _KIND_ANSWER
    if kind == "think":
        return _KIND_THINK
    return _KIND_PAD


def _meta_to_tensors(
    seq_meta: Sequence[Sequence[DesignTokenMeta]],
    seq_lengths: Sequence[int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(seq_meta)
    L_max = max(seq_lengths)
    kinds = torch.full((B, L_max), _KIND_PAD, dtype=torch.long, device=device)
    chunks = torch.full((B, L_max), -1, dtype=torch.long, device=device)
    steps = torch.full((B, L_max), -1, dtype=torch.long, device=device)
    toks = torch.full((B, L_max), -1, dtype=torch.long, device=device)
    valid = torch.zeros((B, L_max), dtype=torch.bool, device=device)
    for b in range(B):
        lb = int(seq_lengths[b])
        if lb <= 0:
            continue
        valid[b, :lb] = True
        metas = seq_meta[b][:lb]
        kinds[b, :lb] = torch.tensor([_kind_to_id(m.kind) for m in metas], device=device, dtype=torch.long)
        chunks[b, :lb] = torch.tensor(
            [int(m.chunk_id) if m.chunk_id is not None else -1 for m in metas],
            device=device,
            dtype=torch.long,
        )
        steps[b, :lb] = torch.tensor(
            [int(m.latent_step) if m.latent_step is not None else -1 for m in metas],
            device=device,
            dtype=torch.long,
        )
        toks[b, :lb] = torch.tensor([int(m.token_idx) for m in metas], device=device, dtype=torch.long)
    return kinds, chunks, steps, toks, valid


def _build_visibility_bool(
    seq_meta: Sequence[Sequence[DesignTokenMeta]],
    seq_lengths: Sequence[int],
    *,
    W: int,
    device: torch.device,
    mode: str,
    num_chunks: Optional[Dict[int, int]] = None,
) -> torch.Tensor:
    """Legacy compat shim — delegates to the vectorized version in ``_opt``."""
    from latentstream.model.streaming_latent_train_gc_flex_opt import (
        _build_visibility_bool_vectorized,
    )
    return _build_visibility_bool_vectorized(
        seq_meta, seq_lengths, W=W, device=device, mode=mode, num_chunks=num_chunks,
    )


def build_latent_gc_block_mask(
    module: torch.nn.Module,
    seq_meta: Sequence[Sequence[DesignTokenMeta]],
    seq_lengths: Sequence[int],
    *,
    W: int,
    mode: str,
    num_chunks: Optional[Dict[int, int]] = None,
) -> BlockMask:
    """Build flex ``BlockMask`` from packed token meta without materializing ``[B,L,L]`` bool."""
    device = getattr(module, "device", None)
    if device is None:
        device = next(module.parameters()).device
    kinds, chunks, steps, toks, valid = _meta_to_tensors(seq_meta, seq_lengths, device)
    B, L_max = int(kinds.shape[0]), int(kinds.shape[1])
    anchor_per_b = torch.full((B,), -1, device=device, dtype=torch.long)
    if mode == "stage2":
        if num_chunks is None:
            raise ValueError("num_chunks is required in stage2 visibility")
        for b in range(B):
            anchor_per_b[b] = int(num_chunks.get(b, 0)) - 1
    elif mode != "stage1":
        raise ValueError(f"unknown mode: {mode}")
    mask_mod = generate_latent_gc_mask_mod(
        kinds,
        chunks,
        steps,
        toks,
        valid,
        anchor_per_b,
        window_size=int(W),
        is_stage2=(mode == "stage2"),
    )
    return create_mask(
        mask_mod,
        B=B,
        H=None,
        Q_LEN=L_max,
        KV_LEN=L_max,
        device=device,
    )


def _flex_model_forward(
    module: torch.nn.Module,
    sub_inputs: torch.Tensor,
    sub_pos: torch.Tensor,
    sub_vis: Optional[torch.Tensor] = None,
    *,
    tag: str,
    block_mask: Optional[BlockMask] = None,
) -> torch.Tensor:
    del tag
    if block_mask is not None:
        vbm = block_mask
    elif sub_vis is not None:
        vbm = build_stage3_response_block_mask(module, sub_vis)
    else:
        raise ValueError("_flex_model_forward requires block_mask or sub_vis")
    with _use_attn_impl(module, "streaming_attention"):
        out = module.model(
            inputs_embeds=sub_inputs,
            position_ids=sub_pos,
            attention_mask=None,
            video_block_mask=vbm,
            past_key_values=None,
            use_cache=False,
            return_dict=True,
            output_hidden_states=False,
        )
    if block_mask is None:
        del vbm
    h = out.last_hidden_state
    del out
    return h


def _run_latent_reasoning_flex(
    module: torch.nn.Module,
    input_ids: torch.Tensor,
    layout,
    position_ids: torch.Tensor,
    prompt_embeds: Dict[int, torch.Tensor],
    video_embeds: Dict[Tuple[int, int], torch.Tensor],
    K: int,
    W: int,
    bsz: int,
) -> Dict[Tuple[int, int, int], torch.Tensor]:
    from latentstream.model.streaming_latent_train_gc_flex_opt import (
        _run_latent_reasoning_flex_parallel,
    )
    return _run_latent_reasoning_flex_parallel(
        module, input_ids, layout, position_ids, prompt_embeds, video_embeds, K, W, bsz
    )


def latent_gc_flex_train_step(
    module: torch.nn.Module,
    batch: Dict[str, Any],
    *,
    latent_token_id: int,
    sliding_window: int,
    model_type: str,
    tokenizer: Any = None,
) -> torch.Tensor:
    """Compatibility wrapper that now routes to parallel optimized path."""
    from latentstream.model.streaming_latent_train_gc_flex_opt import (
        latent_gc_flex_train_step_opt,
    )
    return latent_gc_flex_train_step_opt(
        module,
        batch,
        latent_token_id=latent_token_id,
        sliding_window=sliding_window,
        model_type=model_type,
        tokenizer=tokenizer,
    )


def log_latent_gc_design_training_step(batch: Dict[str, Any], loss: torch.Tensor) -> None:
    """Rank-0 friendly one-line log (optional)."""
    if not os.environ.get("STREAMING_LATENT_GC_DESIGN_LOG", "").strip():
        return
    input_ids = batch.get("input_ids")
    if input_ids is None:
        return
    print(
        f"[streaming_latent_gc_design_train] loss={float(loss.detach().cpu()):.4f} "
        f"B={input_ids.shape[0]} L={input_ids.shape[1]}",
        flush=True,
    )


def log_latent_gc_flex_train_step(batch: Dict[str, Any], loss: torch.Tensor) -> None:
    """Clear alias for GC-design flex latent training log helper."""
    log_latent_gc_design_training_step(batch, loss)