"""
Shared layout and sequence helpers for streaming latent training (GC-design).

The strict-parallel ``K+2`` forward with packed KV (stages 1–3) used to live here; training now
uses only :mod:`latentstream.model.streaming_latent_train_gc_flex`. This file keeps the
batch layout schema and helpers imported by that module.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch


# ---------------------------------------------------------------------------
# Token kind constants (canonical definitions — import from here)
# ---------------------------------------------------------------------------

KIND_PROMPT = 0
KIND_VIDEO = 1
KIND_LATENT = 2
KIND_QUERY = 3
KIND_RESPONSE = 4
KIND_ANSWER = 5
KIND_THINK = 6
KIND_PAD = -1


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class TokenMeta:
    kind: str  # "prompt" | "video" | "response"
    batch_id: int
    chunk_id: Optional[int]
    token_idx: int  # relative index within block
    logical_pos: int  # absolute position in original sequence


@dataclass
class BlockMeta:
    kind: str
    batch_id: int
    chunk_id: Optional[int]
    latent_step: Optional[int]
    length: int
    logical_start_pos: int
    logical_end_pos: int


@dataclass
class ChunkRef:
    batch_id: int
    chunk_id: int


@dataclass
class BatchLayout:
    chunk_refs: List[ChunkRef]
    prompt_meta: Dict[int, BlockMeta]
    video_meta: Dict[Tuple[int, int], BlockMeta]
    query_meta: Dict[Tuple[int, int], BlockMeta]
    latent_meta: Dict[Tuple[int, int, int], BlockMeta]
    response_meta: Dict[Tuple[int, int], BlockMeta]
    num_chunks: Dict[int, int]
    video_ranges: Dict[Tuple[int, int], Tuple[int, int]]
    latent_runs: Dict[Tuple[int, int], List[int]]
    clip_global_index: Dict[Tuple[int, int], int]


# ---------------------------------------------------------------------------
# Attention implementation switching
# ---------------------------------------------------------------------------


def _iter_attn_configs(module: torch.nn.Module):
    """Configs that drive HF ``attention_interface`` resolution (deduped).

    Includes nested ``language_model.config`` (Qwen2.5-VL). Omits ``vision_config`` so toggles
    do not override ``flash_attention_2`` on the ViT.
    """
    seen: set[int] = set()
    candidates: List[Any] = []
    root = getattr(module, "config", None)
    if root is not None:
        candidates.append(root)
        tc = getattr(root, "text_config", None)
        if tc is not None:
            candidates.append(tc)
    mdl = getattr(module, "model", None)
    if mdl is not None:
        candidates.append(getattr(mdl, "config", None))
        lm = getattr(mdl, "language_model", None)
        if lm is not None:
            candidates.append(getattr(lm, "config", None))
    for cfg in candidates:
        if cfg is None or not hasattr(cfg, "_attn_implementation"):
            continue
        cid = id(cfg)
        if cid in seen:
            continue
        seen.add(cid)
        yield cfg


@contextmanager
def _use_attn_impl(module: torch.nn.Module, impl: str):
    """Temporarily set ``_attn_implementation`` (e.g. ``streaming_attention`` / ``sdpa``)."""
    saved: Dict[int, Tuple[Any, Any]] = {}
    for cfg in _iter_attn_configs(module):
        cid = id(cfg)
        saved[cid] = (cfg, cfg._attn_implementation)  # type: ignore[assignment]
        cfg._attn_implementation = impl
    try:
        yield
    finally:
        for _cid, (cfg, orig) in saved.items():
            cfg._attn_implementation = orig


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


def _contiguous_runs(mask_1d: torch.Tensor) -> List[Tuple[int, int]]:
    idx = mask_1d.nonzero(as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return []
    out: List[Tuple[int, int]] = []
    start = prev = int(idx[0].item())
    for j in idx[1:]:
        cur = int(j.item())
        if cur != prev + 1:
            out.append((start, prev + 1))
            start = cur
        prev = cur
    out.append((start, prev + 1))
    return out


def _build_layout(
    *,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    video_mask: torch.Tensor,
    latent_token_id: int,
) -> BatchLayout:
    bsz, seq_len = input_ids.shape
    layout = BatchLayout([], {}, {}, {}, {}, {}, {}, {}, {}, {})
    clip_ptr = 0

    for b in range(bsz):
        v_runs = _contiguous_runs(video_mask[b].bool())
        layout.num_chunks[b] = len(v_runs)
        prompt_end = v_runs[0][0] if v_runs else seq_len
        layout.prompt_meta[b] = BlockMeta(
            "prompt", b, None, None, prompt_end, 0, prompt_end,
        )

        for c, (vs, ve) in enumerate(v_runs):
            layout.chunk_refs.append(ChunkRef(b, c))
            layout.video_ranges[(b, c)] = (vs, ve)
            layout.clip_global_index[(b, c)] = clip_ptr
            clip_ptr += 1

            layout.video_meta[(b, c)] = BlockMeta(
                "video", b, c, None, ve - vs, vs, ve,
            )

            next_vid_start = v_runs[c + 1][0] if c + 1 < len(v_runs) else seq_len
            # Allow chunk-wise explicit/implicit curriculum:
            # search latent tokens only inside this chunk's post-video assistant span.
            post_video = input_ids[b, ve:next_vid_start]
            latent_local = (post_video == int(latent_token_id)).nonzero(as_tuple=False).squeeze(-1)
            if latent_local.numel() > 0:
                ls = int(ve + latent_local.min().item())
                le = int(ve + latent_local.max().item()) + 1
                lats = list(range(ls, le))
            else:
                lats = []
            layout.latent_runs[(b, c)] = lats
            for r, pos in enumerate(lats):
                layout.latent_meta[(b, c, r)] = BlockMeta(
                    "latent", b, c, r, 1, pos, pos + 1,
                )

            # Split post-video span into:
            # - query/user segment (labels == -100)
            # - assistant/response segment (labels != -100, including latent boundaries)
            post_labels = labels[b, ve:next_vid_start]
            supervised_local = (post_labels != -100).nonzero(as_tuple=False).squeeze(-1)
            if supervised_local.numel() > 0:
                assistant_start = int(ve + supervised_local.min().item())
            else:
                assistant_start = int(next_vid_start)
            layout.query_meta[(b, c)] = BlockMeta(
                "query",
                b,
                c,
                None,
                max(0, assistant_start - ve),
                ve,
                assistant_start,
            )

            response_start = lats[-1] + 1 if lats else ve
            response_start = max(response_start, assistant_start)
            layout.response_meta[(b, c)] = BlockMeta(
                "response",
                b,
                c,
                None,
                max(0, next_vid_start - response_start),
                response_start,
                next_vid_start,
            )

    return layout


# ---------------------------------------------------------------------------
# MRoPE + padding
# ---------------------------------------------------------------------------


def _mrope_span(
    position_ids: torch.Tensor,
    bsz: int,
    b: int,
    start: int,
    end: int,
) -> torch.Tensor:
    """Slice MRoPE positions for batch ``b`` on token range ``[start, end)``."""
    if position_ids.dim() == 2:
        return position_ids[b, start:end].unsqueeze(0)
    if position_ids.dim() != 3:
        raise ValueError(
            f"Expected position_ids dim 2 or 3, got {position_ids.dim()}"
        )
    d0, d1 = position_ids.shape[0], position_ids.shape[1]
    if d0 == 3 and d1 == bsz:
        return position_ids[:, b, start:end]
    if d0 == bsz and d1 == 3:
        return position_ids[b, :, start:end]
    if d0 == 3 and d1 == 3 and bsz == 3:
        return position_ids[:, b, start:end]
    raise ValueError(
        f"position_ids shape {tuple(position_ids.shape)} incompatible with batch_size={bsz}"
    )


def _mrope_token(
    position_ids: torch.Tensor,
    bsz: int,
    b: int,
    idx: int,
) -> torch.Tensor:
    """Per-token MRoPE coordinates, shape ``[3]``."""
    if position_ids.dim() == 2:
        return position_ids[b, idx].unsqueeze(0)
    if position_ids.dim() != 3:
        raise ValueError(
            f"Expected position_ids dim 2 or 3, got {position_ids.dim()}"
        )
    d0, d1 = position_ids.shape[0], position_ids.shape[1]
    if d0 == 3 and d1 == bsz:
        return position_ids[:, b, idx]
    if d0 == bsz and d1 == 3:
        return position_ids[b, :, idx]
    if d0 == 3 and d1 == 3 and bsz == 3:
        return position_ids[:, b, idx]
    raise ValueError(
        f"position_ids shape {tuple(position_ids.shape)} incompatible with batch_size={bsz}"
    )


def _position_ids_batch_size(position_ids: torch.Tensor) -> int:
    """Batch size ``B`` for MRoPE tensors ``[3, B, L]`` or ``[B, 3, L]``."""
    if position_ids.dim() == 2:
        return int(position_ids.shape[0])
    if position_ids.dim() != 3:
        raise ValueError(
            f"Expected position_ids dim 2 or 3 for batch size inference, "
            f"got dim={position_ids.dim()}"
        )
    d0, d1 = position_ids.shape[0], position_ids.shape[1]
    if d0 == 3:
        return int(d1)
    if d1 == 3:
        return int(d0)
    raise ValueError(
        f"Cannot infer batch size from position_ids shape {tuple(position_ids.shape)}"
    )


def _pad_1d(rows: List[torch.Tensor], val: int = 0) -> torch.Tensor:
    ml = max(x.shape[0] for x in rows)
    out = []
    for x in rows:
        if x.shape[0] < ml:
            out.append(torch.cat([x, x.new_full((ml - x.shape[0],), val)], 0))
        else:
            out.append(x)
    return torch.stack(out, 0)


def _pad_pos(rows: List[torch.Tensor], val: int = 0) -> torch.Tensor:
    ml = max(x.shape[-1] for x in rows)
    out = []
    for x in rows:
        if x.shape[-1] < ml:
            p = x.new_full((*x.shape[:-1], ml - x.shape[-1]), val)
            out.append(torch.cat([x, p], -1))
        else:
            out.append(x)
    return torch.stack(out, 0)


# ---------------------------------------------------------------------------
# Video pixel slicing
# ---------------------------------------------------------------------------


def _slice_video_pixels(
    pix: Optional[torch.Tensor],
    grid: Optional[torch.Tensor],
    start: int,
    end: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if pix is None or grid is None or end <= start:
        return None, None
    counts = grid.prod(-1).tolist()
    pfx = [0]
    for c in counts:
        pfx.append(pfx[-1] + int(c))
    return pix[pfx[start] : pfx[end]], grid[start:end]


# ---------------------------------------------------------------------------
# Stage-0 style prompt + video token sequence (for embedding prep)
# ---------------------------------------------------------------------------


def _build_s1_seq(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    video_mask: torch.Tensor,
    layout: BatchLayout,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    List[List[TokenMeta]],
    List[int],
]:
    bsz = input_ids.shape[0]
    all_ids, all_pos, all_vm, all_meta = [], [], [], []
    lens: List[int] = []

    for b in range(bsz):
        id_p, po_p, vm_p = [], [], []
        meta_b: List[TokenMeta] = []

        pm = layout.prompt_meta[b]
        ps, pe = pm.logical_start_pos, pm.logical_end_pos
        id_p.append(input_ids[b, ps:pe])
        po_p.append(_mrope_span(position_ids, bsz, b, ps, pe))
        vm_p.append(video_mask[b, ps:pe])
        for t in range(pm.length):
            meta_b.append(TokenMeta("prompt", b, None, t, ps + t))

        for c in range(layout.num_chunks[b]):
            vm_ = layout.video_meta[(b, c)]
            vs, ve = vm_.logical_start_pos, vm_.logical_end_pos
            id_p.append(input_ids[b, vs:ve])
            po_p.append(_mrope_span(position_ids, bsz, b, vs, ve))
            vm_p.append(video_mask[b, vs:ve])
            for t in range(vm_.length):
                meta_b.append(TokenMeta("video", b, c, t, vs + t))

        all_ids.append(torch.cat(id_p, 0))
        all_pos.append(torch.cat(po_p, -1))
        all_vm.append(torch.cat(vm_p, 0))
        all_meta.append(meta_b)
        lens.append(int(all_ids[-1].shape[0]))

    return (
        _pad_1d(all_ids, 0),
        _pad_pos(all_pos, 0),
        _pad_1d(all_vm, 0).bool(),
        all_meta,
        lens,
    )
