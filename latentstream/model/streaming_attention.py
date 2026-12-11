import os
from typing import Optional

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import (
    BlockMask,
    create_block_mask,
    flex_attention,
)

from latentstream.model.streaming_latent_layout import (
    KIND_PROMPT,
    KIND_VIDEO,
    KIND_LATENT,
    KIND_QUERY,
    KIND_RESPONSE,
    KIND_ANSWER,
)


def generate_stage3_response_mask_mod(vis: torch.Tensor):
    """Flex mask for Stage 3 prefix + response teacher-forcing.

    *vis* shape ``(B, Q_LEN, KV_LEN)`` (bool): True ⇔ query row ``q`` may attend to key ``k``.
    """
    B_lim = int(vis.shape[0])
    Q_lim = int(vis.shape[1])
    KV_lim = int(vis.shape[2])

    def response_mod(b, h, q_idx, kv_idx):
        b_c = torch.clamp(b, 0, B_lim - 1)
        q_c = torch.clamp(q_idx, 0, Q_lim - 1)
        kv_c = torch.clamp(kv_idx, 0, KV_lim - 1)
        in_bounds = (b < B_lim) & (q_idx < Q_lim) & (kv_idx < KV_lim)
        return in_bounds & vis[b_c, q_c, kv_c]

    return response_mod


def generate_latent_gc_mask_mod(
    kinds: torch.Tensor,
    chunks: torch.Tensor,
    steps: torch.Tensor,
    toks: torch.Tensor,
    valid: torch.Tensor,
    anchor_per_b: torch.Tensor,
    *,
    window_size: int,
    is_stage2: bool,
):
    """Flex ``mask_mod`` for latent GC-design (no dense ``[B,L,L]`` visibility tensor).

    Token metadata tensors are ``(B, L)``; visibility rules match
    ``streaming_latent_train_gc_flex._build_visibility_bool``.
    """
    B_lim = int(kinds.shape[0])
    L_lim = int(kinds.shape[1])
    W = int(window_size)
    _resp_blind = os.environ.get("STREAMING_LATENT_RESPONSE_BLIND", "0").strip()
    _resp_blind = _resp_blind not in ("0", "", "false", "False")

    def latent_gc_mod(b, h, q_idx, kv_idx):
        b_c = torch.clamp(b, 0, B_lim - 1)
        q_c = torch.clamp(q_idx, 0, L_lim - 1)
        kv_c = torch.clamp(kv_idx, 0, L_lim - 1)
        in_bounds = (b < B_lim) & (q_idx < L_lim) & (kv_idx < L_lim)

        q_kind = kinds[b_c, q_c]
        k_kind = kinds[b_c, kv_c]
        q_chunk = chunks[b_c, q_c]
        k_chunk = chunks[b_c, kv_c]
        q_step = steps[b_c, q_c]
        k_step = steps[b_c, kv_c]
        q_tok = toks[b_c, q_c]
        k_tok = toks[b_c, kv_c]

        valid_qk = valid[b_c, q_c] & valid[b_c, kv_c]

        tok_le = k_tok <= q_tok
        q_win_lo = torch.clamp(q_chunk - W + 1, min=0)
        k_in_q_window = (k_chunk >= q_win_lo) & (k_chunk <= q_chunk)
        k_before_q_chunk = k_chunk < q_chunk
        k_same_chunk = k_chunk == q_chunk
        k_step_lt_q = k_step < q_step
        k_step_eq_q = k_step == q_step

        q_prompt = q_kind == KIND_PROMPT
        q_video = q_kind == KIND_VIDEO
        q_latent = q_kind == KIND_LATENT
        q_query = q_kind == KIND_QUERY
        q_response = q_kind == KIND_RESPONSE
        q_answer = q_kind == KIND_ANSWER

        k_prompt = k_kind == KIND_PROMPT
        k_video = k_kind == KIND_VIDEO
        k_latent = k_kind == KIND_LATENT
        k_query = k_kind == KIND_QUERY
        k_response = k_kind == KIND_RESPONSE
        k_answer = k_kind == KIND_ANSWER

        vis_pair = q_prompt & k_prompt & tok_le
        vis_pair = vis_pair | (
            q_video
            & (
                k_prompt
                | (
                    k_video
                    & k_in_q_window
                    & (k_before_q_chunk | (k_same_chunk & tok_le))
                )
            )
        )
        vis_pair = vis_pair | (
            q_latent
            & (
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
        )
        vis_pair = vis_pair | (
            q_query
            & (
                k_prompt
                | (k_video & k_in_q_window)
                | (k_query & (k_before_q_chunk | (k_same_chunk & tok_le)))
            )
        )

        if is_stage2:
            q_after_latent = q_tok >= 0
            vis_pair = vis_pair | (
                q_response
                & (
                    (k_prompt if not _resp_blind else torch.zeros_like(k_prompt))
                    | (k_video & k_in_q_window)
                    | (k_latent & (k_chunk <= q_chunk) & q_after_latent)
                    | ((k_query & (k_chunk <= q_chunk)) if not _resp_blind else torch.zeros_like(k_query))
                    | (k_response & (k_before_q_chunk | (k_same_chunk & tok_le)))
                )
            )
            anchor = anchor_per_b[b_c]
            a_win_lo = torch.clamp(anchor - W + 1, min=0)
            a_can_see_video = (
                k_video & (k_chunk >= a_win_lo) & (k_chunk <= anchor) & (anchor >= 0)
            )
            vis_pair = vis_pair | (
                q_answer
                & (
                    (k_prompt if not _resp_blind else torch.zeros_like(k_prompt))
                    | a_can_see_video
                    | k_latent
                    | (k_query if not _resp_blind else torch.zeros_like(k_query))
                    | k_response
                    | (k_answer & tok_le)
                )
            )

        return in_bounds & valid_qk & vis_pair

    return latent_gc_mod


def build_stage3_response_block_mask(
    model: torch.nn.Module,
    vis: torch.Tensor,
) -> BlockMask:
    """Build ``BlockMask`` for Stage 3 (sliding-window-visible prefix + causal TF tokens)."""
    if vis.dim() != 3:
        raise ValueError(f"vis must be (B, Q, KV), got {tuple(vis.shape)}")
    B, Q, KV = vis.shape
    mask_mod = generate_stage3_response_mask_mod(vis.contiguous())
    device = getattr(model, "device", None)
    if device is None:
        device = next(model.parameters()).device
    return create_mask(
        mask_mod,
        B=int(B),
        H=None,
        Q_LEN=int(Q),
        KV_LEN=int(KV),
        device=device,
    )


def generate_video_sliding_window_mask_mod(video_mask, attention_mask, window_size_n):
    """
    Generates a mask_mod for flex_attention that handles:
    1. Padding (via attention_mask)
    2. Causal masking
    3. Video sliding window (retain current block + prev n-1 blocks)
    4. Text tokens (always visible if valid)

    Args:
        video_mask (Tensor): (B, L), True=Video Token, False=Text/Pad
        attention_mask (Tensor): (B, L), 1=Valid, 0=Padding
        window_size_n (int): Number of video blocks to attend to (current + history)
    """
    B_limit = video_mask.shape[0]
    L_limit = video_mask.shape[1]

    # -------------------------------------------------------
    # 1. Pre-compute Block IDs
    # -------------------------------------------------------
    # Detect block starts: Current is True AND (Previous is False OR Start of Seq)
    shifted = F.pad(video_mask[:, :-1], (1, 0), value=False)
    shifted = shifted.contiguous()
    block_starts = video_mask & (~shifted)

    # Assign IDs: (B, L)
    block_ids = block_starts.long().cumsum(dim=-1)

    # -------------------------------------------------------
    # 2. Define mask_mod (Compiled into CUDA Kernel)
    # -------------------------------------------------------
    def sliding_window_mod(b, h, q_idx, kv_idx):
        b_c = torch.clamp(b, 0, B_limit - 1)
        q_idx_c = torch.clamp(q_idx, 0, L_limit - 1)
        kv_idx_c = torch.clamp(kv_idx, 0, L_limit - 1)
        in_bounds = (b < B_limit) & (q_idx < L_limit) & (kv_idx < L_limit)

        q_is_valid = attention_mask[b_c, q_idx_c] > 0
        k_is_valid = attention_mask[b_c, kv_idx_c] > 0
        is_valid_pair = in_bounds & q_is_valid & k_is_valid

        # --- 4. Causal Constraint ---
        is_causal = q_idx_c >= kv_idx_c

        # --- 5. Content-Specific Logic ---
        k_is_video = video_mask[b_c, kv_idx_c]
        q_block = block_ids[b_c, q_idx_c]
        k_block = block_ids[b_c, kv_idx_c]
        diff = q_block - k_block

        # Logic: Video tokens strictly follow sliding window, text is always visible.
        is_in_window = (~k_is_video) | (diff < window_size_n)

        # --- 6. Final Combination ---
        return is_valid_pair & is_causal & is_in_window

    return sliding_window_mod


def create_mask(
    mask_mod,
    B: int,
    H: int,
    Q_LEN: int,
    KV_LEN: int,
    device: str,
):
    if torch.compiler.is_compiling() or _disable_compiled_flex():
        create_block_mask_func = create_block_mask
    else:
        create_block_mask_func = torch.compile(create_block_mask)
    return create_block_mask_func(
        mask_mod,
        B=B,
        H=H,
        Q_LEN=Q_LEN,
        KV_LEN=KV_LEN,
        device=device,
    )


class _BaseCompiledSingleton:
    def __init_subclass__(cls, *, target_fn, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._instance = None
        cls._is_compiled = False
        cls._compiled_fn = None
        cls._target_fn = staticmethod(target_fn)

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @torch.compiler.disable(recursive=False)
    def __init__(self, training=True):
        if not self._is_compiled or training != self.training:
            self.training = training
            if self._target_fn is None:
                raise ValueError(
                    f"Class {self.__class__.__name__} has no target_fn defined."
                )
            self._compiled_fn = torch.compile(self._target_fn)
            self._is_compiled = True

    def __call__(self):
        if self._compiled_fn is None:
            raise RuntimeError(f"{self._target_fn.__name__} is not compiled.")
        return self._compiled_fn


class WrappedFlexAttention(_BaseCompiledSingleton, target_fn=flex_attention):
    pass


def _disable_compiled_flex() -> bool:
    """Disable torch.compile for both FlexAttention and create_block_mask.

    Env ``STREAMING_LATENT_FLEX_COMPILE``:
      "1"/"true" (default) = compile enabled
      "0"/"false"          = compile disabled (use eager FlexAttention)

    Legacy: ``STREAMING_DISABLE_COMPILED_FLEX=1`` also disables.
    """
    if os.environ.get("STREAMING_DISABLE_COMPILED_FLEX", "").strip() in ("1", "true", "True", "yes"):
        return True
    v = os.environ.get("STREAMING_LATENT_FLEX_COMPILE", "1").strip().lower()
    return v in ("0", "false", "no")


def flex_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,  # [B, H, L, D]
    key: torch.Tensor,
    value: torch.Tensor,
    *args,
    video_block_mask: Optional[BlockMask] = None,
    **kwargs,
):
    """Registered as ``streaming_attention``.

    VL Stage 1 passes ``video_block_mask`` for flex sparse attention.  Some LM forwards
    (e.g. padded-prefix / SDPA paths) omit it; fall back to :func:`scaled_dot_product_attention`
    instead of failing at call time.
    """
    if video_block_mask is None:
        dropout_p = 0.0 if not module.training else float(kwargs.get("dropout_p", 0.0))
        sdpa_kw = dict(
            attn_mask=kwargs.get("attention_mask"),
            dropout_p=dropout_p,
            is_causal=bool(kwargs.get("is_causal", False)),
        )
        if kwargs.get("scale") is not None:
            sdpa_kw["scale"] = kwargs["scale"]
        # GQA (e.g. Qwen2.5-VL); harmless when heads already match.
        sdpa_kw["enable_gqa"] = bool(kwargs.get("enable_gqa", True))
        try:
            attn_output = F.scaled_dot_product_attention(query, key, value, **sdpa_kw)
        except TypeError:
            sdpa_kw.pop("enable_gqa", None)
            attn_output = F.scaled_dot_product_attention(query, key, value, **sdpa_kw)
        return attn_output.transpose(1, 2).contiguous(), None

    if _disable_compiled_flex():
        flex_attn_func = flex_attention
    elif torch.compiler.is_compiling():
        flex_attn_func = flex_attention
    else:
        flex_attn_func = WrappedFlexAttention(module.training)()

    attn_output = flex_attn_func(
        query, key, value, block_mask=video_block_mask, enable_gqa=True
    )
    return attn_output.transpose(1, 2).contiguous(), None  # [B, L, H, D]


def register_streaming_attention():
    from transformers.modeling_utils import AttentionInterface

    AttentionInterface.register("streaming_attention", flex_attention_forward)
