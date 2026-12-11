from liger_kernel.transformers.model import loss_utils

# The original loss_utils
LigerForCausalLMLoss = loss_utils.LigerForCausalLMLoss


def _LigerForCausalLMLoss(*args, **kwargs):
    # Remove related kwargs to avoid error
    # NOTE: video_block_mask is for flex attention
    kwargs.pop("video_block_mask")
    return LigerForCausalLMLoss(*args, **kwargs)


loss_utils.LigerForCausalLMLoss = _LigerForCausalLMLoss


# NOTE: We should patch LigerForCausalLMLoss first, and then patch the following models
from transformers.utils import can_return_tuple
from liger_kernel.transformers.model import qwen2_5_vl
from liger_kernel.transformers.model import qwen3_vl

lce_forward_qwen2_5_vl = qwen2_5_vl.lce_forward
lce_forward_qwen3_vl = qwen3_vl.lce_forward

from latentstream.model.streaming_attention import (
    create_mask,
    generate_video_sliding_window_mask_mod,
)
from latentstream.model import DEFAULT_VIDEO_FLEX_WINDOW_SIZE


_show_sft_seq_called = False


def _show_sft_seq(input_ids, labels, model):
    """Print input/label pairs for standard SFT path (called once).

    HF convention: labels[i] = input_ids[i] at supervised positions, -100 elsewhere.
    LigerForCausalLMLoss shifts internally: logits[i] predicts labels[i+1].
    So effective supervision: position i has input=tok[i], predicts tok[i+1].
    """
    import torch
    global _show_sft_seq_called
    if _show_sft_seq_called:
        return
    _show_sft_seq_called = True

    b = 0
    ids = input_ids[b]
    labs = labels[b]
    seq_len = int(ids.shape[0])
    supervised = int(labs.ne(-100).sum())
    print(f"\n[show_sft_seq] b={b}, seq_len={seq_len}, supervised={supervised}")
    print(f"  HF convention: logits[i] predicts labels[i+1] (loss shifts internally)")
    print(f"  So position i: input=tok[i], effective_target=labels[i+1]=tok[i+1]")
    print(f"  Showing positions where labels[i+1] != -100 (effective supervised positions):")
    count = 0
    for i in range(seq_len - 1):
        next_lab = int(labs[i + 1].item())
        if next_lab == -100:
            continue
        in_id = int(ids[i].item())
        print(f"  [{i:5d}] input_id={in_id:6d}  ->  label[{i+1}]={next_lab:6d}")
        count += 1
        if count >= 80:
            print(f"  ... ({supervised} total supervised, showing first 80)")
            break
    print()


def build_video_block_mask(model, video_mask, attention_mask):
    """Create ``video_block_mask`` from ``video_mask`` and ``attention_mask``.

    This is the shared helper used by all patched forwards so
    that the sliding-window flex-attention mask is built in exactly one place.

    Returns ``None`` when ``video_mask`` is ``None``.
    """
    if video_mask is None:
        return None
    assert attention_mask is not None
    window_size_n = getattr(
        model.config, "video_flex_window_size", DEFAULT_VIDEO_FLEX_WINDOW_SIZE
    )
    B, L = video_mask.shape
    assert video_mask.shape == attention_mask.shape
    mask_mod = generate_video_sliding_window_mask_mod(
        video_mask.contiguous(), attention_mask.contiguous(), window_size_n
    )
    return create_mask(
        mask_mod,
        B=B,
        H=None,
        Q_LEN=L,
        KV_LEN=L,
        device=model.device,
    )


@can_return_tuple
def _lce_forward_qwen2_5_vl(
    self,
    *args,
    input_ids=None,
    labels=None,
    attention_mask=None,
    video_mask=None,
    **kwargs,
):
    video_block_mask = build_video_block_mask(self, video_mask, attention_mask)
    # Diagnostic: show input/label pairs for standard SFT (HF convention: loss shifts internally)
    import os
    if os.environ.get("STREAMING_LATENT_GC_DESIGN_SHOW_SEQ", "0") == "1":
        import torch
        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        if rank == 0 and input_ids is not None and labels is not None:
            _show_sft_seq(input_ids, labels, self)
    return lce_forward_qwen2_5_vl(
        self,
        *args,
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        video_block_mask=video_block_mask,
        **kwargs,
    )


@can_return_tuple
def _lce_forward_qwen3_vl(
    self,
    *args,
    attention_mask=None,
    video_mask=None,
    **kwargs,
):
    video_block_mask = build_video_block_mask(self, video_mask, attention_mask)
    return lce_forward_qwen3_vl(
        self,
        *args,
        attention_mask=attention_mask,
        video_block_mask=video_block_mask,
        **kwargs,
    )


qwen2_5_vl.lce_forward = _lce_forward_qwen2_5_vl
qwen3_vl.lce_forward = _lce_forward_qwen3_vl
print("Successfully Patched!")


