"""
SFT training nodes for streaming implicit latent reasoning (GC-design flex path).

Trainer entry: builder ``sft_latent_parallel`` in :mod:`latentstream.trainer.builder`
(see ``scripts/sft_latent_parallel_gc_design_flex.sh``).

``args.data.num_latent_slots`` must match the ``<latent>`` repeat count in
:mod:`latentstream.data.stream_data_processor_latent`.
"""

from __future__ import annotations

import logging
import json
from functools import partial
from typing import Any

import torch
from torch.optim.lr_scheduler import LambdaLR
from transformers import PreTrainedModel, AutoProcessor
from slyme.context import Context, Ref
from slyme.node import node
from slyme.node import Auto

from deepslyme.utils.scheduler import SCHEDULER_REGISTRY


def _constant_with_warmup_lr_lambda(
    current_step: int,
    *,
    num_warmup_steps: int,
    num_training_steps: int,  # accepted for signature compat, unused
) -> float:
    """Linear warmup to 1.0 then hold at 1.0 forever (no decay)."""
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    return 1.0


@SCHEDULER_REGISTRY.register(key="constant_with_warmup")
def _get_constant_with_warmup_schedule(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    last_epoch: int = -1,
) -> LambdaLR:
    """Constant LR after linear warmup — no cosine decay.

    Reproduces the "LR stays near peak" regime that the curriculum-950 ckpt
    happened to be in due to its 3 cosine-restart segments. Registered into
    deepslyme's SCHEDULER_REGISTRY so ``create_scheduler`` can dispatch to it
    via ``--args.train.lr_scheduler_type constant_with_warmup``.
    """
    lr_lambda = partial(
        _constant_with_warmup_lr_lambda,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch)


from latentstream.model.streaming_latent_train_gc_flex_opt import (
    log_latent_gc_flex_train_step_opt,
    latent_gc_flex_train_step_opt,
)
from latentstream.trainer.sft import (
    DataArgs,
    align_special_tokens,
    build_optimizer_kwargs,
    configure_model_gradients,
    hf_deepspeed_save_model,
    load_model,
    model_zero_grad,
    set_gradient_checkpointing,
    set_model_train,
    sft_global_metrics,
    sft_mini_metrics,
    train_pipeline,
    update_deepspeed_config_by_hidden_size,
    with_hf_deepspeed_context,
)

logger = logging.getLogger(__name__)


def _is_rank0() -> bool:
    if not torch.distributed.is_available():
        return True
    if not torch.distributed.is_initialized():
        return True
    return int(torch.distributed.get_rank()) == 0


def _unwrap_train_model(engine: Any) -> torch.nn.Module:
    if hasattr(engine, "module"):
        return engine.module
    return engine


@node
def init_processor_latent(
    ctx: Context,
    /,
    *,
    model_name_or_path: Auto[str],
    model_type: Auto[str],
    processor: Ref[Any],
    latent_token_id: Ref[int],
) -> Context:
    """Like ``init_processor`` plus ``<latent>`` and records its token id."""
    lmm_processor = AutoProcessor.from_pretrained(model_name_or_path)
    if model_type == "qwen3vl":
        lmm_processor.tokenizer.add_tokens(
            [
                "<silent>",
                "<response>",
                "<think>",
                "</think>",
                "<latent_think>",
                "</latent_think>",
                "<latent>",
            ]
        )
    else:
        lmm_processor.tokenizer.add_tokens(
            [
                "<silent>",
                "<response>",
                "<think>",
                "</think>",
                "<latent_think>",
                "</latent_think>",
                "<latent>",
            ]
        )
    tid = lmm_processor.tokenizer.convert_tokens_to_ids("<latent>")
    if tid is None:
        enc = lmm_processor.tokenizer.encode("<latent>", add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(
                f"<latent> must be a single token; encode gives {enc!r}"
            )
        tid = enc[0]
    tid = int(tid)
    unk = lmm_processor.tokenizer.unk_token_id
    if unk is not None and tid == unk:
        raise ValueError("<latent> resolved to UNK; check tokenizer.")
    return ctx.update(
        {
            processor: lmm_processor,
            latent_token_id: tid,
        }
    )


@node
def resize_embeddings_after_latent_token(
    ctx: Context,
    /,
    *,
    model: Auto[PreTrainedModel],
    processor: Auto[Any],
) -> Context:
    """Force embed_tokens and lm_head to the tokenizer length.

    Always calls ``resize_token_embeddings`` — even when the base embedding
    already has enough rows. This is a deliberate choice: if we skip resize,
    HF's save path can end up writing ``embed_tokens`` at the base padded size
    (e.g. Qwen2.5-VL-7B → 152064) but ``lm_head`` at ``text_config.vocab_size``
    (151672 once the tokenizer size is picked up). The resulting checkpoint has
    asymmetric shapes and cannot be reloaded without a manual fix
    (``scripts/fix_checkpoint_vocab.py``).

    Forcing the resize aligns both tensors to ``len(tokenizer)`` from the very
    first step, so every checkpoint saved afterwards is symmetric and loads
    cleanly. Rows discarded (base padding beyond tokenizer length) are never
    referenced during training so shrinking is lossless.
    """
    new_num = len(processor.tokenizer)
    emb_weight = model.get_input_embeddings().weight
    cur_rows = int(emb_weight.shape[0]) if emb_weight.dim() == 2 else None
    if cur_rows == new_num:
        return ctx

    def _resize() -> None:
        model.resize_token_embeddings(new_num)

    use_gather = emb_weight.dim() != 2
    if not use_gather:
        try:
            _resize()
            logger.info(
                "resized token embeddings: %s -> %d (aligning embed_tokens and lm_head)",
                cur_rows, new_num,
            )
            return ctx
        except ValueError as err:
            msg = str(err)
            if (
                "not enough values to unpack" not in msg
                and "expected 2" not in msg
            ):
                raise
            logger.warning(
                "resize_token_embeddings failed (%s); retrying with GatheredParameters",
                msg,
            )
            use_gather = True

    if use_gather:
        try:
            import deepspeed
        except ImportError as err:
            raise RuntimeError(
                "Cannot resize token embeddings: install DeepSpeed or load a checkpoint "
                "whose vocab already includes <latent> / special tokens."
            ) from err
        params = list(model.get_input_embeddings().parameters()) + list(
            model.lm_head.parameters()
        )
        with deepspeed.zero.GatheredParameters(params, modifier_rank=None):
            _resize()
        logger.info(
            "resized token embeddings under GatheredParameters: %s -> %d",
            cur_rows, new_num,
        )

    return ctx


@node
def init_dataset_latent(
    ctx: Context,
    /,
    *,
    processor: Auto[Any],
    model_type: Auto[str],
    train_dataset: Ref[Any],
    data_collator: Ref[Any],
    data_dataset_use: Auto[str],
    data_flatten: Auto[bool],
    data_packing: Auto[bool],
    data_base_interval: Auto[int],
    data_max_pixels: Auto[int],
    data_min_pixels: Auto[int],
    data_video_max_frames: Auto[int],
    data_video_min_frames: Auto[int],
    data_video_max_pixels: Auto[int],
    data_video_min_pixels: Auto[int],
    data_video_fps: Auto[float],
    data_max_chunks: Auto[int],
    model_max_length: Auto[int],
    vocab_size: Auto[int],
    data_num_latent_slots: Auto[int],
) -> Context:
    items = dict(
        dataset_use=data_dataset_use,
        data_flatten=data_flatten,
        data_packing=data_packing,
        base_interval=data_base_interval,
        max_pixels=data_max_pixels,
        min_pixels=data_min_pixels,
        video_max_frames=data_video_max_frames,
        video_min_frames=data_video_min_frames,
        video_max_pixels=data_video_max_pixels,
        video_min_pixels=data_video_min_pixels,
        video_fps=data_video_fps,
        max_chunks=int(data_max_chunks),
        use_ce_weight=True,
        model_type=model_type,
        model_max_length=model_max_length,
        num_latent_slots=int(data_num_latent_slots),
    )
    data_args = DataArgs()
    for k, v in items.items():
        setattr(data_args, k, v)

    from latentstream.data.stream_data_processor_latent import (
        make_supervised_data_module_latent,
    )

    data_module = make_supervised_data_module_latent(
        processor,
        data_args=data_args,
        vocab_size=vocab_size,
    )
    return ctx.update(
        {
            train_dataset: data_module["train_dataset"],
            data_collator: data_module["data_collator"],
        }
    )


@node
def compute_loss_latent_gc_flex(
    ctx: Context,
    /,
    *,
    model_for_training: Auto[Any],
    step_inputs: Auto[dict],
    step_loss: Ref[torch.Tensor],
    latent_token_id: Auto[int],
    model_type: Auto[str],
    data_latent_parallel_window: Auto[int],
    tokenizer: Auto[Any],
    state_global_step: Auto[int],
    state_max_steps: Auto[int],
    train_debug_profile: Auto[bool],
    train_debug_profile_every: Auto[int],
    train_stage1_detach_prompt_video: Auto[bool],
) -> Context:
    raw = dict(step_inputs)
    raw["_max_steps"] = int(state_max_steps)

    module = _unwrap_train_model(model_for_training)
    result = latent_gc_flex_train_step_opt(
        module,
        raw,
        latent_token_id=int(latent_token_id),
        sliding_window=int(data_latent_parallel_window),
        model_type=str(model_type),
        tokenizer=tokenizer,
        debug_profile=bool(train_debug_profile),
        debug_profile_every=max(1, int(train_debug_profile_every)),
        global_step=int(state_global_step),
        return_debug=bool(train_debug_profile),
        stage1_detach_prompt_video=bool(train_stage1_detach_prompt_video),
    )
    if bool(train_debug_profile):
        loss, prof = result
        if prof:
            if _is_rank0():
                print(
                    "[latent_profile] " + json.dumps(prof, ensure_ascii=True),
                    flush=True,
                )
    else:
        loss = result
    log_latent_gc_flex_train_step_opt(raw, loss)
    return ctx.set(step_loss, loss)


