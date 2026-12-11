import os
import json
import logging
from typing import Any
import torch
from transformers import PreTrainedModel
from slyme.context import Context, Ref
from slyme.node import Node, node, wrapper, sequential_exec, Auto
from slyme.node import expression
from latentstream.model import MODEL_CLS

logger = logging.getLogger(__name__)


def _merge_latent_norm_state(
    model: PreTrainedModel, state_dict: dict, *, zero3: bool = False
) -> None:
    """Ensure ``latent_step_norm.*`` params/buffers are written to checkpoints.

    ``latent_step_norm`` is attached after ``from_pretrained`` (it is not part of
    the base Qwen model), so it is absent from the consolidated ZeRO/state dict
    unless we add it explicitly here.
    """
    if state_dict is None:
        return
    norm = getattr(model, "latent_step_norm", None)
    if norm is None:
        return

    def _add() -> None:
        for name, param in norm.named_parameters():
            key = f"latent_step_norm.{name}"
            if key not in state_dict:
                state_dict[key] = param.data.cpu()
        for name, buf in norm.named_buffers():
            key = f"latent_step_norm.{name}"
            if key not in state_dict:
                state_dict[key] = buf.cpu()

    params = list(norm.parameters())
    missing = any(
        f"latent_step_norm.{name}" not in state_dict
        for name, _ in norm.named_parameters()
    )
    if zero3 and params and missing:
        # ZeRO-3: gather the full vector on rank 0 before writing it.
        import deepspeed
        import torch.distributed as dist

        with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
            if not dist.is_initialized() or dist.get_rank() == 0:
                _add()
        return

    _add()


@node
def build_optimizer_kwargs(
    ctx: Context,
    /,
    *,
    learning_rate: Auto[float],
    adam_beta1: Auto[float],
    adam_beta2: Auto[float],
    adam_epsilon: Auto[float],
    optimizer_kwargs: Ref[dict],
) -> Context:
    return ctx.set(
        optimizer_kwargs,
        {
            "lr": learning_rate,
            "betas": (adam_beta1, adam_beta2),
            "eps": adam_epsilon,
        },
    )


@node
def set_gradient_checkpointing(
    ctx: Context,
    /,
    *,
    model: Auto[PreTrainedModel],
    gradient_checkpointing: Auto[bool],
    grad_ckpt_kwargs: Auto[dict],
) -> Context:
    if not gradient_checkpointing:
        return ctx
    if grad_ckpt_kwargs:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=grad_ckpt_kwargs,
        )
    else:
        model.gradient_checkpointing_enable()
    return ctx


@node
def align_special_tokens(
    ctx: Context,
    /,
    *,
    model: Auto[PreTrainedModel],
    tokenizer: Auto[Any],
) -> Context:
    updated_tokens = {}
    updated_tokens["bos_token_id"] = tokenizer.bos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.generation_config.bos_token_id = tokenizer.bos_token_id
    updated_tokens["pad_token_id"] = tokenizer.pad_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    if len(updated_tokens) > 0:
        logger.warning(
            "The tokenizer has new PAD/BOS/EOS tokens that differ from the model config and generation config. "
            "The model config and generation config were aligned accordingly, being updated with the tokenizer's "
            f"values. Updated tokens: {updated_tokens}."
        )
    return ctx


@node
def set_model_train(
    ctx: Context,
    /,
    *,
    model: Auto[PreTrainedModel],
) -> Context:
    model.train()
    return ctx


@node
def model_zero_grad(
    ctx: Context,
    /,
    *,
    model_for_training: Auto[Any],
) -> Context:
    model_for_training.zero_grad()
    return ctx


@wrapper
def check_should_save(
    ctx: Context,
    wrapped: Node,
    call_next,
    /,
    *,
    save_steps: Auto[int],
    state_global_step: Auto[int],
) -> Context:
    if state_global_step > 0 and state_global_step % save_steps == 0:
        return call_next(ctx)
    return ctx


@node
def update_deepspeed_config_by_hidden_size(
    ctx: Context,
    /,
    *,
    deepspeed_config: Auto[dict],
    hidden_size: Auto[int],
) -> Context:
    if not deepspeed_config or "zero_optimization" not in deepspeed_config:
        return ctx
    zero_config = deepspeed_config["zero_optimization"]
    reduce_bucket_size = hidden_size * hidden_size
    stage3_prefetch_bucket_size = int(0.9 * hidden_size * hidden_size)
    stage3_param_persistence_threshold = 10 * hidden_size
    if zero_config.get("reduce_bucket_size") in ["auto", None]:
        zero_config["reduce_bucket_size"] = reduce_bucket_size
    if zero_config.get("stage3_prefetch_bucket_size") in ["auto", None]:
        zero_config["stage3_prefetch_bucket_size"] = stage3_prefetch_bucket_size
    if zero_config.get("stage3_param_persistence_threshold") in ["auto", None]:
        zero_config["stage3_param_persistence_threshold"] = (
            stage3_param_persistence_threshold
        )
    return ctx


@node
def hf_deepspeed_save_model(
    ctx: Context,
    /,
    *,
    model_for_training: Auto[Any],
    model: Auto[PreTrainedModel],
    processor: Auto[Any],
    output_dir: Auto[str],
    process_index: Auto[int],
    state_global_step: Auto[int],
    state_log_history: Auto[
        list
    ],  # Introduced to save log_history into trainer_state.json
) -> Context:
    """
    HF model saving node compatible with ZeRO-3 without relying on the accelerator.
    """
    # Get State Dict: If using ZeRO-3, call deepspeed's consolidate method to gather partitioned parameters.
    _is_zero3 = (
        hasattr(model_for_training, "zero_optimization_stage")
        and model_for_training.zero_optimization_stage() == 3
    )
    if _is_zero3:
        state_dict = model_for_training._zero3_consolidated_16bit_state_dict()
    else:
        state_dict = model.state_dict()

    _merge_latent_norm_state(model, state_dict, zero3=_is_zero3)

    # Only execute write operations on the main process (Rank 0) to avoid conflicts
    if process_index == 0:
        ckpt_dir = os.path.join(output_dir, f"checkpoint-{state_global_step}")
        os.makedirs(ckpt_dir, exist_ok=True)

        # Save model weights in HuggingFace format
        model.save_pretrained(
            ckpt_dir,
            state_dict=state_dict,
            safe_serialization=True,
        )

        # Save Processor/Tokenizer if available
        if processor is not None:
            processor.save_pretrained(ckpt_dir)

        # Assemble and save trainer_state.json for training resumption and logging
        trainer_state = {
            "global_step": state_global_step,
            "log_history": state_log_history,
        }
        with open(os.path.join(ckpt_dir, "trainer_state.json"), "w") as f:
            json.dump(trainer_state, f, indent=4)

    return ctx


@node
def deepspeed_save_checkpoint(
    ctx: Context,
    /,
    *,
    model_for_training: Auto[Any],
    model: Auto[PreTrainedModel],
    processor: Auto[Any],
    output_dir: Auto[str],
    process_index: Auto[int],
    state_global_step: Auto[int],
    state_epoch_idx: Auto[int],
    state_log_history: Auto[list],
    save_optimizer: Auto[bool] = False,
) -> Context:
    """Checkpoint save with optional DeepSpeed optimizer state.

    Default (``save_optimizer=False``): saves HF model weights + trainer_state.json
    only (~6 GB for 3B model).  Resume loads weights and reinitialises optimizer
    (warm restart).

    ``save_optimizer=True``: additionally saves DeepSpeed native checkpoint
    (model + optimizer + scheduler) for exact resume (~30-50 GB for 3B model).
    """
    ckpt_dir = os.path.join(output_dir, f"checkpoint-{state_global_step}")

    if save_optimizer:
        model_for_training.save_checkpoint(ckpt_dir, tag="deepspeed")

    # _zero3_consolidated_16bit_state_dict is a collective op — all ranks must call it.
    _is_zero3 = (
        hasattr(model_for_training, "zero_optimization_stage")
        and model_for_training.zero_optimization_stage() == 3
    )
    if _is_zero3:
        state_dict = model_for_training._zero3_consolidated_16bit_state_dict()
    else:
        state_dict = model.state_dict()

    _merge_latent_norm_state(model, state_dict, zero3=_is_zero3)

    if process_index == 0:
        os.makedirs(ckpt_dir, exist_ok=True)
        model.save_pretrained(
            ckpt_dir,
            state_dict=state_dict,
            safe_serialization=True,
        )

        if processor is not None:
            processor.save_pretrained(ckpt_dir)

        trainer_state = {
            "global_step": state_global_step,
            "epoch_idx": state_epoch_idx,
            "log_history": state_log_history,
        }
        with open(os.path.join(ckpt_dir, "trainer_state.json"), "w") as f:
            json.dump(trainer_state, f, indent=4)

    import torch.distributed as dist
    if dist.is_initialized():
        dist.barrier()

    return ctx


@node
def resume_training_state(
    ctx: Context,
    /,
    *,
    resume_from_checkpoint: Auto[str],
    model_name_or_path: Auto[str],
    model_for_training: Auto[Any],
    model: Auto[PreTrainedModel],
    state_global_step: Ref[int],
    state_epoch_idx: Ref[int],
    state_log_history: Ref[list],
    train_dataloader: Auto[Any] = None,
    grad_acc_steps: Auto[int] = 1,
) -> Context:
    """Resume training from a checkpoint directory.

    If ``model_name_or_path`` equals ``resume_from_checkpoint``, weights are already
    loaded via ``from_pretrained`` — only training state is restored (state-only resume).

    Otherwise, if the directory contains a ``deepspeed/`` sub-folder, performs exact
    resume.  Without ``deepspeed/``, logs a warning (ZeRO-3 warm restart via
    load_state_dict is unreliable; use model_name_or_path=checkpoint instead).
    """
    if not resume_from_checkpoint or resume_from_checkpoint == "":
        return ctx

    import torch.distributed as dist
    is_rank0 = not dist.is_initialized() or dist.get_rank() == 0

    # Detect state-only resume: weights already loaded by from_pretrained
    ckpt_a = os.path.realpath(resume_from_checkpoint) if os.path.exists(resume_from_checkpoint) else resume_from_checkpoint
    model_a = os.path.realpath(model_name_or_path) if os.path.exists(model_name_or_path) else model_name_or_path
    state_only = (ckpt_a == model_a)

    if is_rank0:
        print(f"[resume] resume_from_checkpoint={resume_from_checkpoint} state_only={state_only}", flush=True)

    if not state_only:
        ds_ckpt_dir = os.path.join(resume_from_checkpoint, "deepspeed")
        if os.path.isdir(ds_ckpt_dir):
            model_for_training.load_checkpoint(resume_from_checkpoint, tag="deepspeed")
            if is_rank0:
                logger.info("Exact resume: loaded DeepSpeed checkpoint (model + optimizer + scheduler)")
        else:
            if is_rank0:
                logger.warning(
                    f"No deepspeed/ dir in {resume_from_checkpoint}. "
                    f"Warm restart via load_state_dict is unreliable under ZeRO-3. "
                    f"Use model_name_or_path={resume_from_checkpoint} instead."
                )

    trainer_state_path = os.path.join(resume_from_checkpoint, "trainer_state.json")
    if os.path.exists(trainer_state_path):
        with open(trainer_state_path, "r") as f:
            trainer_state = json.load(f)
        restored_step = trainer_state.get("global_step", 0)
        restored_epoch = trainer_state.get("epoch_idx", 0)
        restored_log_history = trainer_state.get("log_history", [])

        ctx = ctx.set(state_global_step, restored_step)
        ctx = ctx.set(state_epoch_idx, restored_epoch)
        ctx = ctx.set(state_log_history, restored_log_history)

        if is_rank0:
            print(f"[resume] restored global_step={restored_step}, epoch_idx={restored_epoch}", flush=True)

        # Fast-forward LR scheduler to match restored step
        if restored_step > 0 and model_for_training is not None:
            lr_scheduler = getattr(model_for_training, "lr_scheduler", None)
            if lr_scheduler is not None:
                for _ in range(restored_step):
                    lr_scheduler.step()
                if is_rank0:
                    cur_lr = lr_scheduler.get_last_lr()[0] if hasattr(lr_scheduler, "get_last_lr") else "unknown"
                    print(f"[resume] LR scheduler fast-forwarded to step {restored_step}, lr={cur_lr}", flush=True)

        if restored_step > 0 and train_dataloader is not None:
            if hasattr(train_dataloader.sampler, "skip_batches"):
                train_dataloader.sampler.skip_batches = restored_step * grad_acc_steps

        if dist.is_initialized() and dist.get_rank() == 0:
            logger.info(
                f"Resumed from {resume_from_checkpoint} "
                f"(global_step={restored_step}, epoch_idx={restored_epoch})"
            )
    else:
        if dist.is_initialized() and dist.get_rank() == 0:
            logger.warning(
                f"trainer_state.json not found in {resume_from_checkpoint}. "
                f"Training will start from step 0."
            )

    return ctx


@expression
def sft_mini_metrics(
    ctx: Context,
    /,
    *,
    step_loss: Auto[torch.Tensor],
) -> dict:
    return {"loss": step_loss}


@expression
def sft_global_metrics(
    ctx: Context,
    /,
    *,
    model_for_training: Auto[Any],
    optimizer: Auto[torch.optim.Optimizer],
) -> dict:
    grad_norm = model_for_training.get_global_grad_norm()
    if hasattr(grad_norm, "item"):
        grad_norm = grad_norm.item()
    lr = optimizer.param_groups[0]["lr"]
    return {
        "grad_norm": grad_norm,
        "learning_rate": lr,
    }


@wrapper
def with_hf_deepspeed_context(
    ctx: Context,
    wrapped: Node,
    call_next,
    /,
    *,
    deepspeed_config: Auto[dict],
) -> Context:
    """For safe ZeRO-3 load"""
    from transformers.integrations import HfDeepSpeedConfig
    from transformers.integrations.deepspeed import (
        set_hf_deepspeed_config,
        unset_hf_deepspeed_config,
    )

    hf_ds_config = HfDeepSpeedConfig(deepspeed_config)
    set_hf_deepspeed_config(hf_ds_config)

    try:
        ctx = call_next(ctx)
    finally:
        unset_hf_deepspeed_config()
        if "HF_DEEPSPEED_CONFIG" in os.environ:
            del os.environ["HF_DEEPSPEED_CONFIG"]

    return ctx


@node
def load_model(
    ctx: Context,
    /,
    *,
    model_name_or_path: Auto[str],
    model_cache_dir: Auto[str],
    bf16: Auto[bool],
    model: Ref[PreTrainedModel],
    model_type: Auto[str],
    deepspeed_config: Auto[dict],
) -> Context:
    attn_implementation = "streaming_attention"
    vision_attn_implementation = "flash_attention_2"
    if model_type not in MODEL_CLS:
        raise ValueError(
            f"Unsupported model_type: {model_type}. Choose from {list(MODEL_CLS.keys())}"
        )

    from transformers import AutoConfig
    from latentstream.model.utils import sync_config_vocab_from_checkpoint

    model_config = AutoConfig.from_pretrained(model_name_or_path)
    sync_config_vocab_from_checkpoint(model_name_or_path, model_config)

    lmm = MODEL_CLS[model_type].from_pretrained(
        model_name_or_path,
        config=model_config,
        cache_dir=model_cache_dir,
        attn_implementation=attn_implementation,
        dtype=(torch.bfloat16 if bf16 else None),
    )
    lmm.config.vision_config._attn_implementation = vision_attn_implementation

    from latentstream.model.latent_norm import (
        build_latent_step_norm,
        load_latent_norm_weights,
        resolve_norm_type,
    )

    _hs = getattr(lmm.config, "hidden_size", None) or getattr(
        lmm.config.text_config, "hidden_size"
    )
    _norm_type = resolve_norm_type(model_name_or_path)
    _norm = build_latent_step_norm(int(_hs), norm_type=_norm_type)
    if _norm is not None:
        _ds_stage = (
            deepspeed_config.get("zero_optimization", {}).get("stage", 0)
            if deepspeed_config
            else 0
        )
        if _ds_stage == 3:
            import deepspeed as _ds

            with _ds.zero.Init(config_dict_or_path=deepspeed_config):
                _norm = build_latent_step_norm(int(_hs), norm_type=_norm_type)
            lmm.latent_step_norm = _norm
            # Gather on rank 0 so the full norm vector can be loaded, then
            # broadcast the result back into the partitioned parameters.
            _norm_params = list(_norm.parameters())
            with _ds.zero.GatheredParameters(_norm_params, modifier_rank=0):
                if (
                    not torch.distributed.is_initialized()
                    or torch.distributed.get_rank() == 0
                ):
                    load_latent_norm_weights(_norm, model_name_or_path)
        else:
            lmm.latent_step_norm = _norm
            load_latent_norm_weights(_norm, model_name_or_path)

    return ctx.update({model: lmm})


@node
def configure_model_gradients(
    ctx: Context,
    /,
    *,
    model: Auto[PreTrainedModel],
) -> Context:
    for n, p in model.model.visual.named_parameters():
        p.requires_grad = False
    for n, p in model.model.visual.merger.named_parameters():
        p.requires_grad = True
    for n, p in model.model.language_model.named_parameters():
        p.requires_grad = True
    model.lm_head.requires_grad = True
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:

        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)

        model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
    return ctx


class DataArgs:
    pass


@node
def train_pipeline(
    ctx: Context,
    /,
    *,
    nodes: list[Node],
) -> Context:
    ctx = sequential_exec(ctx, nodes)
    return ctx
