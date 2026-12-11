from slyme.utils.registry import Registry
from slyme.context import Ref
from slyme.node import Node
from slyme.builder import builder
from deepslyme.context.metadata import ARG, Arg

from deepslyme.node.common import (
    set_seed,
    free_memory,
    empty_cache_by_step as empty_cache,
    prepare_inputs,
    clean_step_inputs,
    setup_dtype,
    create_optimizer,
    create_scheduler,
    init_progress,
    update_progress,
    destroy_progress,
    dataloader_loop,
)
from latentstream.trainer.dataloader import prepare_distributed_dataloader
from deepslyme.node.integration.deepspeed import (
    deepspeed_init_distributed,
    deepspeed_config_init,
    deepspeed_backward,
    deepspeed_step,
    deepspeed_initialize,
    deepspeed_set_grad_acc_boundary,
    deepspeed_with_grad_acc_boundary,
)
from deepslyme.node.integration.liger_kernel import apply_liger_kernel
from deepslyme.node.sft import (
    init_training_state,
    epoch_loop,
    dataloader_set_epoch,
)
from deepslyme.node.metric import collect_metrics, reduce_and_log_metrics

from latentstream.trainer.sft import (
    build_optimizer_kwargs,
    set_gradient_checkpointing,
    align_special_tokens,
    set_model_train,
    model_zero_grad,
    check_should_save,
    update_deepspeed_config_by_hidden_size,
    deepspeed_save_checkpoint,
    resume_training_state,
    sft_mini_metrics,
    sft_global_metrics,
    with_hf_deepspeed_context,
    load_model,
    configure_model_gradients,
    train_pipeline,
)
from latentstream.trainer.sft_latent import (
    compute_loss_latent_gc_flex,
    init_dataset_latent,
    init_processor_latent,
    resize_embeddings_after_latent_token,
)
from latentstream.trainer.scope import latent_parallel_scope


TRAINER_BUILDERS = Registry("TrainerBuilders")


@TRAINER_BUILDERS.register(key="sft_latent_parallel")
@builder
def build_hf_deepspeed_train_latent_parallel() -> Node:
    scope = latent_parallel_scope()
    train_data_scope = {
        "dataset": Ref("train_dataset"),
        "train_dataset": Ref("train_dataset"),
        "bsz": Ref(
            "args.train.per_device_train_batch_size", metadata={ARG: Arg(default=1)}
        ),
        "dataloader": Ref("train_dataloader"),
        "train_dataloader": Ref("train_dataloader"),
    }

    train_nodes: list[Node] = [
        deepspeed_init_distributed(scope),
        set_seed(scope),
        deepspeed_config_init(scope, train_data_scope, hidden_size=None),
        setup_dtype(scope),
        build_optimizer_kwargs(scope),
        load_model(scope).add_wrappers(with_hf_deepspeed_context(scope)),
        update_deepspeed_config_by_hidden_size(scope),
        configure_model_gradients(scope),
        init_processor_latent(scope),
        resize_embeddings_after_latent_token(scope),
        init_dataset_latent(scope, train_data_scope),
        apply_liger_kernel(scope),
        align_special_tokens(scope),
        free_memory(scope),
        prepare_distributed_dataloader(scope, train_data_scope),
        init_training_state(scope, train_data_scope),
        create_optimizer(scope),
        create_scheduler(scope),
        set_gradient_checkpointing(scope),
        set_model_train(scope),
        deepspeed_initialize(scope),
        resume_training_state(scope, train_data_scope),
        model_zero_grad(scope),
        init_progress(scope),
        epoch_loop(
            scope,
            nodes=[
                dataloader_set_epoch(scope, train_data_scope),
                dataloader_loop(
                    scope,
                    train_data_scope,
                    mini_step_nodes=[
                        deepspeed_set_grad_acc_boundary(scope),
                        prepare_inputs(scope),
                        compute_loss_latent_gc_flex(scope),
                        collect_metrics(scope, current_metrics=sft_mini_metrics(scope)),
                        clean_step_inputs(scope),
                        empty_cache(scope),
                        deepspeed_backward(scope),
                    ],
                    global_step_nodes=[
                        deepspeed_step(scope).add_wrappers(
                            deepspeed_with_grad_acc_boundary(
                                scope,
                                step_should_sync_grad=True,
                                reset_boundary_to=False,
                            )
                        ),
                        collect_metrics(
                            scope, current_metrics=sft_global_metrics(scope)
                        ),
                        reduce_and_log_metrics(
                            scope,
                            metric_defs={
                                "loss": "mean",
                                "grad_norm": "latest",
                                "learning_rate": "latest",
                            },
                        ),
                        update_progress(scope),
                        deepspeed_save_checkpoint(scope).add_wrappers(
                            check_should_save(scope)
                        ),
                    ],
                ),
            ],
        ),
        deepspeed_save_checkpoint(scope),
        destroy_progress(scope),
    ]
    return train_pipeline(nodes=train_nodes)


@TRAINER_BUILDERS.register(key="sft_latent_parallel_opt")
@builder
def build_hf_deepspeed_train_latent_parallel_optimized() -> Node:
    return build_hf_deepspeed_train_latent_parallel()
