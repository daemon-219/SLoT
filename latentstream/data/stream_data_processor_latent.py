"""
Latent (implicit reasoning) SFT data path.

This module delegates message construction / tokenisation to
``stream_data_processor.preprocess_qwen_visual`` with:
``implicit_reasoning=True`` and ``num_latent_slots=N``.

All chunks are fully implicit (latent thinking).
"""

from __future__ import annotations

from typing import Any, Dict

from latentstream.data.stream_data_processor import (
    DEFAULT_MAX_CHUNKS,
    DataCollatorForSupervisedDataset,
    LazySupervisedDataset,
    compute_position_ids,
    preprocess_qwen_visual,
)


def preprocess_qwen_visual_latent(
    sources,
    processor,
    model_type: str,
    num_latent_slots: int,
    max_chunks: int,
) -> Dict[str, Any]:
    return preprocess_qwen_visual(
        sources=sources,
        processor=processor,
        model_type=model_type,
        implicit_reasoning=True,
        num_latent_slots=int(num_latent_slots),
        remaining_video_chunks=3,
        max_chunks=int(max_chunks),
    )


class LazySupervisedDatasetLatent(LazySupervisedDataset):
    """Like ``LazySupervisedDataset`` but emits latent placeholder assistant spans."""

    def __init__(self, processor, data_args):
        if not hasattr(data_args, "num_latent_slots"):
            raise ValueError(
                "Set ``data_args.num_latent_slots`` (int) for latent SFT, e.g. 4."
            )
        super().__init__(processor, data_args)
        self.item_fn = self._get_item_latent

    def _get_item_latent(self, sources) -> Dict[str, Any]:
        data_dict = preprocess_qwen_visual_latent(
            sources,
            self.processor,
            model_type=self.model_type,
            num_latent_slots=int(self.data_args.num_latent_slots),
            max_chunks=int(getattr(self.data_args, "max_chunks", DEFAULT_MAX_CHUNKS)),
        )

        seq_len = data_dict["input_ids"][0].size(0)

        data_dict["position_ids"] = compute_position_ids(
            data_dict,
            self.processor,
            self.model_type,
        )
        data_dict["attention_mask"] = [seq_len]

        return data_dict


def make_supervised_data_module_latent(
    processor, data_args, vocab_size: int
) -> Dict[str, Any]:
    """Dataset + collator for latent Coconut SFT."""
    train_dataset = LazySupervisedDatasetLatent(processor, data_args=data_args)
    use_ce_weight = bool(getattr(data_args, "use_ce_weight", False))
    data_collator = DataCollatorForSupervisedDataset(
        processor.tokenizer, vocab_size=vocab_size, use_ce_weight=use_ce_weight
    )
    return dict(
        train_dataset=train_dataset,
        eval_dataset=None,
        data_collator=data_collator,
    )
