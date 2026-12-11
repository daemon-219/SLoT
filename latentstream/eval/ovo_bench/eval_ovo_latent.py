"""OVO-Bench evaluation with latent streaming engine (parallel to ``eval_ovo.py``)."""

import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_latent_common import (
    add_latent_common_args,
    setup_distributed,
    cleanup_distributed,
    load_model_and_processor_latent,
    mcq_predict_streaming_latent,
)
from latentstream.eval.eval_common import build_results, save_results


def evaluate_ovobench_results(results: list):
    task_to_counts = {}
    for result in results:
        task = result["task"]
        if task not in task_to_counts:
            task_to_counts[task] = {"correct": 0, "total": 0}
        task_to_counts[task]["total"] += 1
        if result["response"][: len(result["answer"])] == result["answer"]:
            task_to_counts[task]["correct"] += 1

    rt_accs, bt_accs, fr_accs = [], [], []
    for task, counts in task_to_counts.items():
        acc = counts["correct"] / counts["total"]
        print(f"{task}: {counts['correct']}/{counts['total']}={acc}")
        if task in ["OCR", "ACR", "ATR", "STU", "FPD", "OJR"]:
            rt_accs.append(acc)
        elif task in ["EPM", "ASI", "HLD"]:
            bt_accs.append(acc)
        else:
            fr_accs.append(acc)

    if rt_accs:
        print(
            f"Real-Time Visual Perception avg.: {sum(rt_accs)}/{len(rt_accs)}="
            f"{sum(rt_accs) / len(rt_accs)}"
        )
    if bt_accs:
        print(
            f"Backward Tracing avg.: {sum(bt_accs)}/{len(bt_accs)}="
            f"{sum(bt_accs) / len(bt_accs)}"
        )
    if fr_accs:
        print(
            f"Forward Tracing avg.: {sum(fr_accs)}/{len(fr_accs)}="
            f"{sum(fr_accs) / len(fr_accs)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="OVO-Bench with latent streaming model."
    )
    add_latent_common_args(parser)
    args = parser.parse_args()

    local_rank, rank, world_size = setup_distributed()

    model, processor = load_model_and_processor_latent(
        args.model_path,
        local_rank,
        model_type=args.model_type,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    options = [
        "No",
        "Yes",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "A",
        "B",
        "C",
        "D",
        "E",
    ]

    predictions, datums, process_index = mcq_predict_streaming_latent(
        model=model,
        processor=processor,
        benchmark_path=args.benchmark_jsonl,
        video_dir=args.video_dir,
        options=options,
        frames_per_chunk=args.frames_per_chunk,
        max_new_tokens=args.max_new_tokens,
        remaining_seconds=args.remaining_seconds,
        think_budget=args.think_budget,
        rank=rank,
        world_size=world_size,
        model_type=args.model_type,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        slack_time=args.slack_time,
        num_latent_steps=args.num_latent_steps,
        lr_start=args.lr_start,
        lr_end=args.lr_end,
        eval_sampling=args.eval_sampling,
        explicit_bridge=args.explicit_bridge,
        force_latent_think=args.force_latent_think,
        force_answer=args.force_answer,
        subsample=args.sample,
        sample_seed=args.sample_seed,
        attention_mode=args.attention_mode,
        video_flex_window_size=args.video_flex_window_size,
        num_workers=args.num_workers,
        resume=args.resume,
        model_path=args.model_path,
    )

    if process_index == 0:
        results = build_results(datums, predictions, options)
        latent_tag = f"latent{args.num_latent_steps}"
        filename = (
            f"result_latent_{latent_tag}_{args.min_pixels}_{args.max_pixels}_"
            f"{args.remaining_seconds}_{args.think_budget}_{args.max_new_tokens}.json"
        )
        save_path = os.path.join(args.model_path, "eval", "ovo_bench", filename)
        save_results(results, save_path, evaluate_ovobench_results)

    cleanup_distributed(world_size)
