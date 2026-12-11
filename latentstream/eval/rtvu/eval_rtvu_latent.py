"""RTVU evaluation with latent streaming engine (parallel to ``eval_rtvu.py``)."""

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


def _acc(counts):
    return counts["correct"] / counts["total"] if counts["total"] else 0.0


def _update(bucket, key, correct):
    bucket.setdefault(key, {"correct": 0, "total": 0})
    bucket[key]["total"] += 1
    if correct:
        bucket[key]["correct"] += 1


def evaluate_rtvu_results(results: list):
    task_counts = {}
    frames_counts = {}
    temporal_counts = {}
    sample_counts = {}
    total_correct = 0
    total = len(results)

    for r in results:
        correct = r["response"] == r["answer"]
        if correct:
            total_correct += 1

        _update(task_counts, r.get("task_type", r.get("task", "Unknown")), correct)
        _update(frames_counts, r.get("frames_required", "unknown"), correct)
        _update(temporal_counts, r.get("temporal_clue_type", "unknown"), correct)
        _update(sample_counts, r.get("sample_id", "unknown"), correct)

    print("=" * 60)
    print("Real-Time Visual Understanding Evaluation Results (latent)")
    print("=" * 60)
    print(
        f"\nOverall: {total_correct}/{total} = "
        f"{_acc({'correct': total_correct, 'total': total}):.4f}"
    )

    print("\n--- Per Task Type ---")
    for task, c in sorted(task_counts.items()):
        print(f"  {task:<28s}: {c['correct']:>4d}/{c['total']:<4d} = {_acc(c):.4f}")

    print("\n--- Per Frames Required ---")
    for fr, c in sorted(frames_counts.items()):
        print(f"  {fr:<12s}: {c['correct']:>4d}/{c['total']:<4d} = {_acc(c):.4f}")

    print("\n--- Per Temporal Clue Type ---")
    for tc, c in sorted(temporal_counts.items()):
        print(f"  {tc:<12s}: {c['correct']:>4d}/{c['total']:<4d} = {_acc(c):.4f}")

    task_accs = [_acc(c) for c in task_counts.values() if c["total"]]
    if task_accs:
        print(f"\nMean per-task-type accuracy: {sum(task_accs) / len(task_accs):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RTVU with latent streaming model.")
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

    options = ["A", "B", "C", "D"]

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
        save_path = os.path.join(args.model_path, "eval", "rtvu", filename)
        save_results(results, save_path, evaluate_rtvu_results)

    cleanup_distributed(world_size)
