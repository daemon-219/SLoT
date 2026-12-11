"""
Latent streaming MCQ evaluation (parallel to :mod:`eval_common`).

Uses :func:`~latentstream.model.inference_latent_mask.create_streaming_window_engine_latent`
(causal or training_strict) and latent sampling in :mod:`latentstream.model.inference_latent`.
Reuses ``streaming_video_chat`` from ``inference.py`` for chunk orchestration only.
Does **not** modify ``eval_common.py``.
"""

from __future__ import annotations

import gc
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import tqdm
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoProcessor

_EVAL_DIR = Path(__file__).resolve().parent
_WORKSPACE_ROOT = _EVAL_DIR.parent
_PROJECT_ROOT = _WORKSPACE_ROOT.parent

for _p in (str(_PROJECT_ROOT), str(_WORKSPACE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from latentstream.model import MODEL_CLS, DEFAULT_VIDEO_FLEX_WINDOW_SIZE, get_text_config
from latentstream.model.inference import streaming_video_chat
from latentstream.model.inference_latent import (
    build_latent_free_sample_kwargs,
    build_latent_mcq_sample_kwargs,
    latent_think_budget_sample,
    latent_think_budget_sample_restricted,
)
from latentstream.model.inference_latent_mask import create_streaming_window_engine_latent
from latentstream.data.stream_data_processor import (
    LATENT_SYSTEM_PROMPT,
    QWEN_TEMPLATE_WO_SYSTEM,
    FRAMES_PER_CHUNK,
    DEFAULT_MAX_CHUNKS,
    DEFAULT_INFERENCE_MIN_PIXELS,
    DEFAULT_INFERENCE_MAX_PIXELS,
)

from latentstream.eval.eval_common import (
    MCQDataset,
    NoPadDistributedSampler,
    setup_distributed,
    cleanup_distributed,
    build_results,
    save_results,
    _sync_qwen25vl_vocab_from_checkpoint_json,
    _PRELOAD_FAILED,
    MAX_NEW_TOKENS,
    MIN_PIXELS,
    MAX_PIXELS,
)

DEFAULT_LR_START = "<latent_think>"
DEFAULT_LR_END = "</latent_think>"
DEFAULT_NUM_LATENT_STEPS = 4


def load_model_and_processor_latent(
    model_path: str,
    local_rank: int = 0,
    *,
    model_type: str,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
):
    if model_type not in MODEL_CLS:
        raise ValueError(
            f"Unsupported model_type: {model_type}. Choose from {list(MODEL_CLS.keys())}"
        )

    model_config = AutoConfig.from_pretrained(model_path)
    _sync_qwen25vl_vocab_from_checkpoint_json(model_path, model_config)

    model = MODEL_CLS[model_type].from_pretrained(
        model_path,
        config=model_config,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map=f"cuda:{local_rank}",
    )
    processor = AutoProcessor.from_pretrained(
        model_path, padding_side="left", fix_mistral_regex=True
    )

    vp = processor.video_processor
    vp.max_pixels = max_pixels
    vp.min_pixels = min_pixels
    vp.size["shortest_edge"] = min_pixels
    vp.size["longest_edge"] = max_pixels

    model.config.text_config._attn_implementation = "flash_attention_2_infer"
    from latentstream.model.latent_norm import ensure_latent_norm

    ensure_latent_norm(model, model_path)
    model.eval()
    return model, processor


def add_latent_common_args(parser):
    """Benchmark-agnostic CLI args for latent eval (extends eval_common-style flags)."""
    parser.add_argument(
        "--video_dir",
        type=str,
        required=True,
        help="Root directory for video files (joined with the ``video`` field in JSONL).",
    )
    parser.add_argument(
        "--benchmark_jsonl",
        type=str,
        required=True,
        help="Path to benchmark JSONL annotation file.",
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to model directory."
    )
    parser.add_argument("--frames_per_chunk", type=int, default=FRAMES_PER_CHUNK)
    parser.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument(
        "--sample", type=int, default=None, help="Subsample N items (for debugging)."
    )
    parser.add_argument(
        "--sample_seed",
        type=int,
        default=42,
        help="Random seed for --sample.",
    )
    parser.add_argument(
        "--remaining_seconds",
        type=int,
        default=DEFAULT_MAX_CHUNKS,
        help="Max seconds to process.",
    )
    parser.add_argument(
        "--think_budget", type=int, default=20, help="Max thinking tokens budget."
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="qwen2.5vl",
        choices=list(MODEL_CLS.keys()),
        help="Model type.",
    )
    parser.add_argument(
        "--slack_time", type=float, default=3.0, help="Slack time window in seconds."
    )
    parser.add_argument(
        "--min_pixels",
        type=int,
        default=MIN_PIXELS,
        help="Minimum number of pixels for video processing.",
    )
    parser.add_argument(
        "--max_pixels",
        type=int,
        default=MAX_PIXELS,
        help="Maximum number of pixels for video processing.",
    )
    parser.add_argument(
        "--num_latent_steps",
        type=int,
        default=DEFAULT_NUM_LATENT_STEPS,
        help="Latent KV steps after <latent_think> (0 disables latent KV).",
    )
    parser.add_argument(
        "--lr_start",
        type=str,
        default=DEFAULT_LR_START,
        help="Opening boundary token for latent KV trigger.",
    )
    parser.add_argument(
        "--lr_end",
        type=str,
        default=DEFAULT_LR_END,
        help="Primary think closing token for budget / suffix logic.",
    )
    parser.add_argument(
        "--eval_sampling",
        type=str,
        default="mcq",
        choices=("mcq", "free"),
        help="mcq: restricted suffix (align eval_common); free: budget only (align demo).",
    )
    parser.add_argument(
        "--explicit_bridge",
        action="store_true",
        help="Use <think>/</think> as latent boundaries.",
    )
    parser.add_argument(
        "--attention_mode",
        type=str,
        default="training_strict",
        choices=("causal", "training_strict"),
        help="causal: full causal + graph decode (inference_latent). "
        "training_strict: GC-flex type masks (inference_latent_mask). "
        "Default training_strict (align demo_latent align-eval).",
    )
    parser.add_argument(
        "--video_flex_window_size",
        type=int,
        default=20,
        help="Video KV sliding window width (eviction only). Default 3 (align demo_latent).",
    )
    parser.add_argument(
        "--force_latent_think",
        action="store_true",
        default=True,
        help="Force <latent_think> as the first generated token each chunk (default: on).",
    )
    parser.add_argument(
        "--no_force_latent_think",
        dest="force_latent_think",
        action="store_false",
        help="Disable forced <latent_think> per chunk (adaptive think sampling).",
    )
    parser.add_argument(
        "--force_answer",
        action="store_true",
        default=False,
        help="Force first token to be <silent> (no reasoning at all, K=0).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader num_workers. Default 0 to avoid OOM from parallel video decoding.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from checkpoint if a previous run was interrupted.",
    )


def _resolve_lr_token_ids(processor, lr_start: str, lr_end: str) -> tuple[int, int]:
    tok = processor.tokenizer
    lr_start_id = tok.convert_tokens_to_ids(lr_start)
    lr_end_id = tok.convert_tokens_to_ids(lr_end)
    if lr_start_id is None or lr_end_id is None:
        raise ValueError(
            f"Boundary tokens {lr_start!r}/{lr_end!r} are missing from the tokenizer."
        )
    return int(lr_start_id), int(lr_end_id)


def parse_mcq_prediction_latent(
    gen_tokens: torch.Tensor,
    *,
    processor,
    response_token_id: int,
    strict_option_ids: list[int],
    options: list[str],
) -> tuple[int | None, str]:
    """
    Parse MCQ index from a generated chunk.

    Primary path matches eval_common: token immediately after the first ``<response>``
    must be one of *strict_option_ids*. Latent models often violate that layout
    (free-form text after ``<response>``, or ``<response>`` before ``</…>``), so we
    fall back to scanning tokens and light text heuristics on the decoded tail.
    """
    ids = gen_tokens.detach().cpu().tolist()
    strict_set = set(int(x) for x in strict_option_ids)

    resp_positions = [i for i, t in enumerate(ids) if int(t) == int(response_token_id)]
    if resp_positions:
        rp = resp_positions[0]
        if rp + 1 < len(ids) and int(ids[rp + 1]) in strict_set:
            return strict_option_ids.index(int(ids[rp + 1])), "strict_next"
        for j in range(rp + 1, len(ids)):
            tid = int(ids[j])
            if tid in strict_set:
                return strict_option_ids.index(tid), "strict_scan"

    text = processor.decode(gen_tokens)
    if "<response>" not in text:
        return None, "no_response_tag"
    tail = text.split("<response>", 1)[1]
    if "<|im_end|>" in tail:
        tail = tail.split("<|im_end|>", 1)[0]
    tail = tail.strip()
    if not tail:
        return None, "empty_tail"

    m = re.match(r"^\s*([A-E]|Yes|No|\d+)\b", tail, flags=re.IGNORECASE)
    if m:
        label = m.group(1)
        for i, opt in enumerate(options):
            if opt.lower() == label.lower():
                return i, "text_label"

    for i, opt in enumerate(options):
        if len(opt) == 1 and opt.isalpha():
            if re.search(rf"\b{re.escape(opt)}\b", tail, flags=re.IGNORECASE):
                return i, "text_letter"
        if opt.isdigit() and re.search(rf"\b{re.escape(opt)}\b", tail):
            return i, "text_digit"
    return None, "unmatched"


def _patch_qwen_vl_video_fallback():
    """Prevent qwen_vl_utils from falling back to torchvision for corrupt videos.

    torchvision's ``io.read_video`` decodes ALL frames into memory before sampling,
    which causes OOM on long/high-res videos (e.g. 420s @ 30fps = 12600 frames).
    torchcodec only loads the sampled frames.  When torchcodec fails on a corrupt
    video, falling back to torchvision causes a guaranteed OOM in cgroup-limited
    containers.

    This patch replaces the torchvision backend with a stub that always raises,
    so the outer try-catch handles it gracefully (random guess + checkpoint save).
    """
    try:
        import qwen_vl_utils.vision_process as vp

        def _torchvision_disabled(ele):
            raise RuntimeError(
                "torchvision video fallback is disabled to prevent OOM. "
                "The primary video backend (torchcodec) failed on this video."
            )

        vp.VIDEO_READER_BACKENDS["torchvision"] = _torchvision_disabled
    except ImportError:
        pass


_patch_qwen_vl_video_fallback()


@torch.inference_mode()
def mcq_predict_streaming_latent(
    model,
    processor,
    benchmark_path: str,
    video_dir: str,
    options: list[str],
    question_prefix: str = "",
    question_postfix: str = "\nPlease select the correct answer.",
    max_len: int = 24576,
    frames_per_chunk: int = FRAMES_PER_CHUNK,
    max_new_tokens: int = MAX_NEW_TOKENS,
    remaining_seconds: int = DEFAULT_MAX_CHUNKS,
    think_budget: int = 20,
    rank: int = 0,
    world_size: int = 1,
    *,
    model_type: str,
    slack_time: float = 3.0,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
    num_latent_steps: int = DEFAULT_NUM_LATENT_STEPS,
    lr_start: str = DEFAULT_LR_START,
    lr_end: str = DEFAULT_LR_END,
    eval_sampling: str = "mcq",
    explicit_bridge: bool = False,
    force_latent_think: bool = False,
    force_answer: bool = False,
    subsample: int | None = None,
    sample_seed: int = 42,
    attention_mode: str = "training_strict",
    video_flex_window_size: int | None = 20,
    num_workers: int = 0,
    resume: bool = False,
    model_path: str = "",
):
    """Latent streaming MCQ prediction (parallel to :func:`eval_common.mcq_predict_streaming`)."""
    if explicit_bridge:
        lr_start = "<think>"
        lr_end = "</think>"

    lr_start_id, lr_end_id = _resolve_lr_token_ids(processor, lr_start, lr_end)

    if eval_sampling == "mcq":
        sample_fn = latent_think_budget_sample_restricted
        sample_kwargs, generate_extra_kwargs = build_latent_mcq_sample_kwargs(
            processor.tokenizer,
            think_budget=think_budget,
            options=options,
            num_latent_steps=0 if force_answer else num_latent_steps,
            lr_start_token_id=lr_start_id,
            lr_end_token_id=lr_end_id,
            force_lr_start_first_token=False if force_answer else force_latent_think,
        )
        break_on_answer = True
    else:
        sample_fn = latent_think_budget_sample
        sample_kwargs, generate_extra_kwargs = build_latent_free_sample_kwargs(
            processor.tokenizer,
            think_budget=think_budget,
            num_latent_steps=0 if force_answer else num_latent_steps,
            lr_start_token_id=lr_start_id,
            lr_end_token_id=lr_end_id,
            force_lr_start_first_token=False if force_answer else force_latent_think,
        )
        break_on_answer = False

    response_token_id = processor.tokenizer.convert_tokens_to_ids("<response>")
    force_answer_start_token_id = response_token_id if force_answer else None
    strict_option_ids = [
        processor.tokenizer(opt, add_special_tokens=False).input_ids[-1]
        for opt in options
    ]

    dataset = MCQDataset(
        benchmark_path,
        sample=subsample,
        sample_seed=sample_seed,
        video_dir=video_dir,
        processor=processor,
        model_type=model_type,
        frames_per_chunk=frames_per_chunk,
        max_chunks=remaining_seconds,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        slack_time=slack_time,
    )

    if world_size > 1:
        sampler = NoPadDistributedSampler(dataset, num_replicas=world_size, rank=rank)
    else:
        sampler = None
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        collate_fn=lambda batch: batch[0],
        num_workers=num_workers,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )

    video_token_id = processor.tokenizer.convert_tokens_to_ids(["<|video_pad|>"])[0]
    if video_flex_window_size is None:
        video_flex_window_size = getattr(
            model.config, "video_flex_window_size", DEFAULT_VIDEO_FLEX_WINDOW_SIZE
        )
    video_flex_window_size = int(video_flex_window_size)
    text_cfg = get_text_config(model.config)
    engine = create_streaming_window_engine_latent(
        model,
        # force_answer → K=0, causal engine (base generate, no strict masks)
        attention_mode="causal" if force_answer else attention_mode,
        batch_size=1,
        max_len=max_len,
        num_hidden_layers=text_cfg.num_hidden_layers,
        num_key_value_heads=text_cfg.num_key_value_heads,
        head_dim=text_cfg.hidden_size // text_cfg.num_attention_heads,
        vocab_size=text_cfg.vocab_size,
        pad_token_id=model.generation_config.pad_token_id,
        eos_token_ids=model.generation_config.eos_token_id,
        video_token_id=video_token_id,
        video_flex_window_size=video_flex_window_size,
        hidden_size=text_cfg.hidden_size,
    )

    predictions = []
    datums = []
    local_indices = []

    # --- Checkpoint: resume from previous partial run ---
    # Store per-model so different checkpoints don't share resume state.
    model_tag = os.path.basename(os.path.normpath(model_path))
    ckpt_dir = os.path.join(benchmark_path + ".eval_ckpt", model_tag)
    ckpt_file = os.path.join(ckpt_dir, f"rank{rank}.json")
    attempted_file = os.path.join(ckpt_dir, f"rank{rank}.attempted")
    completed_indices: set = set()
    attempted_indices: set = set()
    if resume:
        if os.path.exists(ckpt_file):
            with open(ckpt_file, "r") as f:
                ckpt_data = json.load(f)
            for entry in ckpt_data:
                completed_indices.add(entry["idx"])
                local_indices.append(entry["idx"])
                predictions.append(entry["prediction"])
                datums.append(entry["datum"])
            if rank == 0:
                print(f"[checkpoint] Resumed {len(completed_indices)} completed samples from {ckpt_file}")
        if os.path.exists(attempted_file):
            with open(attempted_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        attempted_indices.add(int(line))
            crashed = attempted_indices - completed_indices
            if crashed and rank == 0:
                print(f"[checkpoint] Skipping {len(crashed)} crashed samples: {sorted(crashed)}")

    skip_indices = completed_indices | attempted_indices
    dataset.set_skip_indices(skip_indices)

    def _save_checkpoint():
        if not resume:
            return
        os.makedirs(ckpt_dir, exist_ok=True)
        entries = []
        for i, (idx_val, pred, dat) in enumerate(zip(local_indices, predictions, datums)):
            entries.append({"idx": idx_val, "prediction": int(pred), "datum": dat})
        with open(ckpt_file, "w") as f:
            json.dump(entries, f)

    os.makedirs(ckpt_dir, exist_ok=True)
    attempted_fh = open(attempted_file, "a") if resume else None

    for idx, datum, preloaded in tqdm.tqdm(
        dataloader, desc="Processing samples (latent)", disable=(rank != 0)
    ):
        if idx in skip_indices:
            continue

        if preloaded is _PRELOAD_FAILED:
            print(f"Warning: skipping sample {idx} (video load failed/crashed)")
            predictions.append(random.randint(0, len(options) - 1))
            datums.append({**datum, "success": False})
            local_indices.append(idx)
            _save_checkpoint()
            continue

        if attempted_fh is not None:
            attempted_fh.write(f"{idx}\n")
            attempted_fh.flush()

        try:
            video_path = os.path.join(dataset.data_dir, datum["video"])

            if preloaded is not None and "original_video_end" in preloaded:
                query_ts = preloaded["original_video_end"]
                run_video_end = preloaded["video_end"]
            else:
                base_end = datum.get("video_end")
                if base_end is not None:
                    query_ts = base_end
                    run_video_end = (
                        base_end + slack_time if slack_time > 0 else base_end
                    )
                else:
                    raise ValueError(
                        f"Sample {idx}: Cannot determine video_end/query time."
                    )

            if "options" in datum and datum["options"]:
                query = (
                    question_prefix
                    + datum["question"]
                    + "\n"
                    + "\n".join(datum["options"])
                    + question_postfix
                )
            else:
                query = datum["question"]

            answered = False
            try:
                stream_iter = streaming_video_chat(
                    engine=engine,
                    processor=processor,
                    video_path=video_path,
                    queries=[{"content": query, "timestamp": query_ts}],
                    video_start=datum.get("video_start", 0.0),
                    video_end=run_video_end,
                    frames_per_chunk=frames_per_chunk,
                    max_chunks=remaining_seconds,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                    max_new_tokens=max_new_tokens,
                    system_prompt=LATENT_SYSTEM_PROMPT,
                    chat_template_wo_system=QWEN_TEMPLATE_WO_SYSTEM,
                    sample=sample_fn,
                    sample_kwargs=sample_kwargs,
                    model_type=model_type,
                    preloaded_video=preloaded,
                    slack_time=slack_time,
                    break_on_answer=break_on_answer,
                    generate_extra_kwargs=generate_extra_kwargs,
                    force_answer_start_token_id=force_answer_start_token_id,
                )
                for result in stream_iter:
                    if break_on_answer and result["is_answer"]:
                        gen_tokens = result["generated_tokens"][0]
                        decoded = processor.decode(gen_tokens)
                        predicted_idx, parse_method = parse_mcq_prediction_latent(
                            gen_tokens,
                            processor=processor,
                            response_token_id=response_token_id,
                            strict_option_ids=strict_option_ids,
                            options=options,
                        )
                        if predicted_idx is None:
                            print(
                                f"Warning: could not parse answer from {decoded!r} "
                                f"(reason={parse_method})"
                            )
                            predicted_idx = random.randint(0, len(options) - 1)
                        elif parse_method != "strict_next":
                            print(
                                f"Warning: loose parse ({parse_method}) from {decoded!r}"
                            )

                        print(
                            f"[Answer] {decoded} -> {options[predicted_idx]}"
                        )
                        predictions.append(predicted_idx)
                        datums.append({**datum, "success": True})
                        local_indices.append(idx)
                        answered = True
            except RuntimeError as exc:
                if "Deadline exceeded" not in str(exc):
                    raise
                print(
                    f"Warning sample {idx}: query deadline without <response>, "
                    "using random option."
                )

            if break_on_answer and not answered:
                predictions.append(random.randint(0, len(options) - 1))
                datums.append({**datum, "success": False})
                local_indices.append(idx)

        except Exception as e:
            print(f"Error processing sample {idx}: {e}")
            import traceback

            traceback.print_exc()
            predictions.append(random.randint(0, len(options) - 1))
            datums.append({**datum, "success": False})
            local_indices.append(idx)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
            _save_checkpoint()

    _save_checkpoint()

    if attempted_fh is not None:
        attempted_fh.close()

    # Clean up checkpoint files after successful completion.
    if resume and os.path.exists(ckpt_file):
        try:
            os.remove(ckpt_file)
            if os.path.exists(attempted_file):
                os.remove(attempted_file)
            if os.path.isdir(ckpt_dir) and not os.listdir(ckpt_dir):
                os.rmdir(ckpt_dir)
            if rank == 0:
                print(f"[checkpoint] Eval complete, cleaned up {ckpt_dir}")
        except OSError:
            pass

    if world_size > 1:
        local_data = list(zip(local_indices, predictions, datums))
        gathered_data = [None] * world_size
        dist.all_gather_object(gathered_data, local_data)

        if rank == 0:
            all_data = []
            for proc_data in gathered_data:
                all_data.extend(proc_data)
            all_data.sort(key=lambda x: x[0])
            return np.array([d[1] for d in all_data]), [d[2] for d in all_data], 0
        return np.array(predictions), datums, rank

    return np.array(predictions), datums, 0
