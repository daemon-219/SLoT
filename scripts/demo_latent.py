"""
Streaming video demo using implicit latent reasoning (:mod:`latentstream.model.inference_latent`).

By default, latent boundaries use dedicated tokens:
``<latent_think> ... </latent_think>`` (see ``--lr_start`` / ``--lr_end``).

Uses ``LATENT_SYSTEM_PROMPT`` for latent-specific reasoning instructions.

Usage::

    python scripts/demo_latent.py --model_path /path/to/checkpoint --video_path /path/to/video.mp4
    python scripts/demo_latent.py --mode latent             # force <latent_think> + KV chain each chunk (default)
    python scripts/demo_latent.py --mode align-eval         # eval MCQ restricted suffix
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import torch
from transformers import AutoConfig, AutoProcessor

from latentstream.data.stream_data_processor import LATENT_SYSTEM_PROMPT, QWEN_TEMPLATE_WO_SYSTEM
from latentstream.model import MODEL_CLS, DEFAULT_VIDEO_FLEX_WINDOW_SIZE
from latentstream.model.inference import streaming_video_chat
from latentstream.model.inference_latent_mask import create_streaming_window_engine_latent
from latentstream.model.inference_latent import (
    build_latent_forced_start_sample_kwargs,
    build_latent_mcq_sample_kwargs,
    latent_think_budget_sample,
    latent_think_budget_sample_restricted,
)

# ================= Default demo constants (override via CLI) =================

DEFAULT_MODEL_PATH = "./output/experiment/checkpoint-xxx"

DEFAULT_VIDEO_PATH = "./path/to/video.mp4"

# Latent mode now uses dedicated boundary tokens; explicit ``<think>`` is preserved separately.
DEFAULT_LR_START = "<latent_think>"
DEFAULT_LR_END = "</latent_think>"
DEFAULT_NUM_LATENT_STEPS = 4
DEFAULT_MAX_THINK_TOKENS = 20
EXPLICIT_LR_START = "<think>"
EXPLICIT_LR_END = "</think>"

MODE_PRESETS = {
    "latent": {
        "lr_start": DEFAULT_LR_START,
        "lr_end": DEFAULT_LR_END,
        "num_latent_steps": None,
        "force_lr_start_first_token": True,
    },
    "align-eval": {
        "lr_start": DEFAULT_LR_START,
        "lr_end": DEFAULT_LR_END,
        "num_latent_steps": None,
    },
}

# MCQ options for align-eval restricted suffix (dummy set; suffix only runs after think end)
_ALIGN_EVAL_DUMMY_OPTIONS = ["A", "B", "C", "D"]
DEFAULT_SLACK_TIME = 3.0


def split_think_and_response(text: str):
    """Split latent/explicit think block and response tail."""
    if not text:
        return ([], "")
    end_tag = None
    start_tag = None
    if "</latent_think>" in text:
        end_tag = "</latent_think>"
        start_tag = "<latent_think>"
    elif "</latent_think>" in text:
        end_tag = "</latent_think>"
        start_tag = "<latent_think>"
    else:
        return ([], text.strip() if text else "")
    parts = text.split(end_tag)
    think_parts = []
    for block in parts[:-1]:
        block = block.strip()
        if start_tag and block.startswith(start_tag):
            block = block[len(start_tag) :].strip()
        if block:
            think_parts.append(block)
    response = (parts[-1] or "").strip()
    if response.endswith("<|im_end|>"):
        response = response[: -len("<|im_end|>")]
    return (think_parts, response)


def print_decoded_generation(
    decoded: str,
    *,
    num_latent_steps: int,
    indent: str = "  ",
    forced_latent_start: bool = False,
    show_raw: bool = False,
) -> None:
    """Pretty-print one rollout string (think spans + response)."""
    if show_raw:
        print(f"{indent}[raw] {decoded!r}")
    stripped = (decoded or "").strip()
    if stripped in ("<|im_end|>",):
        hint = (
            "forced <latent_think> was injected but generation still ended early"
            if forced_latent_start
            else "model ended immediately or sampling did not open think"
        )
        print(
            f"{indent}[eos] <|im_end|> only — no think/silent in this chunk ({hint})"
        )
        return
    if stripped in ("<silent>", "<silent><|im_end|>"):
        print(f"{indent}[silent] {stripped}")
        return

    think_parts, response = split_think_and_response(decoded)
    if (
        not think_parts
        and EXPLICIT_LR_START in decoded
        and EXPLICIT_LR_END not in decoded
    ):
        print(
            f"{indent}[think] <unclosed explicit think — content may appear under [response]>"
        )
    elif (
        not think_parts
        and DEFAULT_LR_START in decoded
        and DEFAULT_LR_END not in decoded
    ):
        print(
            f"{indent}[think] <unclosed latent think — content may appear under [response]>"
        )
    elif (
        not think_parts
        and ("</latent_think>" in decoded)
    ):
        print(
            f"{indent}[think] <Latent Reasoning for {num_latent_steps} steps...>"
        )
    if think_parts:
        for i, think in enumerate(think_parts, 1):
            print(f"{indent}[think {i}] {think}")
    if response:
        resp = response.strip()
        if resp in ("<silent>",):
            print(f"{indent}[silent] <silent>")
        elif resp in ("<|im_end|>",):
            print(f"{indent}[eos] <|im_end|>")
        else:
            print(f"{indent}[response] {response}")
    if not think_parts and not response:
        print(f"{indent}(empty / raw) {decoded!r}")


def apply_mode_preset(args) -> None:
    preset = MODE_PRESETS[args.mode]
    args.lr_start = preset["lr_start"]
    args.lr_end = preset["lr_end"]
    if preset["num_latent_steps"] is not None:
        args.num_latent_steps = preset["num_latent_steps"]


def effective_force_latent_start(args) -> bool:
    """True when each chunk should open with ``<latent_think>`` (mode preset or CLI)."""
    preset = MODE_PRESETS.get(args.mode, {})
    if preset.get("force_lr_start_first_token"):
        return True
    return bool(getattr(args, "force_latent_think", False))


def build_sampling_config(tok, args, lr_start_id: int, lr_end_id: int):
    """Return (sample_fn, sample_kwargs, generate_extra_kwargs, break_on_answer, slack_time)."""
    force_start = effective_force_latent_start(args)
    silent_bias = float(getattr(args, "silent_bias", 0.0) or 0.0)
    response_bias = float(getattr(args, "response_bias", 0.0) or 0.0)

    if args.mode == "align-eval":
        sample_kwargs, generate_extra_kwargs = build_latent_mcq_sample_kwargs(
            tok,
            think_budget=args.max_think_tokens,
            options=_ALIGN_EVAL_DUMMY_OPTIONS,
            num_latent_steps=args.num_latent_steps,
            lr_start_token_id=lr_start_id,
            lr_end_token_id=lr_end_id,
            force_lr_start_first_token=force_start,
        )
        return (
            latent_think_budget_sample_restricted,
            sample_kwargs,
            generate_extra_kwargs,
            True,
            args.slack_time,
        )

    sample_kwargs, generate_extra_kwargs = build_latent_forced_start_sample_kwargs(
        tok,
        think_budget=args.max_think_tokens,
        num_latent_steps=args.num_latent_steps,
        lr_start_token_id=lr_start_id,
        lr_end_token_id=lr_end_id,
        silent_bias=silent_bias,
        response_bias=response_bias,
    )
    return (
        latent_think_budget_sample,
        sample_kwargs,
        generate_extra_kwargs,
        False,
        None,
    )


def clear_gpu():
    gc.collect()
    torch.cuda.empty_cache()


def verify_latent_boundaries(tokenizer, lr_start: str, lr_end: str, *, debug: bool = False):
    """
    Validate that boundary strings each map to **exactly one** vocabulary id.

    Latent triggering compares the **single** sampled token to ``lr_start_token_id``. If
    ``encode()`` splits the start marker into multiple ids, only the first could
    trigger latent and the rest appear as garbage inside the span.

    Returns:
        ``(lr_start_id, lr_end_id)`` as ints.

    Raises:
        ValueError: If verification fails.
    """
    lines = []
    ids_out = []
    for role, piece in (("lr_start", lr_start), ("lr_end", lr_end)):
        enc = tokenizer.encode(piece, add_special_tokens=False)
        ct = tokenizer.convert_tokens_to_ids(piece)
        if ct is None and len(enc) == 1:
            ct = enc[0]
        if debug:
            dec_back = tokenizer.decode(enc) if enc else ""
            lines.append(
                f"    [{role}] string={piece!r}\n"
                f"      encode(add_special_tokens=False) → len={len(enc)} ids={enc!r}\n"
                f"      decode(ids) → {dec_back!r}\n"
                f"      convert_tokens_to_ids → {ct!r}"
            )
        if len(enc) != 1:
            raise ValueError(
                f"Tokenizer check failed: {role} string {piece!r} encodes to {len(enc)} "
                f"token(s) {enc!r}, need exactly 1 for latent boundary alignment.\n"
                f"  Fix: ensure these are whole added/special tokens in the checkpoint tokenizer."
            )
        tid = int(enc[0])
        unk = tokenizer.unk_token_id
        if unk is not None and tid == unk:
            raise ValueError(
                f"Tokenizer check failed: {role} {piece!r} maps to UNK id={tid}."
            )
        if ct is not None and int(ct) != tid:
            raise ValueError(
                f"Tokenizer check failed: {role} {piece!r}: encode id {tid} != "
                f"convert_tokens_to_ids {int(ct)} (tokenizer inconsistency)."
            )
        ids_out.append(tid)
    if debug:
        print("[verify_latent_boundaries]")
        print("\n".join(lines))
        print(f"    → lr_start_id={ids_out[0]}, lr_end_id={ids_out[1]}")
    return ids_out[0], ids_out[1]


def _resolve_special_token_id(tokenizer, piece: str, role: str) -> int:
    tid = tokenizer.convert_tokens_to_ids(piece)
    # Fast tokenizers sometimes return None for unknown pieces instead of unk_id.
    if tid is None:
        encoded = tokenizer.encode(piece, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(
                f"{role} boundary token {piece!r}: convert_tokens_to_ids returned None and "
                f"encode() is not a single id ({encoded!r}). Use strings that map to one id "
                "(e.g. ``<latent_think>`` / ``</latent_think>`` "
                "for cold-start checkpoints), or pass --lr_start / --lr_end."
            )
        tid = encoded[0]
    unk = tokenizer.unk_token_id
    if unk is not None and tid == unk:
        raise ValueError(
            f"{role} token {piece!r} maps to UNK; add it to the tokenizer vocabulary "
            "or pass a different --lr_start / --lr_end string."
        )
    return int(tid)


def parse_args():
    p = argparse.ArgumentParser(description="Latent streaming inference demo")
    p.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--video_path", type=str, default=DEFAULT_VIDEO_PATH)
    p.add_argument("--model_type", type=str, default="qwen2.5vl", choices=list(MODEL_CLS.keys()))
    p.add_argument("--num_seconds", type=int, default=390)
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--max_new_tokens", type=int, default=30)
    p.add_argument("--num_latent_steps", type=int, default=DEFAULT_NUM_LATENT_STEPS)
    p.add_argument(
        "--max_think_tokens",
        type=int,
        default=DEFAULT_MAX_THINK_TOKENS,
        help="Max tokens before forcing a think closing tag (same role as demo.py).",
    )
    p.add_argument(
        "--mode",
        type=str,
        default="latent",
        choices=list(MODE_PRESETS.keys()),
        help="latent: force <latent_think> + latent KV each chunk (training-aligned); "
        "align-eval: MCQ restricted suffix.",
    )
    p.add_argument(
        "--force_latent_think",
        action="store_true",
        help="Force <latent_think> as first token each chunk (also for align-eval). "
        "Redundant when --mode latent.",
    )
    p.add_argument(
        "--show_raw",
        action="store_true",
        help="Print raw decoded string for each chunk generation.",
    )
    p.add_argument(
        "--lr_start",
        type=str,
        default=DEFAULT_LR_START,
        help="Opening boundary token for latent chain",
    )
    p.add_argument(
        "--lr_end",
        type=str,
        default=DEFAULT_LR_END,
        help="Closing boundary token after latent steps. "
        "If changed, decode printing still uses split_think_and_response for "
        "known think end tags unless you adjust the script.",
    )
    p.add_argument(
        "--attention_mode",
        type=str,
        default="causal",
        choices=("causal", "training_strict"),
        help="causal: FlashAttention KV + CUDA-graph decode (fastest). "
        "training_strict: training-aligned masks; latent K-steps always strict, "
        "decode uses FA2 when mask matches causal.",
    )
    p.add_argument(
        "--video_flex_window_size",
        type=int,
        default=None,
        help="Video KV sliding window (default: model config or DEFAULT_VIDEO_FLEX_WINDOW_SIZE=20). Eviction only; not mask.",
    )
    p.add_argument("--num_generations", type=int, default=1)
    p.add_argument("--max_len", type=int, default=16384)
    p.add_argument("--min_pixels", type=int, default=100352)
    p.add_argument("--max_pixels", type=int, default=150528)
    p.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device for model weights. With CUDA_VISIBLE_DEVICES set, use cuda:0 (remapped).",
    )
    p.add_argument(
        "--verify_only",
        action="store_true",
        help="Load tokenizer only, run boundary checks, print ids, and exit (no model/video).",
    )
    p.add_argument(
        "--skip_verify",
        action="store_true",
        help="Skip tokenizer boundary verification (not recommended).",
    )
    p.add_argument(
        "--debug_tokens",
        action="store_true",
        help="Print per-string encode/decode and ids during verification.",
    )
    p.add_argument(
        "--slack_time",
        type=float,
        default=DEFAULT_SLACK_TIME,
        help="Query slack window (seconds) for --mode align-eval only.",
    )
    p.add_argument(
        "--silent_bias",
        type=float,
        default=2.0,
        help="Additive logit bias on <silent> when the natural pick is "
        "<silent>/<response>. Positive → more silent. Log-space (+1 ≈ e×). "
        "Ignored in --mode align-eval.",
    )
    p.add_argument(
        "--response_bias",
        type=float,
        default=-3.0,
        help="Additive logit bias on <response> when the natural pick is "
        "<silent>/<response>. Negative → less response. Log-space (+1 ≈ e×). "
        "Ignored in --mode align-eval.",
    )
    return p.parse_args()


def _sync_qwen25vl_vocab_from_checkpoint_json(model_path: str, config) -> None:
    """Backward-compat wrapper around the shared helper in
    :mod:`latentstream.model.utils`."""
    from latentstream.model.utils import sync_config_vocab_from_checkpoint

    sync_config_vocab_from_checkpoint(model_path, config)


def run_demo(args):
    apply_mode_preset(args)
    print(f"\n{'='*20} Latent streaming demo {'='*20}")
    force_lr = effective_force_latent_start(args)
    print(
        f"[config] mode={args.mode!r} lr_start={args.lr_start!r} lr_end={args.lr_end!r} "
        f"num_latent_steps={args.num_latent_steps} max_think_tokens={args.max_think_tokens} "
        f"force_lr_start_each_chunk={force_lr}"
    )
    if args.silent_bias != 0.0 or args.response_bias != 0.0:
        print(
            f"[config] silent_bias={args.silent_bias:+.2f} "
            f"response_bias={args.response_bias:+.2f} "
            "(applied only when natural pick is <silent> or <response>)"
        )
    clear_gpu()

    processor = AutoProcessor.from_pretrained(args.model_path, fix_mistral_regex=True)
    tok = processor.tokenizer

    if not args.skip_verify:
        lr_start_id, lr_end_id = verify_latent_boundaries(
            tok, args.lr_start, args.lr_end, debug=args.debug_tokens
        )
        if not args.debug_tokens:
            print(
                "[verify] OK: single-token boundaries — "
                f"lr_start_id={lr_start_id}, lr_end_id={lr_end_id}"
            )
    else:
        lr_start_id = _resolve_special_token_id(tok, args.lr_start, "lr_start")
        lr_end_id = _resolve_special_token_id(tok, args.lr_end, "lr_end")
        print(
            f"[verify] skipped — lr_start_id={lr_start_id}, lr_end_id={lr_end_id}"
        )

    if args.verify_only:
        print("[verify_only] done.")
        return

    vp = processor.video_processor
    vp.min_pixels = args.min_pixels
    vp.max_pixels = args.max_pixels
    vp.size["shortest_edge"] = args.min_pixels
    vp.size["longest_edge"] = args.max_pixels

    model_config = AutoConfig.from_pretrained(args.model_path)
    _sync_qwen25vl_vocab_from_checkpoint_json(args.model_path, model_config)

    model = MODEL_CLS[args.model_type].from_pretrained(
        args.model_path,
        config=model_config,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map=args.device,
    )
    model.config.text_config._attn_implementation = "flash_attention_2_infer"
    from latentstream.model.latent_norm import ensure_latent_norm

    ensure_latent_norm(model, args.model_path)
    model.eval()

    video_token_id = processor.tokenizer.convert_tokens_to_ids(["<|video_pad|>"])[0]
    video_flex_window_size = getattr(
        model.config, "video_flex_window_size", DEFAULT_VIDEO_FLEX_WINDOW_SIZE
    )
    text_config = model.config.text_config if args.model_type == "qwen3vl" else model.config

    if args.video_flex_window_size is not None:
        video_flex_window_size = int(args.video_flex_window_size)

    engine = create_streaming_window_engine_latent(
        model,
        attention_mode=args.attention_mode,
        batch_size=args.num_generations,
        max_len=args.max_len,
        num_hidden_layers=text_config.num_hidden_layers,
        num_key_value_heads=text_config.num_key_value_heads,
        head_dim=text_config.hidden_size // text_config.num_attention_heads,
        vocab_size=text_config.vocab_size,
        pad_token_id=model.generation_config.pad_token_id,
        eos_token_ids=model.generation_config.eos_token_id,
        video_token_id=video_token_id,
        video_flex_window_size=video_flex_window_size,
        hidden_size=text_config.hidden_size,
    )

    sample_fn, sample_kwargs, generate_extra_kwargs, break_on_answer, slack_time = (
        build_sampling_config(tok, args, lr_start_id, lr_end_id)
    )

    # Example queries — replace with your own test questions.
    # Each query has a "content" (question text) and "timestamp" (seconds into the video).
    queries = [
        {
            "content": "What does the man order?",
            "timestamp": 64.0,
        },

        {
            "content": "Why is the owner surprised?",
            "timestamp": 224.0,
        },
    ]

    total_token_count = 0
    start_time = time.time()

    for result in streaming_video_chat(
        engine=engine,
        processor=processor,
        video_path=args.video_path,
        queries=queries,
        video_start=0.0,
        video_end=float(args.num_seconds),
        frames_per_chunk=int(args.fps),
        max_chunks=args.num_seconds,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        max_new_tokens=args.max_new_tokens,
        num_generations=args.num_generations,
        system_prompt=LATENT_SYSTEM_PROMPT,
        chat_template_wo_system=QWEN_TEMPLATE_WO_SYSTEM,
        sample=sample_fn,
        sample_kwargs=sample_kwargs,
        model_type=args.model_type,
        break_on_answer=break_on_answer,
        slack_time=slack_time if slack_time is not None else 3.0,
        generate_extra_kwargs=generate_extra_kwargs,
    ):
        idx = result["chunk_idx"]
        gen_tokens = result["generated_tokens"]
        n_rollouts = len(gen_tokens)

        print(f"\n[Chunk {idx}] has_query={result['has_query']} rollouts={n_rollouts}")
        for g_idx, tokens in enumerate(gen_tokens):
            decoded = processor.batch_decode([tokens])[0]
            if n_rollouts > 1:
                print(f"  --- generation {g_idx} ({tokens.shape[0]} tokens) ---")
            print_decoded_generation(
                decoded,
                num_latent_steps=args.num_latent_steps,
                indent="  " if n_rollouts == 1 else "    ",
                forced_latent_start=force_lr,
                show_raw=args.show_raw,
            )

        total_token_count += sum(t.shape[0] for t in gen_tokens)

    torch.cuda.synchronize()
    latency = time.time() - start_time

    print("\nBenchmark Results:")
    print(f"  Wall time: {latency:.2f}s ({args.num_seconds}s video)")
    print(f"  Total new tokens (reported): {total_token_count}")
    print(f"  Mode: {args.mode} (force_lr_start_each_chunk={force_lr})")
    print(f"  Attention: {args.attention_mode} (video_flex_window={video_flex_window_size})")
    print(f"  Think budget: {args.max_think_tokens} tokens")
    print(f"  num_generations: {args.num_generations}")
    if args.num_latent_steps > 0:
        print(f"  Latent steps after {args.lr_start!r}: {args.num_latent_steps}")
    if latency > 0:
        print(f"  Throughput: {total_token_count / latency:.2f} tokens/s")


if __name__ == "__main__":
    run_demo(parse_args())
