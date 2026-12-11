import sys
import contextlib
from pathlib import Path

_EVAL_DIR = Path(__file__).resolve().parent
_WORKSPACE_ROOT = _EVAL_DIR.parent
_PROJECT_ROOT = _WORKSPACE_ROOT.parent

for _p in (str(_PROJECT_ROOT), str(_WORKSPACE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gc
import json
import os
import random
import multiprocessing as mp
import numpy as np
import torch
import torch.distributed as dist
import tqdm
from torch.utils.data import Dataset, Sampler
from latentstream.data.stream_data_processor import (
    FRAMES_PER_CHUNK,
    DEFAULT_MAX_CHUNKS,
    DEFAULT_INFERENCE_MIN_PIXELS,
    DEFAULT_INFERENCE_MAX_PIXELS,
    preload_video,
    _resolve_vit_patch_size,
)

# --- Constants ---------------------------------------------------------------

MAX_NEW_TOKENS = 30
MIN_PIXELS = DEFAULT_INFERENCE_MIN_PIXELS
MAX_PIXELS = DEFAULT_INFERENCE_MAX_PIXELS

# --- Safe Video Loading ------------------------------------------------------

_PRELOAD_FAILED = "PRELOAD_FAILED"
_PRELOAD_TIMEOUT = 120


def _preload_worker(video_path, kwargs, result_path):
    """Run preload_video in a child process; save result to a temp file.

    Each child re-initialises ``qwen_vl_utils.vision_process`` (its
    ``@lru_cache(1)`` on ``get_video_reader_backend`` is per-process), which
    would emit ``qwen-vl-utils using torchcodec to read video.`` to stderr on
    every video. Redirect this child's stderr to /dev/null --- the parent already
    surfaces failures via exitcode / missing result_path.
    """
    with open(os.devnull, "w") as _null:
        sys.stderr = _null
        try:
            result = preload_video(video_path, **kwargs)
            torch.save(result, result_path)
        except Exception:
            pass


def safe_preload_video(video_path, timeout=_PRELOAD_TIMEOUT, **kwargs):
    """Run preload_video in a subprocess. Returns result dict or None on failure/timeout/OOM."""
    import tempfile
    fd, result_path = tempfile.mkstemp(suffix=".pt")
    os.close(fd)
    try:
        p = mp.Process(target=_preload_worker, args=(video_path, kwargs, result_path))
        p.start()
        p.join(timeout)
        if p.is_alive():
            p.kill()
            p.join()
            print(f"Warning: preload_video timed out ({timeout}s) for {video_path}")
            return None
        if p.exitcode != 0:
            print(f"Warning: preload_video crashed (exit={p.exitcode}) for {video_path}")
            return None
        if os.path.getsize(result_path) == 0:
            return None
        return torch.load(result_path, weights_only=False)
    except Exception:
        return None
    finally:
        try:
            os.remove(result_path)
        except OSError:
            pass


# --- Utility Classes ----------------------------------------------------------


class TeeWriter:
    """Write to multiple streams simultaneously."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


class NoPadDistributedSampler(Sampler):
    """Round-robin sampler that does NOT pad/duplicate samples for even division.
    Each rank gets indices[rank::world_size], so ranks may have different lengths."""

    def __init__(self, dataset: Dataset, num_replicas: int, rank: int):
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        return (
            len(self.dataset) - self.rank + self.num_replicas - 1
        ) // self.num_replicas


class MCQDataset(Dataset):
    """Generic MCQ dataset that loads JSONL files.

    When *processor* and *model_type* are provided the dataset pre-loads
    video frames in ``__getitem__`` so that DataLoader ``num_workers`` can
    parallelise the heavy video I/O.
    """

    def __init__(
        self,
        path,
        sample=None,
        sample_seed: int = 42,
        *,
        video_dir: str | None = None,
        processor=None,
        model_type: str = "",
        frames_per_chunk: int = FRAMES_PER_CHUNK,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        min_pixels: int = MIN_PIXELS,
        max_pixels: int = MAX_PIXELS,
        slack_time: float = 0.0,
    ):
        lines = open(path).readlines()
        if sample is not None:
            random.seed(sample_seed)
            lines = random.sample(lines, sample)

        self.datums = [
            json.loads(line) for line in tqdm.tqdm(lines, desc="Loading data")
        ]
        if self.datums and isinstance(self.datums[0], str):
            self.datums = [
                json.loads(d) for d in tqdm.tqdm(self.datums, desc="Loading data (x2)")
            ]

        self.data_dir = video_dir if video_dir is not None else os.path.dirname(path)

        self._do_preload = processor is not None and model_type
        self._model_type = model_type
        self._frames_per_chunk = frames_per_chunk
        self._max_chunks = max_chunks
        self._min_pixels = min_pixels
        self._max_pixels = max_pixels
        self._slack_time = slack_time
        self._vit_patch_size = (
            _resolve_vit_patch_size(processor) if processor is not None else None
        )
        self._skip_indices: set = set()

    def set_skip_indices(self, indices):
        """Set indices to skip video preloading (already completed in checkpoint)."""
        self._skip_indices = set(indices)

    def __len__(self):
        return len(self.datums)

    def __getitem__(self, i):
        datum = self.datums[i]
        if not self._do_preload or i in self._skip_indices:
            return i, datum, None

        video_path = os.path.join(self.data_dir, datum["video"])
        try:
            video_end = datum.get("video_end", None)
            if video_end is None:
                raise ValueError(f"video_end is None for datum {datum}")
            original_video_end = video_end
            if self._slack_time > 0:
                original_video_end = video_end
                video_end = video_end + self._slack_time

            preloaded = safe_preload_video(
                video_path,
                video_start=datum.get("video_start", 0.0),
                video_end=video_end,
                frames_per_chunk=self._frames_per_chunk,
                max_chunks=self._max_chunks,
                min_pixels=self._min_pixels,
                max_pixels=self._max_pixels,
                vit_patch_size=self._vit_patch_size,
                model_type=self._model_type,
            )
            if preloaded is None:
                return i, datum, _PRELOAD_FAILED
            if original_video_end is not None:
                preloaded["original_video_end"] = original_video_end
        except Exception:
            return i, datum, _PRELOAD_FAILED
        return i, datum, preloaded


# --- Setup Helpers ------------------------------------------------------------


def setup_distributed():
    """Initialize distributed process group. Returns (local_rank, rank, world_size)."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return local_rank, rank, world_size


def cleanup_distributed(world_size):
    if world_size > 1:
        dist.destroy_process_group()


def _sync_qwen25vl_vocab_from_checkpoint_json(model_path: str, config) -> None:
    """Backward-compat wrapper around :func:`sync_config_vocab_from_checkpoint`.

    Delegates to the shared helper which reads the actual embedding shape from
    the checkpoint files (falling back to the ``max(top, inner)`` config.json
    heuristic when safetensors/bin probing fails).
    """
    from latentstream.model.utils import sync_config_vocab_from_checkpoint

    sync_config_vocab_from_checkpoint(model_path, config)


# --- Results I/O --------------------------------------------------------------


def build_results(datums, predictions, options):
    """Merge all original datum fields with the predicted response."""
    return [
        {**datum, "response": options[pred_idx]}
        for datum, pred_idx in zip(datums, predictions)
    ]


def save_results(results, save_json_path, evaluate_fn):
    """Persist full results to JSON and write evaluation summary to both stdout and a .txt file."""
    os.makedirs(os.path.dirname(save_json_path), exist_ok=True)
    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    save_txt_path = save_json_path.replace(".json", ".txt")
    with open(save_txt_path, "w", encoding="utf-8") as f:
        tee = TeeWriter(sys.stdout, f)
        with contextlib.redirect_stdout(tee):
            evaluate_fn(results)