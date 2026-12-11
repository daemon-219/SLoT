# SLoT

## Latent Reasoning for Streaming Video Understanding

Official implementation of **SLoT** (Stream of Latent Thoughts), a latent reasoning framework for streaming video understanding. SLoT shifts intermediate reasoning from explicit language tokens to continuous hidden states.

**Key features:**
- **Streaming Latent Reasoning:** Performs *K* recurrent latent reasoning steps per video chunk in continuous space, without token-level decoding.
- **Chunk-Parallel Training:** Reduces multi-chunk training from $\mathcal{O}(NK)$ serial forward passes to $K+2$ steps via a streaming attention mask.
- **Progressive Latent Training:** Gradually increases the number of latent steps from 0 to *K*, stabilizing recurrent optimization without chain-of-thought supervision.

**Backbone:** Qwen2.5-VL (3B / 7B)

## Overview

![Comparison between CoT reasoning and latent reasoning](assets/compare.png)

Comparison between CoT reasoning and latent reasoning for streaming video understanding. Instead of multiple inefficient language decoding steps in token space, latent reasoning performs a few steps in the continuous latent space, achieving an efficient reasoning process for each chunk in the video stream.

![SLoT inference and training overview](assets/SLoT.png)

**(a) For inference**, SLoT manages the model's KV cache with a sliding window, keeping only the most recent video tokens, and treats latent reasoning as compact memory representations for efficient streaming video reasoning and response generation. **(b) For training**, SLoT applies a chunk-parallel forward pass with a streaming attention mask, compressing the infeasible $\mathcal{O}(NK)$ sequential forward pass into $K+2$ forward steps, enabling efficient training for streaming latent reasoning.

### Data Format

Dataset JSONL annotations are converted to chat messages with interleaved video chunks. The latent reasoning format uses dedicated boundary tokens:

```
<latent_think>(<latent>*K)</latent_think> [<response>... or <silent>]
```

- `<latent_think>` / `</latent_think>`: mark the latent reasoning span
- `<latent>`: placeholder tokens for *K* recurrent reasoning steps
- `<response>`: begins text answer
- `<silent>`: marks chunks without user queries

## Datasets

Models are trained on 80K streaming video-QA samples sourced from LLaVA-Video-178K and Tarsier2Recap-585K.

Prepare LLaVA-Video 178K, and the Charades / Kinetics-700 / ActivityNet subsets from Tarsier2.

Three streaming QA datasets are registered in `latentstream/data/__init__.py`:

| Dataset Key | Annotation File |
|---|---|
| `stream_cold_start_20k` | `./datasets/streaming_qa_20k.jsonl` |
| `stream_cold_start_50k` | `./datasets/streaming_qa_50k.jsonl` |
| `stream_cold_start_80k` | `./datasets/streaming_qa_80k.jsonl` |

The three annotation files are packaged in `datasets.tar.gz` (~20 MB) at the repository root. Extract them before training:

```bash
tar -xzf datasets.tar.gz
```

Each dataset config requires a `data_path` pointing to the video files directory. Update the `data_path` field in `latentstream/data/__init__.py` to match your local setup before training.

## Main Results

| Model | OVO-Bench Overall | StreamingBench (Real-Time) |
|---|---|---|
| Qwen2.5-VL-3B (baseline) | 45.2 | 69.6 |
| SLoT-3B | 58.9 | 77.6 |
| SLoT-7B | **64.8** | **80.2** |

SLoT-7B achieves the best overall performance among compared models on both benchmarks, including Gemini 1.5 Pro (63.0 / 75.7) and GPT-4o (59.5 / 73.3).

**Efficiency:** SLoT replaces textual CoT decoding with a fixed number of latent steps, reducing per-chunk reasoning latency to 63 ms (K=2) and 103 ms (K=4), compared to the average 20.2 textual decoding steps required by CoT.

## Dependencies

| Component | Version |
|---|---|
| Python | 3.10 |
| PyTorch | 2.8.0 |
| CUDA | 12.8 |
| Transformers | 4.57.3 |
| DeepSpeed | 0.17.1 |
| FlashAttention | 2.8.3 |
| Liger Kernel | 0.7.0 |
| Triton | 3.4.0 |
| slyme | 0.1.0rc2 |
| deepslyme | 0.0.2rc2 |
| qwen-vl-utils | 0.0.14 |
| flashinfer | 0.6.7 |

Full dependency list: `requirements.txt`.

## Quick Start

### Installation

```bash
# Create environment
conda create -n latentstream python=3.10 -y
conda activate latentstream

# Install ffmpeg (required for video processing)
conda install -c conda-forge "ffmpeg<7" -y

# Install PyTorch (CUDA 12.8)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

# Install remaining dependencies
pip install -r requirements.txt

# FlashAttention 2.8.3 is not pinned in requirements.txt; install a matching wheel
pip install flash-attn==2.8.3 --no-build-isolation

# Set cache directories (adjust paths as needed)
export HF_HOME=/path/to/hf_cache
export HF_HUB_CACHE=/path/to/hf_cache/hub
export TRITON_CACHE_DIR=/tmp/triton_cache_$USER
export TRITON_HOME=/tmp/triton_home_$USER
```

### Training

```bash
# Latent SFT with default config (8 GPUs, stream_cold_start_80k)
bash scripts/sft_latent.sh
```

### Evaluation

```bash
# OVO-Bench
bash scripts/eval/ovo/eval_latent.sh \
  --ckpt ./output/experiment/checkpoint-xxx \
  --model_type qwen2.5vl --ngpu 8

# RTVU (StreamingBench)
bash scripts/eval/rtvu/eval_latent.sh \
  --ckpt ./output/experiment/checkpoint-xxx \
  --model_type qwen2.5vl --ngpu 8

# Quick launcher (edit scripts/eval/eval.sh with your checkpoint paths)
bash scripts/eval/eval.sh
```

Before running evaluation, update the `--video_dir` and `--benchmark_jsonl` paths in each eval script to point to your local benchmark data.

### Inference Demo

```bash
python scripts/demo_latent.py \
  --model_path ./output/experiment/checkpoint-xxx \
  --video_path /path/to/video.mp4
```

![Streaming demo: CoT vs latent reasoning](assets/demo_compare.gif)

## Project Structure

```
assets/
├── compare.png                              # CoT vs latent reasoning comparison
├── SLoT.png                                 # Inference/training overview
├── demo_compare.gif                         # Inline streaming demo
└── demo_compare.mp4                         # Recorded streaming demo (MP4)
latentstream/
├── train.py                                 # Entry point (torchrun)
├── model/
│   ├── __init__.py                          # Model class registry
│   ├── streaming_latent_train_gc_flex.py    # Three-stage training forward
│   ├── streaming_latent_train_gc_flex_opt.py # Optimized training path
│   ├── streaming_latent_layout.py           # Token kind system & visibility
│   ├── streaming_attention.py               # FlexAttention mask builders
│   ├── latent_norm.py                       # Latent hidden-state normalization
│   ├── inference.py                         # Streaming inference engine
│   ├── inference_latent.py                  # Latent inference sampling
│   ├── inference_latent_mask.py             # Latent inference KV engine
│   ├── patch.py                             # Liger kernel + model forward patches
│   └── utils.py                             # Checkpoint vocab size resolution
├── data/
│   ├── __init__.py                          # Dataset registry
│   ├── stream_data_processor.py             # Dataset & chat template processing
│   ├── stream_data_processor_latent.py      # Latent-specific data construction
│   └── rope2d.py                            # MRoPE position encoding
├── trainer/
│   ├── __init__.py                          # Trainer package
│   ├── builder.py                           # Pipeline builder registry
│   ├── scope.py                             # Config scope defaults (Ref bindings)
│   ├── sft.py                               # Shared SFT training nodes
│   ├── sft_latent.py                        # Latent SFT training nodes
│   └── dataloader.py                        # DataLoader construction
└── eval/
    ├── eval_common.py                       # Shared eval utilities
    ├── eval_latent_common.py                # Shared latent eval engine
    ├── ovo_bench/
    │   ├── eval_ovo_latent.py               # OVO-Bench latent evaluation
    │   └── transfer_annotation_format.py    # OVO-Bench annotation conversion
    └── rtvu/
        ├── eval_rtvu_latent.py              # RTVU latent evaluation
        └── transfer_annotation_format.py    # RTVU annotation conversion
scripts/
├── sft_latent.sh                            # Training launcher
├── zero3.json                               # DeepSpeed ZeRO-3 config
├── demo_latent.py                           # Inference demo
└── eval/
    ├── eval.sh                              # Quick eval launcher
    ├── ovo/eval_latent.sh                   # OVO-Bench eval script
    └── rtvu/eval_latent.sh                  # StreamingBench eval script
```

## License
SLoT is released under the [Apache License 2.0](LICENSE).

## Acknowledgement

We would like to thank the following open-source projects for their valuable contributions:

- [ThinkStream](https://github.com/CASIA-IVA-Lab/ThinkStream)
- [Qwen-VL](https://github.com/QwenLM/Qwen3-VL)
- [FlashAttention](https://github.com/Dao-AILab/flash-attention)
- [FlexAttention](https://pytorch.org/blog/flexattention/)
- [Liger Kernel](https://github.com/linkedin/Liger-Kernel)


## Citation

If you find this work useful, please cite:

```bibtex
@article{slot2026,
  title={SLoT: Latent Reasoning for Streaming Video Understanding},
  author={},
  journal={arXiv preprint},
  year={2026}
}
```
