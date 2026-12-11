# rtvu
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/eval/rtvu/eval_latent.sh \
  --ckpt ./path/to/model \
  --model_type qwen2.5vl --ngpu 8 \
  --attention_mode causal
# ovo
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/eval/ovo/eval_latent.sh \
  --ckpt ./path/to/model \
  --model_type qwen2.5vl --ngpu 8 \
  --attention_mode causal