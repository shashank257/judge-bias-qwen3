#!/usr/bin/env bash
# usage: fs_serve.sh <model dir> <served name> <max-num-seqs>   (BF16, pinned revision already on disk)
cd ~/dsc261
exec srv/bin/vllm serve "$1" --served-model-name "$2" --dtype bfloat16 \
  --max-model-len 8704 --gpu-memory-utilization 0.95 --max-num-seqs "$3" --max-num-batched-tokens 2048 \
  --enable-prefix-caching --generation-config vllm --seed 261 --port 8000 --disable-log-requests
