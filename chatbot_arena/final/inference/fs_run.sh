#!/usr/bin/env bash
# Full study orchestrator (FULL_STUDY_BRIEF.md order). Resumable: re-run it and finished requests are skipped.
cd ~/fs
LOG=~/fs/run.log
wait_dl() { until grep -q "DL_DONE $1" ~/dsc261/dl_small.log 2>/dev/null; do
  grep -q "DL_SHA_FAIL $1" ~/dsc261/dl_small.log && { echo "sha fail $1" >> $LOG; exit 1; }; sleep 30; done; }
stage() {  # size dir seqs workers blocks
  local size=$1 dir=$2 seqs=$3 workers=$4 blocks=$5
  wait_dl "Qwen/Qwen3-$size"
  tmux kill-session -t srv 2>/dev/null; sleep 5
  tmux new -d -s srv "bash ~/dsc261/fs_serve.sh ~/dsc261/$dir Qwen/Qwen3-$size $seqs > ~/fs/vllm_$size.log 2>&1"
  until curl -sf localhost:8000/v1/models | grep -q "Qwen3-$size"; do sleep 5; done
  echo "[$(date +%F' '%T)] START $size $blocks (seqs=$seqs workers=$workers)" >> $LOG
  for pass in 1 2 3; do
    ~/dsc261/.venv/bin/python scripts/run_full_remote.py --url http://localhost:8000/v1 --size $size \
      --blocks $blocks --workers $workers >> $LOG 2>&1 && break
    echo "[$(date +%T)] pass $pass exited nonzero, retrying" >> $LOG; sleep 30
  done
}
~/dsc261/srv/bin/python - > ~/fs/run_info.json <<'PY'
import json, os, subprocess, vllm, sys; sys.path.insert(0, "src"); from dsc261 import judge as J
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
print(json.dumps({"host": "local GPU workstation", "gpu": gpu, "vllm": vllm.__version__, "dtype": "bfloat16",
  "models": {s: J.MODEL_REVISIONS[s] for s in ("0.6B", "1.7B")}, "seed": 261,
  "serve_args": open(os.path.expanduser("~/dsc261/fs_serve.sh")).read().split("exec ", 1)[1]}, indent=1))
PY
stage 0.6B m06 32 48 main-nothink,main-think
stage 1.7B m17 16 24 main-nothink,main-think
stage 0.6B m06 32 48 sampling_check
stage 1.7B m17 16 24 sampling_check,prompt_check
tmux kill-session -t srv
echo "[$(date +%F' '%T)] ALL DONE" >> $LOG
