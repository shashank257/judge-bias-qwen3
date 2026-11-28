#!/usr/bin/env bash
# Crash-proof supervisor for the full study (one model at a time, smallest first).
# - resumes from the logs (runner skips finished requests); safe to kill and re-run at any time
# - watchdog restarts vLLM if it dies or stops answering /health
# - OOM at startup or during the run -> max-num-seqs halved (persisted in ~/fs/state/<size>.seqs)
# - started by tmux session "fs"; @reboot crontab entry re-launches it
exec 9>~/fs/super.lock; flock -n 9 || { echo "supervisor already running"; exit 0; }
cd ~/fs; mkdir -p state; LOG=~/fs/run.log
say() { echo "[$(date '+%F %T')] $*" >> $LOG; }
tmux has-session -t dl 2>/dev/null || tmux new -d -s dl "bash ~/dsc261/dl_all.sh"

# size | model dir | served name | precision args | gpu util | start seqs | max batched tokens | blocks
SIZES='0.6B|m06|Qwen/Qwen3-0.6B|--dtype bfloat16|0.90|64|2048|main-nothink,main-think,sampling_check
1.7B|m17|Qwen/Qwen3-1.7B|--dtype bfloat16|0.90|32|2048|main-nothink,main-think,sampling_check,prompt_check
4B-awq|m4awq|Qwen/Qwen3-4B-AWQ|--quantization awq_marlin --dtype float16|0.92|16|1024|main-nothink,main-think,sampling_check
8B-awq|awq|Qwen/Qwen3-8B-AWQ|--quantization awq_marlin --dtype float16 --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8]}'|0.97|2|512|main-nothink,main-think,sampling_check,prompt_check'

start_server() {  # -> 0 when healthy, 1 on failure (OOM handled by caller)
  tmux kill-session -t srv 2>/dev/null
  # a crashed/killed engine keeps its GPU memory for a while: wait until no process holds it (max 2 min)
  for _ in $(seq 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 2; done
  local seqs; seqs=$(cat state/$size.seqs); [ -f state/$size.util ] && util=$(cat state/$size.util)
  say "vLLM start $size seqs=$seqs util=$util mnbt=$mnbt"
  cat > state/serve_$size.sh <<S
exec ~/dsc261/srv/bin/vllm serve ~/dsc261/$dir --served-model-name $served $prec \\
  --max-model-len 8704 --gpu-memory-utilization $util --max-num-seqs $seqs --max-num-batched-tokens $mnbt \\
  --enable-prefix-caching --generation-config vllm --seed 261 --port 8000 --disable-log-requests > ~/fs/vllm_$size.log 2>&1
S
  tmux new -d -s srv "bash ~/fs/state/serve_$size.sh"
  for _ in $(seq 120); do
    curl -sf localhost:8000/health >/dev/null && return 0
    tmux has-session -t srv 2>/dev/null || break; sleep 5
  done
  return 1
}
oom_step() {
  if grep -q "out of memory\|OutOfMemory" ~/fs/vllm_$size.log; then
    local s; s=$(cat state/$size.seqs); [ "$s" -gt 1 ] && echo $((s / 2)) > state/$size.seqs; echo $s > state/$size.ceil
    # restarts reuse the compile cache, profile less activation memory and hand more to the KV cache, which can
    # leave no headroom for warm-up: lower the memory share too (persisted, floor 0.85)
    local u; u=$(cat state/$size.util 2>/dev/null || echo $util)
    u=$(python3 -c "print(max(0.85, round($u - 0.02, 2)))"); echo $u > state/$size.util
    say "OOM on $size -> max-num-seqs $s -> $(cat state/$size.seqs), gpu util -> $u"
  fi
}
ensure_server() { local n=0; until start_server; do oom_step; n=$((n+1)); [ $n -ge 6 ] && { say "vLLM $size failed 6x, waiting 10 min"; sleep 600; n=0; }; done; }

while IFS="|" read -r size dir served prec util seqs mnbt blocks <&3; do
  grep -q "SIZE_DONE $size" $LOG 2>/dev/null && continue
  [ -f state/$size.seqs ] || echo $seqs > state/$size.seqs
  until [ -f ~/dsc261/$dir/DONE ]; do sleep 30; done
  ensure_server
  ~/dsc261/srv/bin/python - "$size" "$served" "$prec" "$util" "$(cat state/$size.seqs)" "$mnbt" <<'PY'
import json, os, subprocess, sys, vllm
p = os.path.expanduser("~/fs/run_info.json"); info = json.load(open(p)) if os.path.exists(p) else {}
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
info.update({"host": "local GPU workstation", "gpu": gpu, "vllm": vllm.__version__, "seed": 261,
             "max_model_len": 8704, "prefix_caching": True})
size, served, prec, util, seqs, mnbt = sys.argv[1:]
info.setdefault("configs", {})[size] = {"served_model": served, "precision_args": prec, "gpu_memory_utilization": float(util),
                                        "max_num_seqs_at_start": int(seqs), "max_num_batched_tokens": int(mnbt)}
json.dump(info, open(p, "w"), indent=1)
PY
  # watchdog: restart vLLM if it dies or /health fails 3 checks in a row.
  # autotune (every 10 min, at most one change per 20 min):
  #   two windows in a row with peak KV < 60%, no preemptions, requests waiting -> max-num-seqs +16, but always
  #   below any value that was cut before (state/<size>.ceil: no up/down oscillation);
  #   > 300 preemptions in 10 min -> max-num-seqs x 3/4 (min 2) and remember the old value as the ceiling.
  case $size in 0.6B) cap=128;; 1.7B) cap=96;; 4B-awq) cap=48;; *) cap=4;; esac
  ( fails=0; p0=0; kvmax=0; calm=0; t0=$(date +%s); last=$t0
    while sleep 30; do
      if curl -sf -m 10 localhost:8000/health >/dev/null; then fails=0; else fails=$((fails+1)); fi
      if [ $fails -ge 3 ]; then say "watchdog: vLLM $size down"; oom_step; ensure_server
        fails=0; p0=0; kvmax=0; t0=$(date +%s); last=$t0; continue; fi
      m=$(curl -s -m 10 localhost:8000/metrics)
      kv=$(echo "$m" | awk '/^vllm:gpu_cache_usage_perc/{print int($2*100)}'); kv=${kv:-0}
      [ $kv -gt $kvmax ] && kvmax=$kv
      now=$(date +%s); [ $((now - t0)) -lt 600 ] && continue
      p=$(echo "$m" | awk '/^vllm:num_preemptions_total/{print int($2)}'); p=${p:-0}
      w=$(echo "$m" | awk '/^vllm:num_requests_waiting/{print int($2)}'); w=${w:-0}
      dp=$((p - p0)); [ $dp -lt 0 ] && dp=$p
      s=$(cat state/$size.seqs); n=$s
      ceil=$(cat state/$size.ceil 2>/dev/null || echo $((cap + 1)))
      if [ $dp -eq 0 ] && [ $kvmax -lt 60 ] && [ $w -gt 0 ]; then calm=$((calm + 1)); else calm=0; fi
      if [ $dp -gt 300 ]; then n=$((s * 3 / 4)); [ $n -lt 2 ] && n=2; echo $s > state/$size.ceil
      elif [ $calm -ge 2 ]; then n=$((s + 16)); [ $n -gt $cap ] && n=$cap; [ $n -ge $ceil ] && n=$((ceil - 1)); [ $n -lt $s ] && n=$s; fi
      if [ $n -ne $s ] && [ $((now - last)) -ge 1200 ]; then
        say "autotune $size: max-num-seqs $s -> $n (preemptions/10min=$dp, peak KV=$kvmax%, waiting=$w)"
        echo $n > state/$size.seqs; ensure_server; last=$(date +%s); p=0; calm=0
      fi
      p0=$p; kvmax=0; t0=$now
    done ) & WD=$!
  say "START $size blocks=$blocks"
  until ~/dsc261/.venv/bin/python scripts/run_full_remote.py --url http://localhost:8000/v1 --size $size \
        --model $served --blocks $blocks --workers 160 >> $LOG 2>&1; do
    say "runner $size exited with open requests, re-running in 30 s"; sleep 30
  done
  kill $WD; tmux kill-session -t srv 2>/dev/null
  say "SIZE_DONE $size"
done 3<<<"$SIZES"
say "ALL DONE"
