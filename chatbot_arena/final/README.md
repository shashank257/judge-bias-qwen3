# Chatbot Arena: final study

Full study of position and format bias in Qwen3 judges on Chatbot Arena: 1,000-pair position pool and 1,000-pair
format pool, Qwen3 0.6B/1.7B (BF16) and 4B/8B (AWQ int4), thinking off and on.

| File | What it is |
|---|---|
| [`DSC261_G3_ChatbotArena_Final.pdf`](DSC261_G3_ChatbotArena_Final.pdf) | Final results (tables, figures, hypotheses, caveats) |
| [`REPORT.md`](REPORT.md) | The same results as markdown, for merging into the group report |
| [`reproduce.sh`](reproduce.sh) | Rebuilds every number, table and figure on CPU from the saved decisions |
| `results/decisions.parquet` | All 120,536 judge decisions (verdicts, token counts; no conversation or model text) |
| `results/*.csv`, `stats.json`, `fig_*.pdf` | Result tables, statistical model output, figures |
| `inference/` | Full-study runner and the vLLM serve / supervise / run scripts used for inference |

## Reproduce the results (CPU, ~2 min)
```bash
cd chatbot_arena
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
bash final/reproduce.sh          # checks the regenerated tables against final/results/
```

## Re-run inference (NVIDIA GPU, vLLM 0.8.5)
1. Restore the gated Arena-2023 text (accept the dataset terms first):
   `HF_TOKEN=... python scripts/restore_arena2023_text.py`
2. Serve a judge, e.g. `vllm serve Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --dtype bfloat16 --seed 261 --enable-prefix-caching`
   (4B/8B: `Qwen/Qwen3-4B-AWQ@74d4bd2`, `Qwen/Qwen3-8B-AWQ@4da05a8` with `--quantization awq`).
3. Run all blocks for that size: `python scripts/run_full_remote.py --url http://localhost:8000/v1 --size 1.7B --blocks main-nothink,main-think,sampling_check,prompt_check`
   (resumable; `inference/fs_super.sh` shows the supervised, crash-proof setup we used).

Request ids come from `src/dsc261/manifest.py`; judge prompt, sampling and thinking budget from `src/dsc261/judge.py`
(see `docs/evaluation_contract.md`). The raw judge logs are not published because they contain gated Arena-2023 text.
