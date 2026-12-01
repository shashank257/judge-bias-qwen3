# Expanded Qwen3 MT-Bench judge-bias study (November 2026)

This folder adds results from the 19-pair full run and the overnight expansion to the pre-existing 31-pair study in the repository. It does **not** replace the original study files.

## Included files

- `analyze_expanded.py`: analysis script used to produce the expanded tables and figures.
- `full19_results.jsonl`: raw 19-pair run attempt records (1,138 valid, 2 invalid).
- `overnight_results.jsonl`: raw overnight attempt records (3,946 valid, 23 invalid).
- `overnight_pairs.csv`: selected answer comparisons used for the overnight run.
- `analysis/`: derived judgments, coverage audit, pair-level and aggregate metrics, figures.
- `DSC261_Final_Report_Expanded_120Pairs.pdf`: report snapshot.

## Key accounting

Across the existing 31-pair source data and these new runs, the expanded report analyzes 6,940 valid judgments for six Qwen3 configurations (0.6B, 1.7B, and 4B, thinking ON/OFF); Qwen3-8B is outside this expanded analysis. There are 120 distinct compared answer pairs with at least one successful evaluation, NOT 120 distinct conversation prompts. The audited coverage is 25 unique MT-Bench question IDs; comparisons are not independent when they reuse a question. Among the pairs with results, 116 are first-turn comparisons and 4 second-turn comparisons. The main metrics use first-turn results. Overnight evaluations were stopped before all 7,200 planned calls completed.

## Reproducibility and limitations

The **original 31-pair raw runs are stored elsewhere in the team's repository** and are not duplicated in this package. The script may require the original local dataset/log paths to reproduce the entire combined analysis from scratch; inspect its input parameters before running. Do not conflate distinct question IDs, distinct answer pairs, and repeated randomized judgments. Treat different backends, checkpoints, and decoding settings as observational comparisons, not controlled effects of thinking mode. Preserve invalid attempts.

The CSV tables and report are derived artifacts, not additional independent data.
