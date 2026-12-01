# DSC 261 — Additional statistical tests (post hoc analysis)

This folder contains reproducible post-processing for 6,940 valid Qwen3 judgments (120 comparison pairs with at least one judgment, **25 distinct question IDs**). It does not run an LLM or need GPU credit.

## What is completed

1. **Markdown preference, descriptive and exploratory significance:** For conditions with exactly one candidate bolded, estimate the proportion of verdicts favoring that candidate. Compute question-clustered bootstrap intervals and two-sided question-cluster sign-flip sensitivity p-values; Holm-correct six model-configuration tests within each reported cohort. Files: `results/markdown_preference_tests.csv`.
2. **Format-specific analysis:** Measure verdict flips from the same pair/order plain/plain replicate-0 reference under A-only bold, B-only bold, and both-bold conditions. Compute question-clustered intervals; paired A-only vs B-only contrasts use the exact same pair/order and question-cluster sign-flip sensitivity test with Holm correction. Files: `results/format_specific_flip_rates.csv`, `results/paired_format_direction_tests.csv`.
3. **Constructed length-only comparison:** A transparent baseline that always chooses the answer with **more whitespace-delimited words in the unformatted answer text**, irrespective of order or formatting. It is not necessarily the team's previously specified length-only baseline. Two equal-word-length pairs (120 judgment records) are excluded to avoid invented tiebreaking. Test judge vs length-only human agreement on matching *first-turn* judgment IDs. Report paired McNemar exact p-values for reference only; these assume independent trials and are **not valid inferential tests when 10 calls share a pair**. The primary p-values are question-cluster sign-flip sensitivity tests, corrected across six configurations, with question-cluster bootstrap CIs. Files: `results/length_only_predictions.csv`, `results/length_baseline_paired_tests.csv`.

## Major limitations

- **Not a genuinely held-out question test:** The original first-turn sample covered 23 question IDs, and the later extension covered 15, with **only 2 new question IDs (89 and 112)**. We report original vs extension separately but do **not** call the extension a question-disjoint holdout. The question-novel-only analysis is severely underpowered. See `results/coverage.json`.
- **H2 naming conflict:** The course proposal labels H2 as a *mitigation* reducing format bias while maintaining human agreement. The team's midterm document labels a logistic interaction with thinking/size as H2. Our format-direction analysis is useful exploratory evidence, but it is **not evidence of a mitigation**, nor does it substitute for the team's exact H2 model unless that hypothesis and specification are confirmed.
- Cluster sign-flip p-values assume symmetry/exchangeability of question-level centered effects. They are **exploratory sensitivity tests**, not design-based randomization inference. All p-values should be considered exploratory; selecting hypotheses after reviewing data undermines confirmatory significance claims. Bootstrap CIs and permutation p-values can disagree.
- Baseline accuracy contrasts are across multiple highly correlated repeated calls per pair; question clustering attempts to capture this dependence. Different inference backends and model checkpoints confound causal mode comparisons. Invalid responses stay excluded.
- The report uses **first-turn** records for primary format-specific and baseline analysis. Second-turn records are not mixed in.

## Reproduction

Python packages: pandas, numpy, scipy.

```bash
python construct_length_baseline.py \
  --judgments all_valid_judgments.csv \
  --original-pairs mtbench_pilot_100.csv \
  --extension-pairs overnight_pairs.csv \
  --output results/length_only_predictions.csv

python run_tests.py \
  --judgments all_valid_judgments.csv \
  --baseline results/length_only_predictions.csv \
  --out results
```

The package contains copies of required input CSVs to permit direct reproducibility. The input files are derived from human-judged MT-Bench comparisons; review their source and license before redistributing beyond the team repository.

## Interpretation snapshot

- In the extension's first-turn markdown preference analysis (13 question IDs), **none of six Holm-adjusted question-cluster sign-flip tests** reaches 0.05.
- The format-specific flip rate varies considerably by configuration; it is not a uniformly small effect. The paired A-only versus B-only flip-rate difference does not reach Holm-adjusted 0.05 in the first-turn extension.
- For the constructed length baseline, 4B Thinking ON shows approximately **+8.86 percentage points** higher raw paired first-turn human agreement, with a question-cluster bootstrap 95% interval approximately **+0.67 to +18.41 points**; **question-cluster sign-flip p ≈ 0.075, Holm-adjusted p ≈ 0.453**. The trial-level McNemar p-value is tiny but is pseudoreplicated and must **not** be used as primary evidence.

See `results/` for exact values and denominators.
