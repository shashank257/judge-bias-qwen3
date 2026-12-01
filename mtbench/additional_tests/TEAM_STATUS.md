# Status note to the team

- Expanded analysis and code: `mtbench/expanded_2026/` in `mtbench-expanded-120` branch.
- Markdown preference significance: exploratory **completed**, including question-cluster p-values and Holm adjustment. **Not a valid independent held-out significance test**: the extension contains only two question IDs not seen in the original sample.
- Format-specific analysis: **completed descriptive decomposition and paired directional test** for A-only/B-only/both markdown relative to plain/plain. **Formal H2 mitigation test not completed**, because neither mitigation outputs nor an agreed H2 specification are included in these data.
- Length-only baseline: **completed an explicitly constructed word-count baseline**, compared to observed judge judgments using matched first-turn trials and question-cluster tests. If the team intended a different length-only baseline, we must use their predictions and rerun the paired test.

Critical: Do not report a trial-level McNemar p-value as the primary significance result because repeated judgments of the same question are strongly dependent.
