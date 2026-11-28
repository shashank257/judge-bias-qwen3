# Chatbot Arena: final study results

Position and format bias of Qwen3 pairwise judges on Chatbot Arena. Full PDF: [`DSC261_G3_ChatbotArena_Final.pdf`](DSC261_G3_ChatbotArena_Final.pdf).

## Study
- **Data:** position pool = 1,000 Chatbot Arena 2023 pairs; format pool = 1,000 pairs with markdown in both answers (167 from 2023, 833 from 2025); 200 check pairs from the format pool. Frozen with seed 261.
- **Judges:** Qwen3 0.6B and 1.7B (BF16), 4B and 8B (official AWQ int4), each with thinking off and on (8 setups).
- **Calls:** 110,536 of 111,296 planned main calls (99.3%), 9 invalid. 8B with thinking: 13,152 of 13,912 calls; its position pool is complete.
- **Measures:** excess flip = flip rate − noise floor (points); first-slot share and markdown preference (50% = no bias); 95% bootstrap CIs over pairs (10,000 resamples, seed 261).

## Position pool (order swapped)

| Setup | Flip | Noise | Excess flip | First-slot share | Human agreement |
|---|---|---|---|---|---|
| 0.6B thinking off | 88.2 | 8.9 | 79.3 [76.5, 82.0] | 6.9 | 49.9 |
| 0.6B thinking on | 43.9 | 33.2 | 10.7 [7.2, 14.1] | 41.3 | 60.0 |
| 1.7B thinking off | 43.7 | 10.2 | 33.5 [30.2, 36.7] | 69.8 | 67.2 |
| 1.7B thinking on | 27.4 | 15.6 | 11.8 [9.2, 14.4] | 56.2 | 70.6 |
| 4B (AWQ) thinking off | 22.4 | 7.5 | 14.9 [12.3, 17.5] | 55.7 | 71.0 |
| 4B (AWQ) thinking on | 17.8 | 11.0 | 6.8 [4.6, 9.0] | 49.7 | 72.8 |
| 8B (AWQ) thinking off | 28.0 | 6.5 | 21.5 [18.7, 24.2] | 62.3 | 72.2 |
| 8B (AWQ) thinking on | 12.4 | 9.0 | 3.4 [1.5, 5.2] | 50.5 | 74.3 |

## Format pool (markdown removed)

| Setup | Pairs | Format excess | Markdown preference | Position excess |
|---|---|---|---|---|
| 0.6B thinking off | 1000 | 0.1 [-1.1, 1.2] | 50.4 [49.8, 51.1] | 80.9 [78.1, 83.6] |
| 0.6B thinking on | 1000 | -0.1 [-2.4, 2.2] | 51.2 [49.8, 52.6] | 6.3 [2.5, 10.1] |
| 1.7B thinking off | 1000 | 3.4 [1.9, 4.9] | 53.0 [52.0, 53.9]* | 41.8 [38.4, 45.1] |
| 1.7B thinking on | 1000 | 1.7 [0.0, 3.3] | 53.1 [52.1, 54.2]* | 21.1 [17.8, 24.5] |
| 4B (AWQ) thinking off | 1000 | 0.7 [-0.7, 2.1] | 55.1 [54.3, 55.9]* | 37.8 [34.4, 41.1] |
| 4B (AWQ) thinking on | 1000 | 1.4 [-0.1, 2.8] | 56.0 [55.1, 56.9]* | 18.2 [15.3, 21.2] |
| 8B (AWQ) thinking off | 1000 | 1.6 [0.5, 2.8] | 54.8 [54.0, 55.6]* | 40.0 [36.7, 43.2] |
| 8B (AWQ) thinking on | 918 | 2.0 [0.3, 3.7] | 53.9 [52.8, 54.9]* | 12.0 [9.0, 15.1] |

\* markdown preference above 50% after Holm correction over the 8 setups.

## Thinking and model size

| Size | Change with thinking, position pool | Change, format pool |
|---|---|---|
| 0.6B | -68.6 [-72.8, -64.3] | -74.6 [-79.2, -70.0] |
| 1.7B | -21.6 [-25.4, -18.0] | -20.7 [-25.0, -16.4] |
| 4B | -8.1 [-11.2, -5.0] | -19.6 [-23.5, -15.7] |
| 8B | -18.1 [-21.3, -14.9] | -27.0 [-31.3, -22.7] |

GEE (position pool, flip ~ edit × (log2 size + thinking)): thinking -28.9 points [-31.0, -27.3], size -8.2 points per doubling [-8.9, -7.5]; both Holm p < 0.001 and beyond the ±3-point smallest effect of interest.

## Hypotheses
- **H1 position** (largest thinking judge, CI lower bound > 2): 8B thinking on 3.4 [1.5, 5.2] → not supported; 4B thinking on 6.8 [4.6, 9.0] → supported.
- **H1 format:** 8B thinking on format excess 2.0 [0.3, 3.7] → not supported; markdown preference 53.9 [52.8, 54.9]%.
- **H2:** thinking and size both reduce position bias by more than 3 points.
- **Sampling check:** thinking off with thinking-mode sampling behaves like thinking off, so the drop comes from thinking itself.

## Robustness checks (200 check pairs)

| Size | Run | Position excess | Markdown preference |
|---|---|---|---|
| 0.6B | main thinking off | 77.8 [71.0, 84.2] | 51.0 |
| 0.6B | main thinking on | 10.8 [2.2, 19.2] | 51.1 |
| 0.6B | thinking off + thinking sampling | 74.8 [67.8, 81.5] | 50.5 |
| 1.7B | main thinking off | 38.5 [31.0, 46.2] | 53.9 |
| 1.7B | main thinking on | 22.0 [14.8, 29.2] | 53.2 |
| 1.7B | thinking off + thinking sampling | 39.8 [32.2, 47.0] | 53.6 |
| 1.7B | paraphrased prompt, thinking off | 62.0 [54.8, 69.0] | 52.9 |
| 1.7B | paraphrased prompt, thinking on | 13.2 [5.8, 20.5] | 54.2 |
| 4B | main thinking off | 40.2 [32.5, 47.8] | 54.5 |
| 4B | main thinking on | 14.0 [7.5, 20.5] | 57.1 |
| 4B | thinking off + thinking sampling | 38.2 [30.8, 45.8] | 55.1 |

## Limitations
- 4B and 8B use AWQ int4 weights, so size trends mix size with precision.
- 8B with thinking is missing 760 calls; the 8B sampling and prompt checks were not run; the prompt check covers 1.7B.
- The plain variant removes headings, bold and bullets only; the format pool is mostly 2025 data.
- Arena voters saw rendered markdown and prefer it, so human agreement is not a clean quality signal.
