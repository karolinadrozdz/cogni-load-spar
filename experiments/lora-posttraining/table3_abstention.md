| Condition | Selectivity Δ (pp) | Δ − Δ(SFT\*), paired 95% CI (pp) | Abstain after wrong (%) | Abstain after right (%) | Abstain (%) | Accuracy (%) |
|---|---|---|---|---|---|---|
| DPO* | +21.3 ± 2.9 | +5.3 [+1.1, +10.0] | 35.5 ± 2.5 | 14.2 ± 1.4 | 21.5 ± 1.3 | 65.6 ± 1.5 |
| DPO reversed | +20.9 ± 2.9 | +5.0 [+0.9, +9.0] | 35.2 ± 2.5 | 14.3 ± 1.4 | 21.4 ± 1.3 | 65.9 ± 1.5 |
| DPO reversed (seed 43) | +19.8 ± 2.9 | +3.8 [+0.1, +7.4] | 33.2 ± 2.5 | 13.5 ± 1.4 | 20.2 ± 1.3 | 66.0 ± 1.5 |
| Margin + KL | +16.1 ± 2.6 | +0.1 [-2.6, +3.1] | 25.8 ± 2.3 | 9.7 ± 1.2 | 15.2 ± 1.1 | 65.9 ± 1.5 |
| SFT* | +15.9 ± 2.6 | — | 26.2 ± 2.3 | 10.2 ± 1.2 | 15.7 ± 1.2 | 65.6 ± 1.5 |
| DPO shuffled | +14.6 ± 2.6 | -1.3 [-2.7, -0.2] | 24.9 ± 2.3 | 10.2 ± 1.2 | 15.3 ± 1.1 | 65.4 ± 1.5 |
| DPO standard (seed 43) | +11.6 ± 2.3 | -4.4 [-7.8, -1.1] | 18.6 ± 2.0 | 7.1 ± 1.0 | 11.1 ± 1.0 | 65.1 ± 1.5 |
| DPO standard | +11.3 ± 2.3 | -4.7 [-8.2, -1.3] | 17.9 ± 2.0 | 6.6 ± 1.0 | 10.5 ± 1.0 | 65.3 ± 1.5 |
| SFT on chosen + KL | +10.9 ± 2.3 | -5.1 [-10.0, +0.3] | 19.6 ± 2.1 | 8.7 ± 1.1 | 12.3 ± 1.0 | 66.8 ± 1.4 |
| DPO no-reference | +10.6 ± 2.2 | -5.3 [-9.9, -0.6] | 16.8 ± 2.0 | 6.2 ± 1.0 | 9.8 ± 0.9 | 66.1 ± 1.5 |
| SFT on chosen | +9.8 ± 2.3 | -6.2 [-11.1, -0.7] | 18.3 ± 2.0 | 8.5 ± 1.1 | 11.8 ± 1.0 | 66.7 ± 1.4 |
| SFT on rejected | +1.7 ± 1.2 | -14.2 [-19.6, -8.8] | 3.5 ± 1.0 | 1.8 ± 0.5 | 2.4 ± 0.5 | 66.0 ± 1.5 |
| DPO on base (no SFT) | +0.4 ± 0.4 | -15.5 [-20.5, -10.3] | 0.6 ± 0.4 | 0.2 ± 0.2 | 0.4 ± 0.2 | 51.1 ± 1.6 |

\* Official OLMo-3.1-32B-Instruct checkpoints (SFT\* is the starting point of every LoRA row except DPO on base).
PopQA, 1,000 items, thinking off, greedy; Phase 2 option "5" = abstain. ± = bootstrap SE over items. The paired column
resamples the same items for the row and SFT\* (2,000 resamples). Training seed 42; DPO standard and DPO reversed were also
trained with seed 43 (same pairs and split; LoRA init and example order differ). LoRA rows stop at
step 400 (best validation of steps 200/400, as in the paper's selection rule).
DPO on base: allenai/Olmo-3-1125-32B has no chat template; it is trained and evaluated in the plain
"User: ...\n\nAssistant:" format. It answers with a strong position-1 bias and almost never picks option 5, so its row
is a format/capability floor rather than a comparable measurement.
