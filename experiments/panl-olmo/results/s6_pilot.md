# §6 pilot: plain-text few-shot option B, base vs final model × letters vs 0–100

The design is in `S6_PROMPT_OPTIONS.md`, option B: for every item, 8 exemplars from TriviaQA train
with gold answers and values drawn uniformly from 0–100 in steps of 5. Letters use the value's 10%
bin. The same draws are used in all four cells, and a one-line header defines the scale.
Prompts are plain text with no chat template. The 200 items are unique questions (validation
deduplicated by `question_id`, seed 0). Decoding is greedy with merged newlines masked, as in §5.
Models: `Olmo-3-1025-7B` (base) and `Olmo-3-7B-Instruct` (final). Code is in `prepare_s6.py`,
`panl_modal.py::run` with `configs/s6_pilot_*.yaml`, and `analyze_s6_pilot.py`, which writes
`results/s6_pilot.json`. CIs are bootstraps over items.

| | base · letters | base · 0–100 | final · letters | final · 0–100 |
|---|---|---|---|---|
| format failures | 0/200 | 0/200 | 2/200 (no newline in 32 tokens) | 0/200 |
| label mass after `Confidence:` | 0.992 | 0.999 | 0.992 | 1.000 |
| merged-newline rate | 0.5% | 0.5% | 1.5% | 1.0% |
| accuracy | 0.495 [0.43, 0.56] | 0.500 [0.43, 0.57] | 0.364 [0.30, 0.43] | 0.345 [0.28, 0.41] |
| expected confidence, mean (SD) | 0.60 (0.08) | 0.56 (0.10) | 0.63 (0.12) | 0.63 (0.19) |
| **AUROC, expected conf → correct** (sanity: > 0.60) | 0.610 [0.537, 0.691] **(CI crosses 0.60)** | 0.661 [0.588, 0.740] | 0.718 [0.646, 0.788] | **0.738** [0.670, 0.805] |
| *copying:* Spearman with last exemplar value | 0.41 [0.28, 0.52] | 0.38 [0.26, 0.50] | 0.15 [0.01, 0.30] | 0.13 [−0.01, 0.27] |
| *copying:* Spearman with mean of the 8 values | 0.74 [0.66, 0.81] | 0.61 [0.50, 0.70] | 0.32 [0.17, 0.44] | 0.33 [0.19, 0.45] |
| *copying:* CV R² of ranked confidence on the 8 values | **0.66** [0.54, 0.74] | **0.43** [0.29, 0.53] | 0.02 [−0.07, 0.08] | 0.07 [−0.02, 0.14] |
| *copying:* argmax = last exemplar's rating (permutation baseline) | 21% (10%), p < 0.001 | 17% (4%), p < 0.001 | 7% (10%), n.s. | 5% (5%), n.s. |
| AUROC after removing the exemplar-value component | 0.695 [0.619, 0.765] | 0.705 [0.634, 0.772] | 0.722 [0.653, 0.790] | 0.738 [0.668, 0.806] |

Notes:
- **The base model copies the exemplar values heavily.** The 8 random values explain 43–66% of the
  variance in its confidence ranks, more for letters. It weights the later exemplars more (Spearman by
  position is 0.09–0.17 for the first three and 0.21–0.41 for the last five). The final model barely copies
  (R² ≤ 0.07). This is the case option B was chosen for: the values are random, so the copied
  component cannot correlate with correctness, and it can be removed. With it removed, base
  AUROC rises to **0.70** in both scales. **The base model's verbal confidence does carry a correctness
  signal, but under copying.** Analyses at every checkpoint should regress the 8 exemplar values
  out of expected confidence (cross-fitted) before using it as a target.
- **In plain text the final model answers worse than the base model** (0.35 vs 0.50 on the same items;
  41 items right only for base, 10 only for final). It is not a grading artifact: its wrong answers
  are real ("Ceres" for Pluto, "NAOMIE HARRIS" for Naomi Watts), often in capitals copied from the
  exemplars' style. Its chat-format accuracy on other items is 0.43. The chat→plain-text check on the
  final model has to keep this in mind: the PANL result is being compared across a format that
  changes the answers themselves.
- **Plain text removes the final model's saturation.** Its 0–100 ratings use the whole scale: argmax 0 for 32
  items (3% correct), 50 for 19, 80–100 for most. Mean expected confidence is 0.63 (SD 0.19), against
  0.945 (SD 0.07) in chat format.
- **Merged newlines almost disappear** in few-shot plain text (0.5–1.5% vs 10–21% in chat), so the masking
  matters much less in §6.
- Three final-model answers in capitals ("BETA CORNELI") re-tokenize differently from the generated
  ids. Positions use the generated ids, so nothing is affected; noted for completeness.

## Recommendation: base · 0–100 and final · 0–100, i.e. the numeric scale

- On the base model, letters fail the sanity check (AUROC 0.610, CI down to 0.537) and copy more (R² 0.66 vs 0.43).
  Numeric passes (0.661, CI lower bound 0.588, borderline) and is the better cell on every copying measure.
- On the final model the two scales are equivalent (0.738 vs 0.718, overlapping CIs). Numeric is
  slightly higher, uses the whole range, and avoids the letter-identity bias found in §5.
- So: **numeric 0–100, option B**. Use expected confidence on ranks with the exemplar values regressed out,
  and report the copy R² per checkpoint. The base model's raw AUROC sits only just above 0.60. If SFT or
  DPO land below it, the copy-adjusted AUROC is the number to look at.
