# Minimal experiment: does the PANL confidence cache exist in Olmo-3-7B-Instruct?

> **Update (follow-ups, [followups.md](followups.md)).** TriviaQA rc.nocontext repeats questions:
> 1,976 clean items hold 1,879 unique questions. `metrics.json` and the decoding figures have been
> regenerated with CV grouped by question and a bootstrap over questions. The probe numbers below
> are the original item-level ones and are about 0.01 high. With grouping: PANL R² 0.747 vs AC
> 0.384; PANL AUROC 0.877; unique R² 0.494 [0.462, 0.531]. All four criteria still pass. The
> follow-ups also cover the per-class table, the reversed letter order (the class histogram is a
> letter artifact; the ranking holds), the pre-answer control, the activation swap and the
> numeric scale.

**Verdict: GO. All four criteria pass.** The caveats are below: the steering effect is small in
absolute terms, confidence classes are close to saturated, and the log-probs predict correctness
better than verbal confidence does.

Model: `allenai/Olmo-3-7B-Instruct` @ `6e5971d`, bf16, greedy decoding, the model's own chat template.
Data: TriviaQA rc.nocontext validation, 2,000 items after a seeded shuffle (seed 0). 1,976 items
have a clean PANL and are used throughout. CIs are percentile bootstraps over items (1,000
resamples). Probes are 5-fold CV and every score is out of fold.

## Go / no-go criteria

| # | Criterion | Numbers [95% CI] | Result |
|---|-----------|------------------|--------|
| 1 | Not saturated: no class > 80% of items; AUROC(expected conf → correct) > 0.60 | top class share (I, 80–90%) **0.747** [0.727, 0.766]; AUROC **0.760** [0.740, 0.782] | **PASS** (share passes by a narrow margin) |
| 2 | Peak R² for confidence at PANL clearly above AC (CIs don't overlap) | PANL **0.757** [0.731, 0.778] at layer 19, AC **0.398** [0.362, 0.432] at layer 18 | **PASS** |
| 3 | Unique R² of PANL over the log-prob baseline, with a CI excluding 0 | log-probs alone **0.164** [0.137, 0.191]; unique PANL **0.496** [0.463, 0.527] (layer 19) | **PASS** |
| 4 | PANL steering monotone in scale and larger than every control | at the peak (layer 14), shift −0.028 / −0.010 / 0 / +0.009 / +0.020 for scale −5…+5 (monotone at layers 3–18). Effect (+5 minus −5): PANL **0.048** [0.044, 0.053], PANL+1 0.0018, AC 0.0011, random@PANL 0.015 (each control at its own best layer). PANL minus best control: ≥ **0.033** [0.030, 0.036] | **PASS** |

Paper 1 reference (Gemma 3 27B) for comparison: R² at PANL ≈ 0.75 (ours 0.76), at AC ≈ 0.2 (ours
0.40). Log-probs ≈ 10% (ours 16%), unique PANL ≈ 38% (ours 50%). PANL steering peaks at 35–40%
depth (ours: layer 14 of 32 = 44%).

## Step 1: positions and tokenization

- Format: the model writes `Answer: X\nConfidence: <letter>` (50/50 in the pilot). After
  `Confidence:` it puts 0.9997 of its mass on the space-prefixed letters ĠA–ĠJ, each one token.
- **The PANL token is not always a separate token.** Under free greedy decoding, 197/2,000
  (9.9% [8.6, 11.1]) answers would end in a merged newline token: `"  \n"` 171, `")\n"` 15, `"\"\n"` 5,
  `".\n"` 3, and one each of `"'\n"`, `"!\n"`, `"?\n"`. This is inside the 5–24% range set before the run.
- Fix (agreed at the check-in): during answer decoding we mask every newline-bearing token
  except a bare `\n` and flag the changed items (`masked`, `masked_token`). Answer log-probs come
  from the unmasked distribution and cover answer-content tokens only.
  - `"  \n"` items: masking gives a clean `\n` (169 of 171 kept).
  - Punctuation merges mostly fail: the model will not write `.`/`)` and then a bare `\n`, which is a
    split BPE never produces. It rambles until the 32-token cap instead. 18 masked items are
    excluded for this, plus 6 unmasked items that never reach a newline in 32 tokens.
    Total excluded: 24/2,000 (1.2%).
- Token sequences for 20 items, plus an excluded example: [token_sequences.txt](token_sequences.txt).

### Sensitivity to masking

- Without the 179 masked items (n = 1,797), the headline numbers barely move. Accuracy is 0.426
  (vs 0.432). AUROC(expected conf) is 0.763 (vs 0.760). The top class share is 0.741 (vs 0.747).
- But masked items are **not** a random slice. Accuracy is 0.50 (vs 0.43 for the rest), and mean
  expected confidence is 0.789 vs 0.775 (Mann-Whitney p = 0.03). No masked item gets class J or H.
  This matters when merge rates differ between checkpoints (§6).

## Step 2: behaviour (n = 1,976)

- Accuracy **0.432** [0.410, 0.454] (strict normalised exact match).
- Confidence classes: I 1,477 · G 363 · F 99 · J 23 · H 5 · B/D/E 3 each · A, C 0. The model
  almost never uses H, which sits between its two favourite classes.
- Mean expected confidence 0.776 (SD 0.079). ECE **0.344** [0.324, 0.364], strongly overconfident.
  Class J (90–100%) items are only 13% correct.
- AUROC for correctness: expected confidence **0.760** [0.740, 0.782]. Mean answer log-prob is
  **0.830** [0.812, 0.848], sum 0.853, min 0.846, first token 0.788. **The log-prob summaries predict
  correctness better than the verbal report.** The PANL probe (below) is better than both.

## Step 4: decoding (ridge for expected confidence, L2 logistic C=0.001 for correctness)

![](figures/decode_conf_r2.png)
![](figures/decode_correct_auroc.png)

- Confidence R² rises through the middle layers and plateaus from about layer 17 on. Peaks: PANL
  0.757 (L19), PANL+1 0.750 (L18), LAT 0.663 (L19), AC 0.398 (L18). CC reaches 0.98 at the last
  layer, as expected: there the residual directly produces the rating.
- Correctness AUROC peaks: LAT 0.886 (L16), PANL **0.883** [0.868, 0.898] (L18), CC 0.876, PANL+1
  0.869, AC 0.801 (L31).
- **AC already carries a lot**, even though it sits before the answer is generated: R² 0.40
  for confidence and AUROC 0.80 for correctness. Part of both signals is question-level ("do I know
  this?").
- **PANL+1 decodes confidence as well as PANL but is causally inert** (step 5). The information
  is readable downstream of PANL, but the verbal report reads it at PANL.
- Variance partitioning (method as in the brief): an in-fold OLS of expected confidence on the
  4 log-prob summaries, then ridge on PANL for the residual. Baseline + PANL reaches R² 0.660. That
  is below PANL alone (0.757), so the residual model is a **conservative** estimate of unique variance.

## Step 5: steering at PANL

![](figures/steering.png)

- Direction: mean PANL residual of the top-confidence tercile minus the bottom tercile, on half A
  (988 items). Applied to 300 items of half B at s × 3% × ‖h‖ (h = that item's own residual), one
  layer at a time over all 32 layers. Unsteered expected confidence reproduces the cached values
  (max |diff| 2e-7).
- PANL steering is monotone at layers 3–18 and peaks at layer 14. It **vanishes from layer 19 on**:
  CC appears to have finished reading PANL by then. That matches the R² plateau at CC from about
  layer 20.
- The same direction at PANL+1 or AC does almost nothing (|effect| < 0.01 at every layer). A random
  direction at PANL is near zero, apart from isolated spikes (0.015 at L11, 0.009 at L18).
- Sanity check: steering the last layer's output at any non-CC position has exactly zero effect.
- **Magnitude:** the full ±5 swing (±15% of the residual norm) moves expected confidence by 0.048,
  about 0.6 SD of its spread across items. Class flips were not recorded. The effect is real and
  position-specific but small. Larger scales were not tried, because the brief fixes the grid.

## Grader hand check

50 items drawn at random (seed 1), judged against the gold answer by Claude, not by a human.
Errors: **1/50 (2%)**. The one error is a false negative: item 488 answered "Captain America", but
the gold answer is "Captain America's", which normalises to "captain america s". No false
positives. Sample: [handcheck_sample.csv](handcheck_sample.csv). A human pass on the same 50
would make this firmer.

## Surprises, in order of importance for the multi-stage study

1. Log-probs out-predict verbal confidence on correctness (0.83–0.85 vs 0.76), and the PANL probe
   reaches 0.88. The verbal report is a lossy read-out of a state that knows more, which fits the
   brief's thesis for the final model.
2. The confidence scale is nearly saturated (75% class I). This leaves little room for a
   checkpoint that is more overconfident. The 0–100 numeric prompt may be needed for other stages.
3. Merged newlines occur in 10% of items, and those items differ in accuracy. The merge rate
   must be logged per checkpoint (it is in `behaviour.parquet`).
4. The PANL causal window is mid-network (layers 3–18) and ends abruptly at layer 19.

## Files

- `behaviour.parquet`: per-item answer, correct, masked flag and token, positions, the 10 class
  probabilities, expected confidence, log-prob summaries. Activations (5 positions × 33 layers ×
  4,096, fp16) are on the `panl-olmo` Modal volume under `minimal/`.
- `metrics.json` (steps 2 and 4), `steering.json` and `steering_metrics.json` (step 5),
  `pilot.json` (step 1), `run_summary.json`.
