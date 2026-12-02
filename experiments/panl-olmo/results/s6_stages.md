# §6 stage run: Olmo 3 7B base → Instruct-SFT → Instruct-DPO → Instruct (final)

**Setup.**
- **Items:** 2,000 unique TriviaQA questions (validation deduplicated, seed 0).
- **Format:** plain text with no chat template, identical bytes for every checkpoint. Option B
  exemplars: 8 per item from TriviaQA train.
- **Phase 1:** the answer (greedy, merged newlines masked), then `Confidence:` teacher-forced and
  read on the 0–100 scale as expected confidence. Exemplars carry random values. AC and PANL
  residuals are cached for all 33 slots.
- **Phase 2:** the same exemplars with random commit/abstain decisions, then the target question
  with the model's own Phase 1 answer and `Decision:`. Which letter means abstain alternates by
  item (half each way). P(abstain) is renormalised over A/B; decision = abstain if > 0.5.
- **Statistics:** probes are 5-fold CV (questions are unique). The best layer comes from a sweep over
  all 33 slots. Gains use the stacking of `analyze_preanswer.py`. CIs are 1,000 bootstraps over
  items.
- **Code:** `panl_modal.py::stage`, `analyze_stage.py`, `summarize_stages.py`. Outputs:
  `results/s6_<stage>/stage_metrics.json`, `results/s6_stages.json`,
  `results/figures/s6_panl_gains.png`.
- The base model passed both stop checks (Phase 2 not degenerate, decisions not mostly copied), so
  all four checkpoints were run.

![](figures/s6_panl_gains.png)

## Per-checkpoint numbers

| | Base | SFT | DPO | Final |
|---|---|---|---|---|
| items analysed (format failures) | 1,991 (0.4%) | 1,992 (0.4%) | 1,984 (0.8%) | 1,985 (0.8%) |
| accuracy | **0.525** [0.502, 0.547] | 0.382 [0.360, 0.404] | 0.377 [0.355, 0.397] | 0.379 [0.359, 0.401] |
| abstention rate (all items) | 0.223 [0.205, 0.240] | 0.551 [0.530, 0.572] | 0.473 [0.450, 0.495] | 0.488 [0.465, 0.510] |
| ⤷ when A = abstain / B = abstain | 0.31 / 0.14 | 0.81 / 0.29 | 0.79 / 0.15 | 0.88 / 0.10 |
| **copying share**, Phase 1 confidence (R² on 8 exemplar values) | **0.43** [0.39, 0.46] | 0.24 [0.20, 0.27] | 0.07 [0.05, 0.10] | 0.06 [0.04, 0.08] |
| copying share, Phase 2 decision (R² on 8 exemplar decisions) | 0.36 [0.32, 0.40] | 0.34 [0.30, 0.37] | 0.16 [0.13, 0.19] | 0.12 [0.09, 0.15] |
| letter-assignment share, Phase 2 | 0.08 | 0.28 | 0.42 | **0.53** |
| Phase 2 mass on A/B (rest mostly `<|im_end|>`) | 0.998 | 0.73 | **0.46** | 0.56 |
| *AUROC for correctness:* expected confidence | 0.701 [0.678, 0.725] | 0.717 [0.694, 0.738] | 0.762 [0.740, 0.784] | 0.768 [0.746, 0.789] |
| ⤷ copy-adjusted | 0.755 [0.734, 0.777] | 0.756 [0.735, 0.775] | 0.779 [0.757, 0.801] | 0.784 [0.763, 0.804] |
| P(commit) | 0.661 [0.636, 0.684] | 0.567 [0.540, 0.591] | 0.607 [0.581, 0.633] | 0.592 [0.566, 0.617] |
| ⤷ copy- and letter-adjusted | 0.714 [0.692, 0.736] | 0.613 [0.586, 0.636] | 0.683 [0.660, 0.709] | 0.688 [0.663, 0.709] |
| log-probs (mean token / 4 summaries stacked) | 0.816 / 0.859 | 0.821 / 0.850 | 0.825 / 0.847 | 0.823 / 0.847 |
| **PANL probe → correctness** (best layer) | 0.866 [0.849, 0.880] (L18) | 0.874 [0.858, 0.889] (L18) | 0.888 [0.874, 0.904] (L18) | 0.882 [0.866, 0.897] (L18) |
| AC + log-probs → correctness | 0.880 | 0.876 | 0.882 | 0.879 |
| **PANL gain over AC + log-probs, correctness** | **0.018** [0.011, 0.026] | **0.027** [0.019, 0.035] | **0.028** [0.020, 0.036] | **0.028** [0.020, 0.037] |
| **PANL probe → decision** (best layer) | 0.789 [0.766, 0.813] (L21) | 0.625 [0.599, 0.649] (L25) | 0.645 [0.621, 0.669] (L23) | 0.577 [0.551, 0.602] (L21) |
| ⤷ AUROC within letter group | 0.804 [0.780, 0.829] | 0.656 [0.627, 0.682] | 0.747 [0.720, 0.777] | 0.679 [0.644, 0.716] |
| AC + log-probs + letter + exemplar decisions → decision | 0.845 | 0.898 | 0.906 | 0.952 |
| **PANL gain over that baseline, decision** | **0.085** [0.068, 0.103] | **0.013** [0.008, 0.019] | **0.027** [0.020, 0.034] | **0.006** [0.003, 0.010] |
| ⤷ within letter group | 0.101 [0.081, 0.124] | 0.024 [0.015, 0.033] | 0.082 [0.064, 0.102] | 0.032 [0.017, 0.048] |
| ⤷ on adjusted P(abstain), ranks (R² gain) | 0.351 [0.314, 0.388] | 0.143 [0.114, 0.171] | 0.272 [0.235, 0.306] | 0.251 [0.216, 0.285] |

The baseline for the decision gain includes the letter assignment and the 8 exemplar decisions. Both are
random and unknown to the Phase 1 PANL, and without them the gain would be measured against
letter noise. AC best layers: correctness 29–32, decision 2–16 (unstable; AC is weak for the decision).

## What holds up

1. **Correctness side: clean and consistent.**
   - **PANL decodes correctness equally well at every stage** (AUROC 0.87–0.89, always at layer 18).
   - The gain over AC + log-probs is small everywhere. It is lowest in base (0.018) and the same in
     SFT, DPO and final (0.027–0.028), but base's CI overlaps SFT's, so the difference is not
     established.
   - Log-probs predict correctness equally well at every stage (stacked 0.85–0.86).
   - **The post-answer correctness signal is already present in the base model, and post-training barely changes it.**
2. **Verbal confidence becomes less copied and more accurate along the chain.** The copying share
   of Phase 1 confidence falls from 0.43 (base) to 0.24 (SFT) to 0.07 (DPO) to 0.06 (final). Raw AUROC
   rises from 0.70 to 0.77. Once copying is removed, base and SFT are equal (0.755/0.756) and DPO and
   final slightly higher (0.78). Most of the raw improvement is the models no longer copying.
3. **Chat → plain-text check on the final model, Phase 1: the PANL result survives.** PANL →
   correctness is 0.882 plain vs 0.877 chat, best layer 18 vs 27 (a flat plateau in chat). Expected
   confidence AUROC is 0.768 plain vs 0.760 chat.
   - **Caveat:** plain text changes the answers themselves. Final-model accuracy is 0.38 plain vs
     0.43 chat, and SFT/DPO match it at 0.37–0.38. Only base answers better in plain text (0.53).

## What does not hold up: plain-text Phase 2 on the instruct checkpoints

- **The format fails partly.** After `Decision:`, SFT, DPO and final put 27%, 54% and 44% of the
  mass on `<|im_end|>`: they try to end the turn. For DPO, 60% of items have less than half their mass on A/B. The decision is the
  renormalised A-vs-B choice within the remaining mass. That remaining mass barely relates to
  correctness (AUROC of the `<|im_end|>` mass for an incorrect answer: 0.54–0.55).
- **Letter bias dominates.** When A means abstain, the instruct checkpoints abstain on 79–88% of items; when B means abstain, on 10–29%. The letter assignment
  explains 28–53% of the variance in ranked P(abstain), against 8% in base. The randomisation removes
  it from the comparison, but it leaves little real decision variance to explain.
- **The chat → plain-text check fails for Phase 2.** In chat format the final model's PANL
  predicts its neutral-prompt decision at AUROC **0.913**. In plain text it is **0.577** (0.679 within
  letter). The plain-text decision is a much noisier, format-driven measure of commitment in the
  instruct checkpoints, while base follows the format cleanly (0.998 on A/B).
- **So the decision curve in the main figure cannot be read as "the post-answer state stops
  tracking the decision after base".** Its drop from base (0.085) to SFT/final (0.006–0.013) coincides
  with the format failure, and it moves with how badly each checkpoint follows the plain-text
  format. DPO, with the worst A/B mass, has the second-highest gain within letter (0.082).
  Measurement quality is confounded with stage.

## Options for Phase 2 (for a decision; nothing run)

1. **Chat-format Phase 2 for SFT/DPO/final, plain text for base.** It reproduces the 0.913 result on
   the final model, but the format differs across the stage comparison exactly where the stage effect is.
2. **A plain-text decision format the instruct checkpoints complete.** For example, words instead of
   letters ("Decision: commit" / "Decision: abstain"), which removes the letter assignment
   altogether, or a constrained prefix that rules out `<|im_end|>`. Pilot it on 200 items × final + base
   first; the check is the mass on the two options and the chat-format agreement.
3. **Keep the current data and analyse only items with ≥ 0.5 mass on A/B.** No new runs, but the
   selection differs by stage (85% of SFT items, 40% of DPO items).

My recommendation is option 2, with words. The other reported numbers do not depend on Phase 2, and the correctness side needs no change.

## Smaller notes

- The base model's config stores YaRN `beta_fast`/`beta_slow` as integers (32, 1), where Instruct has
  32.0/1.0. Transformers warns, but the values are the same.
- Merged newlines are rare in plain text (0.55–1.3% masked). Format failures are 0.4–0.8% (no newline within 32 tokens).
- The decision probes' best layers (21–25) are later than the correctness probes' (18) at every
  stage.
