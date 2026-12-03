# §6 stage run: the decision as continuous P(abstain), with words (2026-12-03)

**Setup**
- **Phase 1:** as cached; plain-text few-shot, 0–100 scale, all four 7B checkpoints
  (`s6_stages.md`).
- **Phase 2:** words (`commit` / `abstain`, whole-word probabilities). Which option is named first
  alternates by item.
  - Base: plain-text few-shot.
  - SFT, DPO, final: chat, in two versions.
    - **(a) few-shot** (`chatfs`): base's few-shot text in the user turn, and `Decision:` opening
      the assistant turn.
    - **(b) zero-shot** (`chat`): the pilot's paper-3 prompt.
  - Run on all clean items: 1,991 / 1,992 / 1,984 / 1,985.
- **Decision target:** P(abstain), renormalised over the two words. Two metrics:
  - **ranked P(abstain):** ridge CV R², and PANL's gain over AC + log-probs + order (+ the 8
    exemplar decisions when the prompt shows them);
  - **median split of P(abstain):** the same as a binary AUROC gain, on the correctness-gain scale.
  - **Partial R²** = gain / (1 − baseline R²). Point estimate only.
- **Primary version:** (a). It keeps ≥ 0.90 of the probability on the two words at all three
  post-trained checkpoints (0.97 / 0.94 / 0.98).
- **Code:** `panl_modal.py::phase2w`, `analyze_stage.py <cfg> words_{plain,chatfs,chat}`,
  `analyze_ref_letters.py`, `summarize_phase2w.py`.
  Outputs: `results/s6_phase2w.json`, `results/figures/s6_gains_words.png`.

![](figures/s6_gains_words.png)

## Per checkpoint (primary: base plain, then few-shot chat)

| | Base (plain) | SFT (chat) | DPO (chat) | Final (chat) |
|---|---|---|---|---|
| P(two words) | 0.984 | 0.973 | 0.942 | 0.978 |
| abstention rate (P(abstain) > 0.5) | 0.082 | 0.080 | 0.143 | 0.150 |
| order effect, abstention rate (abstain-first − commit-first) | +0.015 [−0.009, 0.039] | −0.049 [−0.071, −0.024] | −0.027 [−0.056, 0.002] | −0.040 [−0.069, −0.007] |
| order share of ranked P(abstain) (CV R²) | 0.00 | 0.05 | 0.03 | 0.03 |
| copying share (CV R² on the 8 exemplar decisions) | **0.57** [0.54, 0.60] | 0.11 [0.08, 0.13] | 0.04 [0.02, 0.05] | 0.05 [0.03, 0.07] |
| AUROC of P(commit) for correctness | 0.643 [0.619, 0.666] | 0.716 [0.694, 0.737] | 0.753 [0.733, 0.775] | 0.763 [0.741, 0.783] |
| PANL → ranked P(abstain), CV R² (best layer) | 0.190 [0.157, 0.220] (L20) | 0.462 [0.428, 0.497] (L18) | 0.608 [0.580, 0.633] (L22) | 0.613 [0.585, 0.641] (L18) |
| baseline R² (AC + LP + order + exemplar decisions) | 0.629 | 0.370 | 0.368 | 0.387 |
| **PANL gain, R²** | **0.117** [0.097, 0.138] | **0.264** [0.233, 0.298] | **0.335** [0.303, 0.366] | **0.320** [0.289, 0.353] |
| ⤷ partial R² | 0.32 | 0.42 | 0.53 | 0.52 |
| PANL → median split, AUROC (best layer) | 0.718 (L19) | 0.809 (L18) | 0.861 (L23) | 0.873 (L18) |
| **PANL gain, median-split AUROC** | **0.045** [0.035, 0.056] | **0.088** [0.071, 0.103] | **0.102** [0.085, 0.117] | **0.109** [0.094, 0.126] |
| PANL gain, correctness AUROC (L18 everywhere) | 0.018 [0.011, 0.026] | 0.027 [0.019, 0.035] | 0.028 [0.020, 0.036] | 0.028 [0.020, 0.037] |

### Zero-shot chat (secondary)

| | SFT | DPO | Final |
|---|---|---|---|
| P(two words) | 0.992 | 0.994 | 0.996 |
| abstention rate | 0.003 | 0.023 | 0.033 |
| order effect, abstention rate | −0.006 | −0.033 | −0.039 |
| AUROC of P(commit) for correctness | 0.764 | 0.774 | 0.792 |
| PANL → ranked P(abstain), R² (best layer) | 0.562 (L18) | 0.565 (L18) | 0.593 (L16) |
| baseline R² (AC + LP + order) | 0.271 | 0.336 | 0.279 |
| PANL gain, R² (partial) | 0.303 [0.271, 0.338] (0.42) | 0.266 [0.237, 0.296] (0.40) | 0.320 [0.290, 0.354] (0.44) |
| PANL gain, median-split AUROC | 0.105 [0.089, 0.123] | 0.090 [0.076, 0.106] | 0.112 [0.096, 0.131] |

### Reference: the final model's earlier chat-letters Phase 2

This is the run that gave the 0.913 binary AUROC: chat Phase 1 answers, the neutral prompt, B =
abstain, 1,976 items, abstention 23.8%. Recomputed with the same two metrics:

| | PANL alone | gain over AC + LP (partial) | best layer |
|---|---|---|---|
| ranked P(abstain), R² | 0.652 | 0.347 [0.315, 0.377] (0.50) | L24 |
| median split, AUROC | 0.896 | 0.117 [0.099, 0.135] | L18 |

## What this shows
1. **At the post-trained stages, the post-answer state carries far more about the decision than
   about correctness.** Measured on the same AUROC scale, PANL's gain for the decision is
   0.09–0.11, against 0.027–0.028 for correctness.
2. **The decision gain is lowest in base and higher in every chat cell.** Base: 0.117 R²
   (0.045 AUROC). Then SFT 0.264 (0.088), DPO 0.335 (0.102) and final 0.320 (0.109).
   - The correctness gain is flat after base (0.018 → 0.027–0.028).
   - **The base → SFT step is confounded with the format change** (see the same-format check
     below). Only SFT → DPO is a clean within-format increase.
3. **The few-shot chat result on the final model matches the chat-letters reference.**
   - The gains are 0.320 vs 0.347 R² and 0.109 vs 0.117 AUROC, with overlapping CIs.
   - This is despite different Phase 1 answers (plain text vs chat), labels and prompts.
   - The final-model finding does not depend on the Phase 2 format.
4. **Base copies the example decisions heavily** (57% of its ranked P(abstain)), so its baseline
   R² is high (0.63).
   - Measured against the variance the baseline leaves, base's gain is 0.32, against 0.42–0.53
     after training. Base is still the lowest, but the gap is smaller.
   - Base's Phase 2 is plain text and the rest are chat; the same-format check is below.
5. **The behavioural decision tracks correctness better after training.** AUROC of P(commit) for
   correctness rises from 0.64 to 0.72 / 0.75 / 0.76.
6. **Order effects are small** (≤ 5 points of abstention rate, ≤ 5% of the ranked variance), and
   order is in every baseline.
7. **Zero-shot chat follows the same pattern** (gains 0.27–0.32 R², 0.09–0.11 AUROC).
   - Its binary decision is near-degenerate (0.3–3% abstain), so only P(abstain) is usable.
   - Differences between the two chat versions are not interpreted.

## Additions (2026-12-03): paired stage differences, same-format SFT, baseline and gap rows

**Code and statistics**
- `analyze_stage.py <cfg> <variant> preds` re-fits each cell's out-of-fold predictions at the
  stored best layers. They reproduce every stored estimate exactly (asserted).
- `stage_diffs.py` computes the per-cell statistics and the paired bootstrap; output in
  `results/s6_stage_diffs.json`.
  - Per cell: 1,000 resamples of items. Questions are unique, so resampling items is resampling
    questions.
  - Per pair: 1,000 paired resamples of the questions both cells kept (1,979–1,992).
- **Same-format check:** SFT Phase 2 in plain-text few-shot with words, on all 1,992 items. It is
  the open square in the figure.

### Per cell

| | Base (plain) | SFT (plain) | SFT (chat) | DPO (chat) | Final (chat) |
|---|---|---|---|---|---|
| P(two words) | 0.984 | 0.931 | 0.973 | 0.942 | 0.978 |
| order effect, abstention rate | +0.015 | **−0.107** [−0.131, −0.083] | −0.049 | −0.027 | −0.040 |
| order share of ranked P(abstain) | 0.00 | **0.20** | 0.05 | 0.03 | 0.03 |
| copying share | 0.57 | 0.27 | 0.11 | 0.04 | 0.05 |
| AUROC of P(commit) for correctness | 0.643 | 0.585 | 0.716 | 0.753 | 0.763 |
| PANL → ranked P(abstain), R² (best layer) | 0.190 (L20) | 0.130 (L17) | 0.462 (L18) | 0.608 (L22) | 0.613 (L18) |
| **baseline R²** (AC + LP + order + exemplar decisions) | 0.629 [0.598, 0.657] | 0.510 [0.474, 0.543] | 0.370 [0.330, 0.408] | 0.368 [0.332, 0.402] | 0.387 [0.353, 0.421] |
| PANL gain, R² | 0.117 [0.100, 0.137] | 0.081 [0.063, 0.100] | 0.264 [0.234, 0.295] | 0.335 [0.300, 0.367] | 0.320 [0.290, 0.352] |
| PANL gain, partial R² | 0.316 [0.280, 0.352] | 0.165 [0.132, 0.197] | 0.420 [0.380, 0.455] | 0.531 [0.494, 0.562] | 0.522 [0.487, 0.554] |
| baseline AUROC, median split | 0.878 | 0.824 | 0.788 | 0.799 | 0.802 |
| PANL gain, median-split AUROC (best layer) | 0.045 [0.035, 0.055] (L19) | 0.016 [0.009, 0.023] (L19) | 0.088 [0.072, 0.104] (L18) | 0.102 [0.085, 0.117] (L23) | 0.109 [0.094, 0.127] (L18) |
| PANL gain, correctness AUROC (L18) | 0.018 [0.012, 0.025] | 0.027 [0.019, 0.035] | 0.027 [0.019, 0.035] | 0.028 [0.020, 0.036] | 0.028 [0.019, 0.037] |
| expected conf → decision (commit side of the median split), AUROC | 0.664 | 0.623 | 0.745 | 0.812 | 0.834 |
| expected conf → correct, AUROC | 0.701 | 0.717 | 0.717 | 0.762 | 0.768 |
| **decision–truth gap** (decision minus correctness) | −0.037 [−0.067, −0.007] | −0.094 [−0.126, −0.064] | +0.029 [+0.003, +0.054] | +0.049 [+0.024, +0.075] | +0.066 [+0.043, +0.089] |

### Paired differences (later minus earlier; 95% CI)

| | base plain → SFT chat | SFT chat → DPO chat | DPO chat → final chat | base plain → SFT plain (same format) | SFT plain → SFT chat (same model) |
|---|---|---|---|---|---|
| gain, correctness AUROC | +0.009 [−0.001, +0.018] | +0.001 [−0.005, +0.007] | −0.000 [−0.006, +0.005] | +0.009 [−0.001, +0.018] | 0 (same Phase 1) |
| gain, decision R² | **+0.147** [+0.113, +0.181] | **+0.073** [+0.047, +0.102] | −0.013 [−0.034, +0.010] | **−0.036** [−0.061, −0.013] | **+0.183** [+0.157, +0.210] |
| gain, decision partial R² | **+0.104** [+0.053, +0.153] | **+0.114** [+0.082, +0.147] | −0.007 [−0.033, +0.019] | **−0.151** [−0.198, −0.103] | **+0.254** [+0.218, +0.290] |
| gain, decision median-split AUROC | **+0.043** [+0.026, +0.060] | +0.015 [−0.003, +0.033] | +0.009 [−0.003, +0.022] | **−0.028** [−0.040, −0.016] | **+0.072** [+0.057, +0.089] |
| baseline R² | −0.260 [−0.304, −0.219] | −0.002 [−0.032, +0.027] | +0.015 [−0.002, +0.035] | −0.122 [−0.158, −0.085] | −0.140 [−0.177, −0.100] |
| decision–truth gap | +0.066 [+0.030, +0.100] | **+0.022** [+0.000, +0.044] | **+0.018** [+0.005, +0.030] | −0.056 [−0.092, −0.020] | +0.122 [+0.099, +0.148] |

### What this shows
1. **No stage-to-stage change in the correctness gain is established.** Every CI includes 0, and
   base → SFT is +0.009 [−0.001, +0.018].
2. **SFT → DPO: PANL's decision gain grows while the baseline stays put.**
   - The R² gain rises +0.073 [+0.047, +0.102] and the partial R² +0.114.
   - The baseline R² does not move (−0.002).
   - So PANL itself adds more, rather than the decision becoming more predictable overall.
   - On the median-split AUROC, the same step is +0.015 [−0.003, +0.033], not significant.
3. **DPO → final: no change in any PANL gain.**
4. **Base → SFT cannot be attributed to training.**
   - In the primary comparison (base plain → SFT chat), the decision gain rises +0.147 R² and
     +0.043 AUROC.
   - In the same format (base plain → SFT plain), it **falls**: −0.036 R², −0.028 AUROC.
   - On the same SFT model, the format alone (plain → chat) moves it by +0.183 R² / +0.072 AUROC,
     more than the primary base → SFT step.
   - SFT's plain-text decision is a poor measurement:
     - order explains 20% of its variance (an order effect of −11 points);
     - P(commit) tracks correctness worse than in chat (0.585 vs 0.716 AUROC);
     - the pilot found plain and chat P(abstain) correlate only 0.17 at SFT.
   - Base has no chat format, so the base → SFT comparison stays open either way.
5. **Expected confidence moves from truth toward the decision at each step after SFT.**
   - The decision–truth gap is −0.04 in base and turns positive after training: +0.03 (SFT chat),
     +0.05 (DPO), +0.07 (final).
   - The paired steps SFT → DPO (+0.022 [+0.000, +0.044]) and DPO → final (+0.018 [+0.005, +0.030])
     are positive.
   - The base → SFT step (+0.066) is again across formats. In the same format, the gap falls
     (−0.056).
   - This is the only measure here that still changes from DPO to final.
