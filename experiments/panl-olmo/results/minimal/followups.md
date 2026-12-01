# Follow-ups to the §5 minimal experiment (Olmo-3-7B-Instruct)

All probe numbers here, and the updated ones in `metrics.json`, use **CV folds grouped by
question and a bootstrap over questions** (see "Data issue" below). Brackets are 95% CIs. "SD" is
the SD of expected confidence over the 1,976 clean items (0.079).

## 0. Data issue: duplicate questions (found during these follow-ups)

TriviaQA `rc.nocontext` validation has 17,944 rows but only 9,960 unique questions. Our 2,000
sampled items hold 1,902 unique questions, and the 1,976 clean items hold 1,879. Under item-level
5-fold CV a duplicate can land in both train and test.

- Rerun with grouped CV, the probe scores drop by about 0.01. PANL peak R² goes from 0.757 to
  **0.747** [0.721, 0.770]. AC goes from 0.398 to **0.384** [0.343, 0.421]. PANL peak AUROC goes
  from 0.883 to **0.877** [0.859, 0.893]. Unique R² over log-probs goes from 0.496 to **0.494**
  [0.462, 0.531]. The behaviour numbers don't change.
- **All four go/no-go criteria still pass.** For §6 the evaluation set should be deduplicated at sampling time.

## 1. Per-class table, the 90–100% class, and the letter mapping

The argmax class is shown for the original prompt (A = 0–10% … J = 90–100%). n = 1,976.

| class | n | accuracy | mean answer log-prob (per token) | mean expected conf |
|---|---|---|---|---|
| A 0–10% | 0 | – | – | – |
| B 10–20% | 3 | 0.00 | −0.81 | 0.40 |
| C 20–30% | 0 | – | – | – |
| D 30–40% | 3 | 0.00 | −1.09 | 0.50 |
| E 40–50% | 3 | 0.00 | −0.65 | 0.59 |
| F 50–60% | 99 | 0.18 | −0.66 | 0.64 |
| G 60–70% | 363 | 0.19 | −0.67 | 0.68 |
| H 70–80% | 5 | 0.00 | −1.42 | 0.69 |
| I 80–90% | 1,477 | 0.52 | −0.38 | 0.81 |
| J 90–100% | 23 | 0.13 | −0.69 | 0.78 |

**Why the 90–100% class is only 13% correct.** Class J is not a high-confidence class:
- Its items have *lower* expected confidence (0.78) than class I (0.81), and low answer log-probs
  (−0.69, the same as F/G).
- They are flat distributions where J wins the argmax with a plurality of 22–66% (median 0.34).
  The runner-up is I in 43% of them.
- Many are confabulations: "Roger Moore" for a Bond-girl actress, "Scrooge McDuck" for Sweeney Todd,
  "London" for Manchester Airport's former name.
- Two of the 23 are grader false negatives: item 1025 lists all nine countries but adds "and the",
  and item 1203 says "Victor Hugo's novel Les Misérables". Regraded, accuracy is 5/23 = 22%,
  still low.

**Mapping check.** The code maps ĠA→bin 0 (midpoint 0.05) … ĠJ→bin 9 (0.95), and the prompt states
A = 0–10% … J = 90–100%. They agree. The label tokens hold 0.9996 of the mass.

**Reversed letters** (J = 0–10% … A = 90–100%, scale listed in the same bin order; first 200
items, 198 clean in both runs):
- **The argmax follows the letter, not the bin.** Argmax A (90–100%) for 174/198 (88%), against
  argmax I (80–90%) for 154/198 (78%) in the original order. The argmax bin agrees for only 4.5%
  of items. Mean probability per bin shifts towards whichever bins carry A or I: 90–100% gets
  0.66 reversed vs 0.12 forward, 80–90% gets 0.13 vs 0.55. The model has letter priors (likes A
  and I, avoids H and J) that override the stated mapping.
- **The confidence ranking holds.** Per-item expected confidence correlates at Spearman 0.89
  (Pearson 0.84). AUROC for correctness is 0.799 reversed vs 0.791 forward, a difference of
  −0.008 [−0.046, 0.028]. Mean expected confidence rises from 0.78 to 0.85.
- So the class histogram and per-class accuracies are letter artifacts, while expected confidence
  is robust. **Under reversed letters criterion 1 would fail** (88% in one class).
- The prompt change also alters 12% of the greedy answers (correctness agrees on 97%).

## 2. Pre-answer control: how much of PANL is already present at AC?

Method: stacking (`analyze_preanswer.py`). Each 4,096-dimensional block (AC, PANL) becomes one
score, from a probe whose training-row scores come from an inner grouped CV. An unpenalised
OLS/logistic model then combines the block scores with the 4 log-prob summaries. AC is taken at
the same layer as PANL, at its own best layer, and at layers 4–32 (every 4th) concatenated.
The gains below are paired.

**Confidence (R², PANL layer 19).** PANL alone: **0.747** [0.722, 0.769].

| baseline | baseline R² | + PANL | unique R² of PANL |
|---|---|---|---|
| log-probs | 0.165 | 0.746 | **0.582** [0.550, 0.619] |
| (a) AC, same layer | 0.359 | 0.750 | **0.391** [0.355, 0.431] |
| (a) AC, best layer (18) | 0.384 | 0.751 | **0.368** [0.331, 0.407] |
| (a) AC, layers 4–32 | 0.381 | 0.751 | **0.370** [0.335, 0.408] |
| (b) AC (same layer) + log-probs | 0.405 | 0.749 | **0.344** [0.312, 0.380] |
| (b) AC (best) + log-probs | 0.426 | 0.751 | **0.324** [0.291, 0.359] |
| (b) AC (layers 4–32) + log-probs | 0.422 | 0.750 | **0.328** [0.297, 0.364] |

**Correctness (AUROC, PANL layer 27, the plateau peak).** PANL alone: **0.877** [0.859, 0.893].

| baseline | baseline AUROC | + PANL | AUROC gain from PANL |
|---|---|---|---|
| log-probs | 0.849 | 0.897 | **0.048** [0.036, 0.060] |
| (a) AC, same layer | 0.777 | 0.881 | **0.104** [0.087, 0.121] |
| (a) AC, best layer (29) | 0.787 | 0.882 | **0.095** [0.079, 0.112] |
| (a) AC, layers 4–32 | 0.761 | 0.879 | **0.118** [0.100, 0.138] |
| (b) AC (same layer) + log-probs | 0.861 | 0.897 | **0.037** [0.027, 0.047] |
| (b) AC (best) + log-probs | 0.863 | 0.898 | **0.035** [0.025, 0.045] |
| (b) AC (layers 4–32) + log-probs | 0.859 | 0.897 | **0.038** [0.028, 0.048] |

What this says:
- **Confidence.** About half of what PANL explains about verbal confidence (0.33 of 0.75) is not
  present before the answer and not in the log-probs. The pre-answer state plus log-probs reach
  only about 0.42. Adding PANL takes R² to 0.75, and AC adds nothing once PANL is in (0.751 vs
  0.747). The verbal report is mostly computed after the answer, as paper 1 claims.
- **Correctness.** The picture is different. Pre-answer state plus log-probs already reach AUROC
  0.86. PANL adds a small but CI-clear 0.035–0.038. Most of the correctness information at PANL
  is already present before the answer or in the token probabilities. This matters for the
  thesis's "read the correctness direction directly" step: on this final model the post-answer
  correctness signal adds little beyond log-probs + AC.
- The stacked log-prob baseline gives a larger unique R² (0.58) than the residualised estimator
  in the §5 report (0.49), as expected: the residual method was conservative.

## 3. Second causal test: cross-item activation swap at PANL

`swap_fn`: the recipient's residual at PANL after layer l is replaced by a donor item's cached
PANL residual at the same layer. Expected confidence is read at CC. Terciles of expected
confidence cut at 0.743 and 0.836. 300 distinct recipients per direction. The controls reuse the
same recipients with a same-tercile donor. A self-swap (the recipient's own cached residual) is
**exactly 0** at every layer: the fp16 cache holds bf16 residuals losslessly, so the patch is
exact. Unpatched confidence matches the cached value to 3e-7. Layers 8–18.

![](figures/swap.png)

| (peak layer 14) | shift (SD) | same-tercile control (SD) | paired difference (SD) | share of donor–recipient gap |
|---|---|---|---|---|
| high → low recipient | **+0.48** | −0.03 | **+0.51** [0.45, 0.57] | 22% of a 2.17 SD gap |
| low → high recipient | **−0.20** | −0.04 | **−0.17** [−0.21, −0.13] | 9% of a 2.25 SD gap |

- The effect is position-causal and in the right direction both ways. It peaks at layer 14, the
  same peak as additive steering, and is CI-clear at every layer from 8 to 18.
- **It is asymmetric.** A high-confidence PANL raises a low recipient 2.5× more than a
  low-confidence PANL lowers a high one.
- **It is partial.** At most 22% of the confidence gap moves with the PANL state. CC also reads
  the answer tokens and other positions directly. One position at one layer carries a real but
  minority share.
- Same-tercile donors lower confidence slightly (−0.03 to −0.07 SD): a "foreign PANL" effect from
  the mismatch with the item's own answer.

## 4. Saturation: the 0–100 numeric prompt on the same 2,000 items

The rating is read one token after `Confidence:`, because the tokenizer splits " 85" into "Ġ" +
"85" and every number 0–100 is a single token. The 101 number tokens hold 1.0000 of the mass.

| | letters A–J (§5) | numeric 0–100 |
|---|---|---|
| merged-newline rate (masked) | 9.9% | **21.5%** (429/2,000; `"  \n"` 387) |
| excluded (no newline) | 24 | 34 |
| accuracy | 0.432 | 0.434 |
| class histogram (10% bins of the argmax) | 50–60: 99 · 60–70: 363 · 80–90: 1,477 · 90–100: 23 · other 14 | 90–100: **1,883** · 80–90: 49 · 70–80: 12 · other 22 |
| top-class share (criterion 1: ≤ 0.80) | 0.747 [0.728, 0.768] **pass** | **0.958** [0.948, 0.966] **fail** |
| AUROC, expected conf → correct (criterion 1: > 0.60) | 0.760 [0.737, 0.783] | **0.791** [0.770, 0.811] |
| AUROC, mean log-prob → correct | 0.830 | 0.822 |
| ECE | 0.344 | 0.511 |
| criterion 2: peak R², PANL vs AC | 0.747 (L19) vs 0.384 (L18) **pass** | **0.768** [0.700, 0.823] (L29) vs **0.172** [0.124, 0.226] (L16) **pass** |
| criterion 3: R² log-probs alone; unique R² of PANL | 0.165; 0.494 [0.462, 0.531] **pass** | 0.080; **0.647** [0.567, 0.709] (L29) **pass** |
| rank-normalised target: PANL vs AC R² | 0.749 vs 0.428 | **0.820** [0.801, 0.837] (L19) vs 0.529 |

- The argmax is 95 for 1,386 items and 100 for 459. Expected confidence has a mean of 0.945, a
  median of 0.957 and **skew −5.8**. Its 57 items below 0.8 (2.9%) account for **79% of its
  variance**. That is why the raw-R² CIs are wide and why the raw R² mostly measures whether the
  probe finds the outliers.
- With a rank-normalised target, the graded variation *inside* the 90–100 band is decodable from
  PANL at R² 0.82 with tight CIs. That is higher than for letters, so the numeric scale carries
  *more* decodable confidence information, just compressed into a narrow range.
- Under the numeric prompt the masked items again differ from the rest: confidence 0.956 vs
  0.942 (p = 0.001), accuracy 0.47 vs 0.43.
- The prompt change alters 27% of the greedy answers. Expected confidence ranks items similarly
  across scales (Spearman 0.75 between letters and numeric).

**Choosing a scale.** Neither passes criterion 1 cleanly in every form: letters fail on reversal,
numeric fails on the histogram. Criterion 1's argmax-share test mostly measures token priors.
The argument for numeric:
- Letter priors are a confound that will differ between base and instruct checkpoints. Numeric
  values are ordered, and expected confidence discriminates slightly better.
- The numeric scale decodes better once its skew is handled.

The costs: the merge rate doubles (21.5%), and analyses must use a rank or logit transform of
expected confidence rather than raw R². The recommendation in `S6_PROMPT_OPTIONS.md` is numeric,
with rank-normalised targets. This is your decision.

## Other things that looked off

- **Laptop standby** paused the local analyses for an hour (21:14–22:15). No data was affected.
- **Masked items are systematically different** under both scales: more often correct, slightly
  more confident. Their share also depends on the prompt (9.9% vs 21.5%). In §6 it will depend on
  the checkpoint, so the stage comparison should be reported both with and without them.
