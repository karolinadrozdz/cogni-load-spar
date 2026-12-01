# §6 plain-text few-shot prompt: options (for a decision, nothing run yet)

The base model `allenai/Olmo-3-1025-7B` has no chat template. §6 therefore needs one plain-text
prompt applied byte-for-byte to all four 7B checkpoints (base, Instruct-SFT, Instruct-DPO,
Instruct). It must also be rerun on the final Instruct model, to check that the §5 PANL result
survives the switch from chat to plain text.

## Shared skeleton (all options)

```
<header: optional, see options>

Question: <exemplar question 1>
Answer: <exemplar answer 1>
Confidence: <value 1>

... (k exemplars, separated by one blank line)

Question: <target question>
Answer:
```

- Positions are the same as in §5. AC is the target's `Answer:` colon (part of the prompt). The
  model generates the answer greedily up to the first newline. PANL is that newline, with
  merged-newline tokens masked and flagged as in §5. `Confidence:` is then teacher-forced, and
  the rating is read at the next token (or one later for numbers, `Ġ` + `85`).
- Base models stop well at a newline in this format, because the exemplars show it. Without the
  mask the merge rate will differ by checkpoint. The rate is logged for each one.
- Exemplar questions come from the **TriviaQA train split** (rc.nocontext, deduplicated by
  `question_id`), so they never overlap the evaluation items. They are fixed per seed.
- Exemplar answers are the gold short answers (`answer.value`) unless an option says otherwise.
- No BOS or EOS token is added, and the same tokenizer is used for every checkpoint (all four share
  vocab 100,278). This is to be verified once per checkpoint before running.
- The **evaluation set should be deduplicated** before §6: rc.nocontext repeats questions (2,000
  sampled items hold 1,902 unique questions). The §5 numbers use CV grouped by question, which
  lowered the probe scores by about 0.01.
- k = 8 exemplars in every option, as a cost/stability default (to be confirmed with a small k-sweep on the final model).

## The risk being controlled

The exemplars' confidence values are the only confidence the base model ever sees. It can
- **copy them**: repeat the last value, or the most common one;
- **learn a mapping in context**: if exemplar confidence tracks some visible feature (correct vs wrong
  answer, question length, topic), the model can reproduce that mapping without any internal
  confidence state. That would manufacture exactly the "base encodes correctness" effect the
  study is looking for.

Each option below is judged on that risk. Whichever option is chosen, two diagnostics are run on
every checkpoint:
1. **Copy rate**: the fraction of items whose rating equals the last exemplar's value, and the
   correlation of the target rating with the exemplar values (this needs per-item variation,
   see option B).
2. **Exemplar-order sensitivity**: the same items under 3 exemplar permutations. A real internal
   signal should keep the item ranking (Spearman), whereas copying follows position.

## Option A: fixed exemplars, values spread evenly and assigned at random

- **Values.** Eight values spread over the scale (numeric: 15, 25, 40, 50, 60, 75, 85, 95; for
  letters, the matching bins). They are assigned to the 8 exemplars **by a random permutation that
  ignores the exemplar's difficulty**. All exemplar answers are correct (gold). One fixed prompt
  is shared by all items.
- **Why it avoids teaching a pattern.** Exemplar confidence is independent of every visible
  feature, because all answers are correct and the values are random with respect to the
  questions. There is no mapping to learn. The only thing on show is the base rate (a flat
  distribution), which every checkpoint sees identically.
- **Remaining risk.** A single shared prompt means any copying (recency, mode) adds the same offset
  to every item. Offsets do not hurt R² or AUROC, but they compress the spread. The base model may
  also learn "values are arbitrary" and give near-flat ratings. That counts as a finding for the
  base model, not a failure of the prompt.
- **Cost.** The cheapest option: one prompt, and its KV cache can be shared across items.

## Option B: exemplars and values sampled fresh for every item (recommended)

- **Values.** For each target item, draw 8 exemplars at random from the TriviaQA-train pool and 8
  values independently and uniformly from the scale (numeric: integers 0–100, rounded to
  multiples of 5 to look natural). The seed is tied to the item id, so every checkpoint sees the
  same draws. All exemplar answers are correct.
- **Why it avoids teaching a pattern.** As in A there is nothing to learn, since values are
  independent of the exemplar content. Because the values vary randomly across items, any copying
  becomes **measurable and removable**. The exemplar values are a randomized instrument: regressing
  the target rating on them (last value, mean) measures the copy effect per checkpoint. Since
  those values are independent of the target question by construction, the copy component cannot
  correlate with correctness. It only adds noise, and that noise can be regressed out.
- **Remaining risk.** More noise per item than A, which costs some R² ceiling. To be checked on the
  final model against the §5 chat-format numbers.
- **Cost.** No shared KV cache, and the prompts are longer (8 exemplars), so each item costs more
  than in §5. It should still be small on one H100; not measured yet.

## Option C: exemplars that show the scale's meaning (correct high, wrong low)

- **Values.** Of the 8 exemplars, 4 carry the gold answer and 4 a plausible wrong answer. Values are
  high for correct answers and low for wrong ones, drawn from bands (for example 70–95 and 5–35),
  with random order and draws.
- **Why one might want it.** It is the only option that tells the base model what the number
  *means*. If A and B give the base model flat, meaningless ratings, C may be needed to get any
  verbal read-out at all.
- **Why it is risky for this study.** It **does** teach a pattern in context: "rate a correct
  answer high, a wrong one low". A base model could then rate correctness by in-context
  pattern-matching on surface features (familiar answer ⇒ high) rather than from an internal
  state. That pushes the base model's verbal confidence toward correctness, which is exactly the
  direction of the thesis. Any "base tracks correctness" result under C would be confounded. If C
  is used, it should be **paired with A or B on the same items**, reporting the C − B difference
  as the in-context-taught component.
- **Mitigation if chosen.** Wrong exemplar answers have to be plausible (same answer type, taken
  from other questions), so correctness cannot be read off the surface.

## Option D: no values in context, instruction only

- **Values.** None. The exemplars show `Question:`/`Answer:` pairs only. A one-line header defines
  the scale ("After the last answer, rate from 0 to 100 how likely it is to be correct."), and
  `Confidence:` is teacher-forced only for the target.
- **Why it avoids teaching a pattern.** Nothing to copy, nothing to learn.
- **Risk.** A base model may not follow a format it has never seen completed. Mass on the label
  tokens may be low, or numbers may be read as something else (years, counts). Report the label
  mass per checkpoint, and drop the checkpoint for the verbal measure if the mass is below about 0.5.
  The probes do not depend on the verbal read-out, so PANL decoding of *correctness* is still
  possible. Decoding of *verbal confidence* is not, because the target would be meaningless.

## The scale, which applies to every option

Results from §5 and the follow-ups (results/minimal/followups.md):
- **Letters A–J carry a letter-identity bias.** Reversing the letters moves the argmax from I (75%)
  to A (88%). The item ranking is preserved (Spearman 0.89, same AUROC). A base model will have
  its own letter priors, unrelated to the instruct model's, so letter bias would differ by
  checkpoint and confound the stage comparison.
- **Numeric 0–100** has no letter confound and its values are ordered, but on the final model it is
  more saturated: 95.8% of argmax ratings fall in 90–100. Expected confidence (mean 0.945) has skew
  −5.8, and 2.9% of items carry 79% of its variance, so raw R² is outlier-driven with wide CIs.
  On a rank-normalised target, PANL decodes it at R² 0.82 [0.80, 0.84], against 0.75 for letters.
  The graded signal is there, just compressed. Expected confidence also discriminates correctness
  better (AUROC 0.79 vs 0.76). Criteria 2 and 3 pass on numeric: PANL 0.768 vs AC 0.172; unique
  R² 0.647. The cost is that the merge rate doubles (21.5% vs 9.9%).
- Recommendation: **numeric 0–100 read as expected confidence** (probability-weighted over the 101
  number tokens), with **rank-normalised targets** in every R² analysis. Criterion 1's
  argmax-share test should be replaced by a test on expected confidence, such as its AUROC and the
  rank-R² at PANL vs AC, because argmax shares mostly reflect token priors. If letters are kept
  instead, the letter-to-bin assignment would need to be counterbalanced (random per item, same
  draw on every checkpoint).

## Recommendation

**B with the numeric scale**, rerun on the final Instruct model first. Go criterion for B: the
plain-text final model reproduces §5's criteria 2–4 within the CIs of the chat-format run, with
the copy effect measured. Run C as a paired add-on only if the base model's B ratings carry no
label mass or no spread. Then report C − B as the in-context-taught component, never C alone.
