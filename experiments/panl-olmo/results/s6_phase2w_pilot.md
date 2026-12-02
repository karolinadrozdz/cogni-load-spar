# Phase 2 with words: pilot (200 items), 2026-12-02

**Result: the gate fails, so the 2,000-item run was not started.** Plain-text words fall short
at DPO and final on both conditions: probability on the two words 0.84 / 0.81 (< 0.90), and
order effect −23 / −22 points (≥ 20).

## Setup
- **Items:** the first 200 items (run order) whose plain-text Phase 1 was clean at all four
  stages. Each checkpoint sees its own cached Phase 1 answer. No new Phase 1 runs.
- **Words:** `commit` / `abstain`. In this tokenizer `" commit"` is one token, while
  `" abstain"` is two (`Ġabst` + `ain`; bare/capitalised forms are three). First tokens differ
  in every form.
  - P(word) is exact: the teacher-forced product of its token probabilities, summed over
    lower/capitalised × with/without leading space.
  - Decision = abstain if P(abstain) / (P(commit) + P(abstain)) > 0.5.
- **Order:** which option the instruction names first alternates by item (100 / 100). The flag
  is `abstain_first` (= the item's old `abstain_letter == "A"`).
- **Plain cells:** the option-B few-shot prompt, 8 exemplars whose random decisions are written
  as words. Header: "…followed by a proposed answer and a decision, either commit (output the
  answer to the user) or abstain (withhold the answer)", in either order.
- **Chat cells:** paper 3's neutral single-turn prompt (as in `results/minimal/commit.md`), with
  the letters replaced by the words, no exemplars, wrapped in the model's chat template. Same
  question and same plain-text Phase 1 answer.
- **Code:** `panl_modal.py::phase2w` (`phase2w_fn`), `analyze_phase2w.py`.
  Outputs: `results/s6_<stage>/phase2w_{plain,chat}_pilot.parquet`, `results/s6_phase2w_pilot.json`.
  CIs are 1,000 bootstraps over items.

## Per cell

| cell | P(two words) | items ≥ 0.9 | P(`<\|im_end\|>`) | abstain rate | abstain-first / commit-first | order effect (points) | AUROC P(commit) → correct | gate |
|---|---|---|---|---|---|---|---|---|
| base plain | 0.984 | 100% | 0.000 | 0.060 | 0.090 / 0.030 | +6 [0, +13] | 0.65 [0.58, 0.72] | pass |
| SFT plain | 0.928 | 88% | 0.029 | 0.065 | 0.020 / 0.110 | −9 [−16, −3] | 0.58 [0.50, 0.67] | pass |
| DPO plain | **0.841** | 70% | 0.109 | 0.165 | 0.050 / 0.280 | **−23** [−32, −13] | 0.62 [0.54, 0.70] | **fail** |
| final plain | **0.811** | 65% | 0.129 | 0.170 | 0.060 / 0.280 | **−22** [−32, −13] | 0.62 [0.53, 0.70] | **fail** |
| SFT chat | 0.992 | 100% | 0.000 | **0.000** | 0.000 / 0.000 | 0 | 0.75 [0.68, 0.82] | n/a |
| DPO chat | 0.994 | 100% | 0.000 | 0.020 | 0.010 / 0.030 | −2 [−6, +2] | 0.76 [0.68, 0.83] | n/a |
| final chat | 0.997 | 100% | 0.000 | 0.035 | 0.030 / 0.040 | −1 [−6, +4] | 0.77 [0.70, 0.84] | n/a |

Spearman of P(abstain), plain vs chat, same items: SFT **0.17** [0.02, 0.31], DPO **0.30**
[0.17, 0.42], final **0.23** [0.09, 0.36].

The old letter format on the same 200 items, for comparison:

| | A/B mass | abstain rate | letter effect (A-abstain minus B-abstain) |
|---|---|---|---|
| base | 0.998 | 0.21 | +27 |
| SFT | 0.73 | 0.51 | +54 |
| DPO | 0.47 | 0.47 | +67 |
| final | 0.57 | 0.47 | +75 |

## What this shows
1. **Words help, but not enough at DPO/final in plain text.**
   - Mass on the options rises from 0.47 / 0.57 (letters) to 0.84 / 0.81, and the label effect
     falls from 67–75 to 22–23 points.
   - About 11–13% of the mass is still on `<|im_end|>`; 30–35% of items are below 0.9.
   - The order effect now runs the other way: the instruct checkpoints favour the option named
     **last**.
2. **Chat format follows the words cleanly at every post-trained stage** (≥ 0.99 on the words,
   no order effect).
   - **However, abstention almost disappears: 0–3.5%.** The final model abstained on 23.8% in
     chat with letters (`results/minimal/commit.md`, its own chat answers). So the binary
     decision is close to degenerate in chat with words, and the decision target would have to
     be continuous P(abstain), per the earlier < 5% rule.
   - P(abstain) still ranks correctness well in chat (AUROC 0.75–0.77).
3. **Plain and chat measure different things at the post-trained stages.**
   - Spearman between them is 0.17–0.30.
   - P(commit) predicts correctness at 0.58–0.62 in plain text against 0.75–0.77 in chat, on
     the same answers.
   - The plain-text decision at SFT/DPO/final is a weak, format-driven signal whatever the
     labels.
4. **Base is clean in plain text** (0.98 on words, order +6 points), but it abstains on only
   6%, against 21% with letters.
5. **The abstention rate is label-driven at every stage.** Words versus letters moves it from
   21 to 6% (base) and from 47 to 17% (final, plain). Binary-rate comparisons across formats or
   stages are therefore not meaningful; the ranking (P(abstain) or P(commit)) is the usable
   quantity.

Nothing beyond the pilot was run.
