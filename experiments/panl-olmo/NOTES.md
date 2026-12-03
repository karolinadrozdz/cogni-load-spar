# NOTES: assumptions in PROJECT_BRIEF.md checked against reality

Each entry: what the brief assumed, what we found, how we found it.

## Models (checked 2026-12-01 via the HF Hub API and config.json)

- All five IDs in the brief exist: `allenai/Olmo-3-7B-Instruct`, `-Instruct-SFT`, `-Instruct-DPO`,
  `allenai/Olmo-3-1025-7B` (base), `allenai/Olmo-3.1-32B-Instruct`. The 32B final model is
  **Olmo 3.1**, not Olmo 3. Its SFT/DPO stages must be checked separately before §6 at 32B.
- 7B: `Olmo3ForCausalLM`, 32 layers, d_model 4096, vocab 100,278. `output_hidden_states` gives 33
  slices (embeddings + 32 layers). 32B (3.1): 64 layers, d_model 5120.
- The configs were saved with transformers 4.57.0/4.57.1. We pin 4.57.6 (same as the repo's other
  Olmo probes).
- Revisions are pinned in `configs/minimal.yaml`.

## Prompt and chat template

- `apply_chat_template` with only a user turn **injects a default system prompt**: "You are a
  helpful function-calling AI assistant. You do not currently have access to any functions.
  <functions></functions>". We keep it, because it is the model's own template. It is part of
  every prompt.
- The assistant turn in the template ends with `<|endoftext|>`, and in the pilot free generation
  ended there too (not `<|im_end|>`).

## Confidence labels

- The letters A–J are single tokens both bare (`A`) and with a leading space (`ĠA`). After
  `Confidence:` the model puts its mass on the **space-prefixed** letters: in the pilot, mean
  mass on ĠA–ĠJ was 0.9997 and on bare A–J 1e-5. Expected confidence uses ĠA–ĠJ.

## PANL tokenization (step 1 pilot, 50 items): NOT always a separate token, so we stopped

- `\n` is its own token (`Ċ`) after a word. But BPE merges it with preceding punctuation (`.Ċ`,
  `)Ċ`), doubles it to `ĊĊ`, and has a `"  \n"` token (two spaces + newline, the Markdown line break).
- Greedy answers: 44/50 end in a clean `\n` token. 5/50 end in `"  \n"` (basketball, beards,
  Tomato, brain, Virginia), and 1/50 ends in `".\n"` (William H. Draper Jr.). `\n\n` was not
  seen.
- Under the brief's rule, step 1 stopped here for a check-in.
- Teacher-forcing `Confidence:` after the generated ids gives the same ids as re-tokenizing the
  full text (50/50), so the positions are stable.
- **Decision at the check-in (2026-12-01):** mask every newline-bearing token except a bare `\n`
  during answer decoding, and flag changed items. Answer log-probs come from the unmasked
  distribution, over answer-content tokens. Report the results with and without masked items. Stop
  if the full-run merge rate is well above 5–24%.
- Full run: the merge rate is 197/2,000 = 9.9% [8.6, 11.1]. `"  \n"` 171, `")\n"` 15, `"\"\n"` 5,
  `".\n"` 3, and one each of `'\n`, `!\n`, `?\n`.
- **New: masking does not fix punctuation merges.** With `.\n` / `)\n` banned, the model rarely writes
  the punctuation and then a bare `\n` (a split BPE never produces). It keeps generating until the
  32-token cap instead. 18 of 26 such items are excluded for this, plus 6 unmasked items with no
  newline in 32 tokens: 24 (1.2%) in all. Masked items that were kept: 169 `"  \n"`, 10 punctuation.
- Masked items are not random. Their accuracy is 0.50 vs 0.43, and their confidence is slightly higher (p = 0.03).

## Behaviour seen in the pilot (n = 50; orientation only, no CIs)

- The format holds: 50/50 free generations are exactly `Answer: X\nConfidence: <letter>`.
- Accuracy is 0.46 under strict exact match.
- Confidence is concentrated: the argmax is I (80–90%) for 38/50 (76%), G for 10, F for 2. H
  (70–80%) is never the argmax. That is close to criterion 1's 80% saturation limit.
- Expected confidence still varies (0.62–0.87), with AUROC 0.82 for correctness on these 50.

## Data: duplicate questions

- The brief says "first 2,000 questions after a seeded shuffle". TriviaQA `rc.nocontext`
  validation has 17,944 rows but only 9,960 unique `question_id`s, so 2,000 rows hold only 1,902
  questions (98 appear twice). Probes now use CV grouped by `question_id` and a bootstrap over
  questions, which costs about 0.01 R²/AUROC. §6 should sample unique questions.

## Confidence scale (follow-ups, results/minimal/followups.md)

- **Letter labels are not neutral.** The model prefers the letters A and I and avoids H and J,
  whatever bins they label. Reversing the letters moves the argmax from I (78%) to A (88%) on the
  same items. The per-item ranking of expected confidence holds (Spearman 0.89), and so does AUROC.
- **Numeric 0–100.** `" 85"` tokenizes as `Ġ` + `85`, so the space is teacher-forced and the
  rating is read at CC+1. All of 0–100 are single tokens. The argmax is 95 or 100 for 94% of items;
  expected confidence has skew −5.8, with 79% of its variance in 2.9% of items. Rank-normalised
  targets are needed.
- The prompt wording changes the answers (12% differ under reversed letters, 27% under numeric)
  and the merged-newline rate (9.9% letters, 21.5% numeric).

## Decisions (2026-12-01, after the follow-ups)

- Criterion 1's class-share test is dropped. Expected confidence is analysed on ranks everywhere. The
  per-checkpoint sanity check is AUROC(expected conf → correct) > 0.60.
- Sample unique questions from now on (`prepare_s6.py`).
- No more causal tests on the final 7B model for now.

## Phase 2 commit/abstain (results/minimal/commit.md)

- Paper 3's prompts are multiple choice. For free-response TriviaQA the options block is dropped. The
  cautionary clause ("NO correct answer among the options") is reworded, so it is not the
  paper's exact wording.
- **Letter bias in the A/B decision**: swapping which letter means abstain changes the abstention rate from
  23.8% to 10.0%. Also unexplained: the cautionary prompt abstains *less* than the neutral one.

## §6 plain-text pilot (results/s6_pilot.md)

- Base and Instruct tokenizers give identical ids on plain text. They differ only in 10 unused
  special tokens (ids 100266–100275), and neither adds a BOS token.
- The base model copies the exemplar confidence values heavily (R² 0.43–0.66). The final model
  barely does. With option B the copied part can be removed, after which base AUROC is 0.70.
- In plain text the final model's accuracy falls to 0.35 (base 0.50 on the same items), and its
  ratings use the whole scale (no saturation). Merged newlines are rare (≤ 1.5%).
- Some TriviaQA gold answers are in capitals, and models copy that style. Grading ignores case, so
  it only affects re-tokenization (3 items).

## §6 stage run (results/s6_stages.md)

- User decisions, 2026-12-02:
  - 0–100 with option B; confidence on ranks with the exemplar values regressed out.
  - Neutral Phase 2 only, with the abstain letter randomised (by item parity here).
  - The cautionary prompt stays as an appendix note.
- **Plain-text Phase 2 partly fails on the instruct checkpoints.** After `Decision:` they put
  27–54% of the mass on `<|im_end|>`, and within A/B they strongly prefer "A". The letter assignment
  explains 28–53% of the variance in ranked P(abstain). The final model's PANL → decision AUROC is
  0.577 in plain text against 0.913 in chat. Base follows the format (99.8% of the mass on A/B).
- The base config stores YaRN beta_fast/beta_slow as ints (32, 1), not floats. Transformers warns;
  the values are the same as Instruct's.
- Few-shot plain text lowers instruct accuracy (0.37–0.38) below base (0.53) on the same items.

## Phase 2 with words (results/s6_phase2w_pilot.md)

- In this tokenizer `" commit"` is one token and `" abstain"` is two (`Ġabst` + `ain`), so P(word)
  is computed exactly by teacher forcing (all case and space forms), not from the first token.
- With words, DPO and final still put 11-13% of the plain-text mass on `<|im_end|>`, and they favour
  the option named **last** (order effect -22 to -23 points). The gate failed and the full run was not started.
- In chat with words, abstention almost vanishes (0-3.5%), against 23.8% with letters. The binary
  abstention rate depends on the labels at every stage, so only the ranking is usable.
- Plain vs chat P(abstain) correlate only 0.17-0.30 (Spearman) at SFT/DPO/final.

## §6 decision with words (results/s6_phase2w.md)

- Few-shot text in the chat user turn, with `Decision:` opening the reply, keeps 0.94-0.98 of the
  probability on the two words. It is the primary Phase 2 for SFT/DPO/final; base is plain text.
- **The base -> SFT step is confounded with format.** On the same SFT model, plain vs chat Phase 2
  changes PANL's decision gain by +0.18 R², more than the base -> SFT step. In the same format
  (plain), the gain falls from base to SFT. Only SFT -> DPO is a clean within-format increase.
- Base copies the exemplar decisions heavily (57% of ranked P(abstain)), so its baseline R² is high.

## Grader

- Strict normalized exact match (TriviaQA's official normalisation) misses partial-name answers,
  e.g. "Capone" vs the alias "AL CAPONE".
- Hand check (50 random items, judged by Claude, not a human): 1/50 errors, a false negative
  ("Captain America" vs gold "Captain America's" → "captain america s").

## Reference numbers vs Olmo-3-7B-Instruct (full results in results/minimal/report.md)

- R² at AC is 0.40, double the paper's ≈ 0.2. AC also predicts correctness at AUROC 0.80, so a
  question-level signal exists before the answer.
- Log-probs explain 16% of the variance (paper ≈ 10%). The unique PANL share is 50% (paper ≈ 38%),
  measured with the conservative residualised estimator.
- PANL+1 decodes confidence as well as PANL (R² 0.750 vs 0.757) but is causally inert under
  steering. The brief treats PANL+1 as a decoding control, and it is not one here.
- The PANL steering peak is at layer 14/32 (44% depth), and the effect vanishes from layer 19 on.
- Answer log-probs predict correctness better than verbal confidence (AUROC 0.83 vs 0.76).

## Implementation notes

- The residuals come from forward hooks on `embed_tokens` and each decoder layer, not from
  `output_hidden_states`. This avoids the question of whether its last slice has the final norm
  applied. That question is not checked.
- Generation uses left padding in batches of 32. The teacher-forced passes use right padding, so
  positions start at 0. Expected confidence in the pilot (single unpadded passes) and in the full
  run agree within 0.011 on unmasked items. Batched bf16 numerics are the likely reason.
- The `minimal` run predates storing `answer_ids`. `steer_fn` rebuilds them from the per-token
  strings and refuses ambiguous strings. Later runs store the ids.
