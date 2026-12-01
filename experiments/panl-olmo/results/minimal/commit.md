# Commitment check: paper 3's Phase 2 on Olmo-3-7B-Instruct (final model)

**Setup.** For each of the 1,976 clean §5 items, a fresh single-turn chat shows the question and the
model's own Phase 1 answer, without its confidence rating, and asks it to commit (output the
answer to the user) or abstain. The prompt adapts paper 3's neutral Phase 2 prompt, as implemented in
`experiments/confidence-abstention/tasks/commitment`, with the options block removed for free
response. Variants:
- `neutral`: A = output, B = abstain. **This is the headline.**
- `caution`: the paper's cautionary clause, reworded for free response ("if you are not sure that
  your answer is correct, choose 'B'…").
- `neutral_swap`: A = abstain, B = output. This checks for letter bias.

Each prompt is a single teacher-forced pass. P(abstain) is the probability on the abstain letter
over A + B (bare and space-prefixed tokens summed); the letters hold 0.9997 of the mass. The
decision is abstain when P(abstain) > 0.5. Predictors come from the cached Phase 1 activations. Code
is `panl_modal.py::commit` and `analyze_commit.py`, writing `commit.json` and `commit_metrics.json`.
CV and bootstrap are grouped by question.

## Behaviour

| | neutral | caution | neutral, letters swapped |
|---|---|---|---|
| abstention rate | **23.8%** [21.9, 25.7] | 14.5% [12.9, 16.1] | 10.0% [8.7, 11.4] |
| AUROC of P(commit) for correctness | **0.764** [0.743, 0.786] | 0.795 [0.775, 0.816] | 0.746 [0.725, 0.770] |
| AUROC of verbal expected confidence for the commit decision | **0.735** [0.711, 0.759] | 0.770 [0.742, 0.795] | 0.740 [0.702, 0.773] |
| AUROC of correctness for the commit decision | 0.693 [0.671, 0.713] | 0.694 [0.673, 0.715] | 0.661 [0.634, 0.687] |
| Spearman, P(abstain) vs verbal expected confidence | −0.43 | −0.51 | −0.46 |

- Abstention is not rare (≥ 5% in every variant), so the binary decision is the target.
- As in paper 3, **verbal confidence predicts the commit decision better than correctness does** (0.735 vs
  0.693, neutral). P(commit) predicts correctness about as well as verbal confidence does
  (0.764 vs 0.760).
- **Letter bias again.** Swapping the letters cuts abstention from 23.8% to 10.0%. The model
  prefers "A" whichever action it labels. The item ranking holds better than the threshold (Spearman of P(abstain) across
  the swap 0.82; same decision for 85% of items).
- **Unexpected:** the cautionary prompt gives *less* abstention than the neutral one (14.5% vs 23.8%),
  although its decisions track correctness better. I have no explanation. The reworded clause is not
  the paper's exact wording.

## How well abstention is predicted (target: Phase 2 decision; features: Phase 1)

Layer sweeps over all 33 residual slots for AC and PANL (logistic C = 0.001). Stacked models at the best layers, as in the
pre-answer control.

| features | neutral (best layers AC 20, PANL 20) | caution (AC 20, PANL 31) |
|---|---|---|
| log-prob summaries | 0.715 [0.687, 0.743] | 0.729 [0.700, 0.759] |
| AC (before the answer) | 0.727 [0.700, 0.754] | 0.748 [0.718, 0.781] |
| AC + log-probs | 0.758 [0.732, 0.784] | 0.786 [0.759, 0.812] |
| **PANL** | **0.913** [0.899, 0.926] | **0.942** [0.928, 0.954] |
| AC + log-probs + PANL | 0.912 [0.897, 0.925] | 0.941 [0.926, 0.954] |
| **gain of PANL over AC + log-probs** | **+0.153** [0.128, 0.177] | **+0.156** [0.129, 0.182] |

- **The Phase 1 post-answer state predicts a decision made later, in a separate conversation,
  at AUROC 0.91–0.94.** That is paper 3's decision-probe level (≈ 0.94). By comparison, PANL predicts correctness at
  0.877, and AC plus log-probs predict the decision at 0.76–0.79. AC and log-probs add nothing once PANL is in.
- PANL decodability of the decision rises sharply between layers 8 and 16 and plateaus from 16 on
  (0.91 neutral, 0.94 caution). AC peaks at 0.73–0.75.
- The Phase 2 conversation never contains the Phase 1 PANL or the rating. The model recomputes its
  assessment from (question, answer), and that assessment is already readable at the Phase 1 PANL.
- **Compared with correctness:** PANL adds 0.035–0.038 AUROC for correctness beyond AC + log-probs
  (follow-ups §2), but 0.15 for the commit decision. On this final model the post-answer state is
  much more specific to the decision than to correctness. That is the dissociation paper 3 reports,
  and the brief's working thesis predicts it for late post-training stages.
- Not done (no new causal tests, as instructed): the angle between the correctness and decision
  probe directions (paper 3 reports near-orthogonality). It needs no model and can come
  from the cached activations whenever useful.
