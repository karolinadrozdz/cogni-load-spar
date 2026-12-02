# Text-feature control (final model, chat format, neutral Phase 2)

Question: does PANL still add to predicting the commit decision beyond simple features of the
answer text? `analyze_textctrl.py` writes `textctrl.json`. There are 1,976 items, with CV and
bootstrap grouped by question.

Features of the Phase 1 answer string:
- **length:** answer tokens, words, characters;
- **hedges:** count of 28 hedge words/phrases ("maybe", "probably", "I think", …), and indicators
  for "?", " or ", all capitals, a digit, parentheses;
- **TF-IDF:** word 1–2 grams, turned into one score by a logistic probe fit in inner CV folds,
  stacked like the AC/PANL blocks.

| AUROC | decision (abstain vs commit) | correctness |
|---|---|---|
| length + hedges | 0.560 [0.530, 0.591] | 0.632 [0.607, 0.659] |
| TF-IDF | 0.562 [0.530, 0.592] | 0.563 [0.536, 0.588] |
| length + hedges + TF-IDF | 0.590 [0.559, 0.622] | 0.638 [0.613, 0.665] |
| AC + log-probs | 0.758 [0.732, 0.784] | 0.863 [0.847, 0.881] |
| AC + log-probs + text + TF-IDF | 0.758 [0.732, 0.782] | 0.863 [0.846, 0.880] |
| AC + log-probs + text + TF-IDF + PANL | 0.910 [0.895, 0.924] | 0.898 [0.882, 0.912] |
| **PANL gain over AC + log-probs** | 0.153 [0.128, 0.177] | 0.035 [0.025, 0.045] |
| **PANL gain over AC + log-probs + text + TF-IDF** | **0.152** [0.129, 0.176] | **0.035** [0.025, 0.045] |

- The answer text carries a little signal on its own (0.59 for the decision), but nothing beyond AC +
  log-probs. **PANL's contribution to the decision is unchanged by the text controls.**
- The final model essentially never hedges in its answer: 1 of 1,976 answers contains a hedge
  word, so the hedge features are nearly constant here. They may matter more on the base model.
- Layers: decision AC 20 / PANL 20 (from `commit_metrics.json`); correctness AC 29 / PANL 27
  (from `metrics.json`).
