# PANL on Olmo 3: tracing the post-answer confidence state through post-training

PROJECT_BRIEF §5, the minimal experiment. It asks whether the post-answer-newline (PANL)
confidence cache of Kumaran et al. (arXiv 2603.17839) exists in `allenai/Olmo-3-7B-Instruct`.
Result: [results/minimal/report.md](results/minimal/report.md). Brief vs reality: [NOTES.md](NOTES.md).

## Environment and hardware

- GPU: Modal, one **H100 80GB** per job (no local GPU). The Modal workspace is the active profile
  (`ajavadov99`). It needs a `huggingface` secret. The volumes `panl-hf-cache` (weights) and
  `panl-olmo` (outputs) are created on first use.
- GPU image (pinned in `panl_modal.py`): Python 3.12, torch 2.8.0, transformers 4.57.6,
  accelerate 1.10.1, numpy 2.2.6, pandas 2.3.3.
- Local analysis: the repo's `.venv` (numpy, pandas, scikit-learn, scipy, matplotlib, pyyaml, modal).
- Model and dataset revisions are pinned in `configs/minimal.yaml` (one config per run). All
  seeds are 0, except the hand-check sample (seed 1).

## Reproduce (from `experiments/panl-olmo/`)

```bash
python prepare_data.py configs/minimal.yaml               # data/triviaqa_2000_seed0.parquet
modal run panl_modal.py::pilot                            # step 1: tokenization pilot (50 items)
modal run panl_modal.py::run                              # steps 2-3: behaviour + activations -> volume
modal run panl_modal.py::steer                            # step 5: steering sweep (reads the volume)
modal volume get panl-olmo minimal cache/                 # ~2.7 GB of activations
python analyze.py configs/minimal.yaml                    # steps 2 & 4 -> results/minimal/metrics.json, figures
python analyze_steering.py configs/minimal.yaml           # step 5 -> steering_metrics.json, figure

# follow-ups (results/minimal/followups.md)
modal run panl_modal.py::swap                             # PANL activation swap, layers 8-18
python analyze_swap.py configs/minimal.yaml               # -> swap_metrics.json, figures/swap.png
python analyze_preanswer.py configs/minimal.yaml          # AC / log-prob controls -> preanswer.json
modal run panl_modal.py::run --config configs/letters_rev.yaml   # reversed letters, 200 items
modal run panl_modal.py::run --config configs/numeric.yaml       # 0-100 scale, 2,000 items
modal volume get panl-olmo numeric cache/ && python analyze.py configs/numeric.yaml
python analyze_followups.py                               # per-class, reversed letters, rank R²

# Phase 2 commit/abstain on the final model (results/minimal/commit.md)
modal run panl_modal.py::commit                           # 3 prompt variants, A/B logits
python analyze_commit.py configs/minimal.yaml             # -> commit_metrics.json

# §6 pilot (results/s6_pilot.md): unique questions + option-B exemplars, then 4 cells
python prepare_s6.py configs/s6_pilot_base_numeric.yaml
for c in base_letters base_numeric inst_letters inst_numeric; do
  modal run panl_modal.py::run --config configs/s6_pilot_$c.yaml
  modal volume get panl-olmo s6_pilot_$c/behaviour.parquet results/s6_pilot_$c/
done
python analyze_s6_pilot.py                                # -> results/s6_pilot.json

# text-feature control (final model, chat): results/minimal/textctrl.md
python analyze_textctrl.py configs/minimal.yaml

# §6 stage run (results/s6_stages.md): Phase 1 + plain-text Phase 2 per checkpoint
python prepare_s6.py configs/s6_base.yaml                 # adds Phase 2 exemplar decisions
for s in base sft dpo final; do
  modal run panl_modal.py::stage --config configs/s6_$s.yaml
  modal volume get panl-olmo s6_$s cache/
  python analyze_stage.py configs/s6_$s.yaml              # -> results/s6_$s/stage_metrics.json
done
python summarize_stages.py                                # -> results/s6_stages.json, figures/s6_panl_gains

# Phase 2 with words (commit/abstain), plain + chat; pilot = first 200 items clean at all stages
modal run panl_modal.py::phase2w --tag pilot --n 200      # 7 cells in parallel
python analyze_phase2w.py --tag pilot                     # -> results/s6_phase2w_pilot.json

# §6 decision as continuous P(abstain) with words (results/s6_phase2w.md), all clean items
modal run panl_modal.py::phase2w --tag full --n 0 --cells base:plain,sft:chatfs,dpo:chatfs,final:chatfs,sft:chat,dpo:chat,final:chat
python analyze_stage.py configs/s6_base.yaml words_plain  # likewise <stage> words_chatfs / words_chat
python analyze_ref_letters.py configs/minimal.yaml        # earlier chat-letters run, same metrics
modal run panl_modal.py::phase2w --tag full --n 0 --cells sft:plain   # same-format check
python analyze_stage.py configs/s6_sft.yaml words_plain
python summarize_phase2w.py                               # -> results/s6_phase2w.json, figures/s6_gains_words
for c in "base words_plain" "sft words_plain" "sft words_chatfs" "dpo words_chatfs" "final words_chatfs"; do
  python analyze_stage.py configs/s6_${c% *}.yaml ${c#* } preds   # OOF predictions at the stored best layers
done
python stage_diffs.py                                     # paired stage differences -> results/s6_stage_diffs.json
```

Probes use 5-fold CV grouped by question (TriviaQA repeats questions), and CIs bootstrap over questions.

## Layout

- `panl/common.py`: prompt, grader (TriviaQA's official normalisation, exact match), positions.
  This is pure Python.
- `panl_modal.py`: the GPU jobs. Answer decoding is greedy and masks merged-newline tokens (see
  the report). Residuals are captured with forward hooks: slot 0 is the embeddings, slot l the
  output of decoder layer l, with no final norm.
- `analyze.py`, `analyze_steering.py`: every number and figure, from cached outputs only.
