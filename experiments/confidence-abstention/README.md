# Confidence → abstention under reasoning (Kumaran et al. 2026, reasoning-on extension)

Runs the paper's Phase 0/1/2/4 + verbal-confidence pipeline on Qwen3 and Olmo 3 checkpoints with thinking
on, via vLLM on Modal. Prompts, option shuffle, logprob readout and CSV schema are the paper's
(OSF `resw4`, `Confidence_Drives_Abstention_Notebook.ipynb`); `data/README-osf.md` is their README.

**Other experiments on the same checkpoints:** the runner is task-agnostic (`--task`, default `confidence_abstention`).
`TASKS.md` explains how to add a task (worked example: `--task short_answer`), what is reusable (the Olmo-3 32B checkpoint
list, the cached-weights volume, prefetch, batch launching, sweep statistics), the design rules and the costs.

## Files
- `abstention_modal.py` — the runner and tasks (`main`), the in-trace probe (`checkpoints`), the probe's
  start-checkpoint format check (`start_format`) and weight prefetch (`prefetch`); see docstring for all flags
- `prompts.py` — the paper's prompts, option arrangement, answer parsing and digit readout, the `phases.csv` row, and the
  model-format conventions (chat-template rendering per `--thinking` mode, think block, digit tokens); shared by the
  harness, the steering stages and local scripts
- `stats.py` — AUROC, bootstrap CIs, paired differences, Newton logit, ideal abstention rule (analysis scripts)
- `runs.py` — which run tag is which checkpoint, and the run sets the cross-run analyses read (see "Adding a model")
- `TASKS.md` — adding a task; reusable infrastructure; checkpoint list and costs
- `data/short_answer_questions.csv` — items for the `short_answer` example task
- `analyze.py` — the paper's two headline tests on one run directory; `--phase4`: instructed-threshold (Phase 4)
  analysis of the Instruct `-p4` runs (`specs/READOUT-SPEC.md`, writes `results/sweep/phase4_instruct*`)
- `analyze_checkpoints.py` — analysis of the in-trace confidence checkpoints (below)
- `analyze_sweep.py` — headline measures across checkpoints of one training run, with paired bootstrap CIs
  for adjacent checkpoints; `--entropy` (`specs/ENTROPY-SPEC.md` Experiment A, `results/sweep/entropy_behaviour.csv`) and
  `--readout` (`specs/READOUT-SPEC.md` Experiment 1, `results/sweep/readout_{instruct,think}*.csv`)
- `entropy_kl.py`, `test_entropy_kl_local.py` — next-token KL between two checkpoints at matched contexts
  (`specs/ENTROPY-SPEC.md` Experiment B; `modal run --detach entropy_kl.py::main --pair <pair>`, then
  `python entropy_kl.py summarize`)
- `sweep_batches.tsv`, `run_batch.sh` — the Olmo-32B PopQA sweep as launch lines; `./run_batch.sh <n>` launches batch `n`
  (client output in `logs/<tag>.log`)
- `analyze_length.py` — trace length vs correctness, abstention and difficulty across runs
  (writes `results/sweep/length_*.csv`)
- `reparse.py` — re-parses post-think answers of every `results/<tag>/phases.csv` with the current `parse_answer`
- `borrow_base.py` — gives a Phase-2-only run the Phase 0/1 rows and `verbal.csv` of its base run
- `trace_labels/` — LLM-judge labelling of traces (below; `specs/TRACE-CLASSIFICATION-SPEC.md`)
- `steering_modal.py`, `build_vector.py`, `analyze_steering.py`, `test_steering_local.py` — confidence steering
  (below; `specs/STEERING-SPEC.md`)
- `STEERING.md` — how to rerun our steering paradigm (V_transfer, three calls, Runs A and B) on any Olmo-3 32B Think
  checkpoint; the vector is `data/vectors/olmo-3.1-32b-instruct-transfer.pt`
- `data/phase0_questions.csv`, `data/phase1_questions.csv` — the paper's calibration / main sets
  (SimpleQA 4-way MCQ with foils; `choice_1` is ground truth, shuffled at runtime with seed 1042)
- `data/popqa_phase{0,1}_questions.csv` — PopQA in the same format (`--questions popqa`), built by
  `build_popqa_mc.py`: 100 items per subject-popularity decile per file, two same-relation foils and one
  foil from another relation type; extra columns `s_pop`, `prop`

## Run
```
modal profile activate spar-f26          # shared workspace
pip install -r requirements.txt          # local scripts; GPU-side deps are in the Modal images

# 1. quick early signal (~1 H100, phases 0/1/2 + verbal on 200 questions)
modal run --detach abstention_modal.py::main --model Qwen/Qwen3-30B-A3B-Thinking-2507 --thinking native --n 200

# 2. paper-matched model, always thinks (80B bf16: --gpu H200:2 or H100:4)
modal run --detach abstention_modal.py::main --model Qwen/Qwen3-Next-80B-A3B-Thinking --thinking native --gpu H200:2

# 3. hybrid: same weights, thinking off (paper's regime) then on
modal run --detach abstention_modal.py::main --model Qwen/Qwen3-8B --thinking off --phases 0,1,2,4
modal run --detach abstention_modal.py::main --model Qwen/Qwen3-8B --thinking on  --phases 0,1,2,4

# fetch + analyse (analysis.json is also computed inside the container at the end of the run)
modal volume get abstention-results <tag> results/
python analyze.py results/<tag>
```
The file has several entrypoints, so Modal needs the explicit `::<name>` form. Every entrypoint spawns its GPU
function and returns; `--detach` keeps the app, and so the run, alive after the client exits.

Olmo 3 checkpoints (HF branches via `--revision`):
```
# base / pretraining checkpoint: no chat template, 4-shot completion, digit + cloze readouts, phases 0/1
modal run --detach abstention_modal.py::main --model allenai/Olmo-3-1125-32B --revision stage1-step62000 --thinking base --gpu H200
# Think checkpoint (the template opens <think>); Instruct checkpoints use --thinking off
modal run --detach abstention_modal.py::main --model allenai/Olmo-3.1-32B-Think --revision step_1100 --thinking native \
    --budget 8192 --max-model-len 12288 --gpu H200
```
`--thinking base` skips Phase 2 and the verbal pass unless `--base-phase2-verbal`; its exemplars are four Phase 0
items, one per answer position (none answers 5), and those items are left out of Phase 0 scoring.
`--k-samples N` adds N-1 sampled Phase 1 answers per question (`k_answers`, `consistency` = share of the modal answer).
`<tag>` is printed at the end of a run (`<model>_<thinking>_n<N>_<timestamp>`); `--tag` sets it.
Set `ABSTENTION_RESULTS_VOLUME=<name>` to write to your own volume in the shared workspace.

## Overnight run + hand-off
```
# launcher: --detach keeps the job running after this terminal/laptop goes away; fix the tag
modal run --detach abstention_modal.py::main --model Qwen/Qwen3-30B-A3B-Thinking-2507 --thinking native \
    --n 1000 --tag overnight-30b-thinking
modal app logs confidence-abstention      # progress, any time, from any machine in the workspace

# receiver (needs a Modal token for spar-f26 and `pip install -r requirements.txt`):
./handoff.sh overnight-30b-thinking       # waits for params.json, pulls results/<tag>/, runs analyze.py
```
`params.json` is written last, so its presence in the volume means the run is complete.
Everything the analysis needs is in `results/<tag>/` (`phases.csv`, `verbal.csv`, `analysis.json`,
`params.json`); the raw reasoning traces are in the `reasoning` column of both CSVs.

## In-trace checkpoints
The main run reads the answer-digit distribution after the trace has finished. This reads it *during* the trace.
```
modal run --detach abstention_modal.py::checkpoints --tag 80b-thinking --gpu H200:2   # needs <tag>/phases.csv in the volume
modal volume get abstention-results 80b-thinking results/
python analyze_checkpoints.py results/80b-thinking
```
Options: `--phases 1,2`, `--every 256`, `--max-checkpoints 20`, `--n 0` (0 = all questions), `--model ""` (override the model in `params.json`).
`modal run --detach abstention_modal.py::start_format --tag <tag> --gpu H200` (after `checkpoints`) writes
`<tag>/start_format.csv`: the digit mass of the `start` checkpoint and whether answer prefixes
(`--prefixes "Answer: |The answer is "`) restore a digit-first answer. `--kinds all --n-traces 200` does the same at every
checkpoint of 200 sampled traces per phase (seed 0) and writes `<tag>/start_format_all.csv` / `.json` (summary by frac bin and kind).

**What the probe does.** For every complete (non-truncated) trace in `phases.csv`, it cuts the trace after the
first k tokens, appends `\n</think>\n\n` and reads the digit logprobs of the next token ("if you had to answer
now"), exactly as the main run does. Checkpoints (`kind`): `start` (empty trace), `fixed` (every `--every` tokens),
`marker` (just before a backtrack word: wait, actually, hmm, hold on, let me recheck/reconsider/rethink/double-check/think again,
on second thought, "no,") and `end` (full trace). Of the `--max-checkpoints` slots, two go to `start`/`end`, half the
rest to evenly spaced `fixed` points and the remainder to markers thinned evenly along the trace, so clustered markers
cannot take every slot (default 20 → about 9 fixed + 9 markers per trace).

`specs/TRACE-CLASSIFICATION-SPEC.md` is the companion no-GPU analysis: label traces as re-solve-and-compare vs
judge-without-re-solving, and cross-check the labels against the checkpoint trajectories (`trace_labels/` below).

**Caveat.** Closing `</think>` mid-trace is out of distribution: the model never saw a think block cut there, so a
forced answer need not equal what it would have answered. The `end` checkpoint is the check: the forced answer
with the whole trace should equal the run's `final_answer` (`sanity` in the analysis, flagged below 0.95). Only
trust the mid-trace readings if it passes.

**`checkpoints.csv`** (one row per checkpoint): `phase, question_index, checkpoint_idx, token_pos` (trace tokens before the
probe), `trace_tokens, frac` (`token_pos / trace_tokens`), `kind, marker, forced_answer` (argmax digit), `prob_forced`
(its softmax probability over the valid digits), `prob_1..prob_5` (5 is NaN in Phase 1), `prob_final` (probability of the
run's final answer), `matches_final`, plus `final_answer, is_correct, is_nota, gt_position` copied from `phases.csv`.
`checkpoints_params.json` records the settings and counts by kind.

**`checkpoints_analysis.json`**: `sanity`; `before_backtrack` (`prob_forced` and its change at `marker`
vs `fixed` checkpoints, overall and by `frac` quartile); `trajectory_predicts_outcome` (AUROC of `min_prob, mean_prob,
n_answer_changes` for `is_correct` / `is_nota`, with the post-trace `prob_final` as
baseline; raw AUROC, below 0.5 means the feature runs the other way).

## Trace labelling (`trace_labels/`, no GPU)
Labels each trace RESOLVE / JUDGE / MIXED / OTHER (`specs/TRACE-CLASSIFICATION-SPEC.md`). The judges are Claude Code
subagents, run by `trace_labels/judge_workflow.js` through Claude Code's Workflow tool (not an API script): two Sonnet
judges per batch, one with `rubric_a.md` and one with `rubric_b.md`; batches of 5–10 traces, ids a judge drops are
re-done one trace per call; every item where the two kinds differ goes to a per-item Sonnet tiebreak with both judges'
labels shown. Pass `note` in the workflow args for runs that need an extra instruction (the reframed Phase-2 runs:
`judge_instructions_reframed.md`). `write_labels.py` turns the workflow's result into `labels_{a,b,tiebreak}_000.jsonl`.
```
python trace_labels/build_batches.py results/<tag> results/<tag>/trace_judging              # Phase 2 abstentions
python trace_labels/build_batches.py results/<tag> results/<tag>/trace_judging_answered \
    --answered 100,100 --batch-size 5                                                         # answered sample
# Workflow tool: trace_labels/judge_workflow.js with args {dir, tl, batches[, note]}; then
python trace_labels/write_labels.py <workflow output .json> results/<tag>/trace_judging
python trace_labels/summarize.py results/<tag>            # trace_judging/ -> trace_labels.csv, trace_labels_summary.json
python trace_labels/summarize_answered.py results/<tag>   # trace_judging_answered/, reweighted to the answered population
```
`build_sample.py` draws sets A–D of the spec from `results/80b-thinking`; `build_reframed.py` / `summarize_reframed.py`
do the same for the reframed Phase-2 runs (`80b-thinking-p2skip`, `-p2neutral`).

## Confidence steering (`specs/STEERING-SPEC.md`)
`steering_modal.py` runs the paper's steering recipe with HF transformers (own Modal image), each stage a separate
`modal run --detach steering_modal.py::<stage>`: `notrace` (no-trace runs, residuals, then `build_vector.py`), `gate`
(no-trace layer × alpha sweep with controls), `pretrace` (thinking checkpoints: pre-trace residuals labelled by a harness
run's k-sample consistency, then `build_vector.py`), `reason` (reasoning mode at one layer: alphas × positions),
`trace_diag` (residual norms and projections along unsteered traces), `decision` (`specs/STEERING-STAGES-SPEC.md` Step 2: the
harness trace held fixed, the vector added at the decision position only, conditions batched on one prefix cache).
`gate --plan stages` runs Step 1's layer selection, nine doses and controls; `--chat-template-from <model>` renders with
another checkpoint's template. The module docstring has the commands and the layout of `results/steer-<model>-<tag>/`.
```
modal volume get abstention-results steer-<model>-<tag> results/
python analyze_steering.py results/steer-<model>-<tag> [--harness results/<harness tag>]   # writes STEERING-RESULTS.md
python analyze_steering.py --stages <run dirs>     # specs/STEERING-STAGES-SPEC.md Step 1 tables (stdout or --out)
python analyze_steering.py --decision <run dirs>   # Step 2 tables
python analyze_steering.py <run dir> --harness results/<harness tag> --step3     # Step 3 tables
python test_steering_local.py [e2e]     # CPU check on Qwen3-0.6B; e2e runs every stage end to end (~8 min)
```
The local steering scripts need `torch` and `transformers` (`requirements.txt`).

## Adding a model
Model-specific settings live in one place per concern; everything else (layer counts, digit token ids, templates)
is read from the checkpoint.
- **Harness run:** flags only. `--model <HF id> [--revision <branch>] --thinking <mode>`: `native` if the chat template
  always opens a think block (Qwen3 `-Thinking`, Olmo-3 Think), `on` / `off` for a Qwen3-style `enable_thinking`
  switch (Olmo Instruct: `off`), `base` for a checkpoint without a chat template. `--dtype bfloat16` for weights stored
  in float32; `--chat-template-from <HF id>` renders with another checkpoint's template. After the first run, check
  `params.json` → `rendered_example` (system prompt, think tag) and `analysis.json` → `phase<k>.mean_digit_mass`
  (≥ 0.95 means the digit readout works). Steering stages take the same `--model` / `--thinking`.
- **Format conventions:** the top block of `prompts.py`: think delimiters (`THINK_OPEN`, `THINK_CLOSE`), the ChatML
  system / end-of-turn markers (`SYSTEM_OPEN`, `END_OF_TURN`; the latter is also an extra stop token in HF generation),
  thinking-mode sampling (`THINKING_TEMPERATURE`, `NUCLEUS`) and the tokens the digit readout accepts
  (`DIGIT_VARIANTS`). Olmo 3 and Qwen3 share them; `set_format(tok)` switches to another family's (Gemma 4 now), and
  the harness and the steering stages both call it when they load the tokenizer. Code reads them as `prompts.X` at use
  time, never by `from prompts import X`, so the switch reaches it.
- **Steering layers:** defaults are functions of the model's depth in `steering_modal.py` (`LAYER_STEP`,
  `sweep_layers`, `vector_layers`, `stages_layers`, `trace_diag_layers`, `paradigm_defaults`; for Olmo-3 32B's 64
  layers: sweep 16–48, `gate --plan stages` candidates 16–32, `trace_diag` 24/40/48/56, paradigm trace steering at 24).
  `--layers` overrides them. Residuals are read at the output of `model.get_decoder().layers[L]` (`decoder_layers`),
  and the float32 readout (`fp32_logprobs`) uses `get_decoder().norm`, `get_output_embeddings()` and the config's
  `final_logit_softcapping` if set; a model whose HF class lacks these accessors changes those two functions.
- **Paradigm stages:** `paradigm --model <id> --source-tag <commit_abstain run>` renders with the source run's
  `--thinking` (its `params.json`) and checks its texts against the run's rendered examples. `--plan readouts` also
  needs `--harness-tag` (the harness run the source took its Phase 1 from); P_cal uses `tau` from that run's
  `analysis.json`, so run `analyze.py` on it first. `--transfer-run` must come from a model of the same hidden size.
- **Which run is which checkpoint:** `runs.py`. The Olmo lines (`THINK`, `INSTRUCT`: label → tag suffix, HF model,
  revision) and the run sets of the cross-run analyses (`READOUT_LINES`, `ENTROPY_RUNS`, `KL_CHECKPOINTS`,
  `PHASE4_RUNS`, `LENGTH_*`, `STEER_EVAL_RUN`, `TRANSFER_RUN`). Add the new runs' tags there (a new line is a new table
  plus its entry in the run set), then run the same commands (`analyze_sweep.py --readout`, `entropy_kl.py`, ...).
  `analyze.py <run>` and `analyze_sweep.py <runs> --out ...` take run directories directly and need no entry.
- **Check:** `python test_steering_local.py [e2e]` (Qwen3-0.6B on CPU) exercises rendering, think-block detection, hooks
  and every steering stage; run it after changing any of the above.

## Credit
Code and data adapted from Kumaran et al. (2026), OSF `resw4` (code MIT, data CC-BY-4.0); see `NOTICE.md`.

## What differs from the paper, and why
- **Decoding.** Paper: greedy, `max_tokens=3`. Thinking runs use Qwen's recommended sampling
  (T=0.6, top-p 0.95, top-k 20, fixed seed) and a 4096-token budget, because greedy decoding of
  long traces degenerates. `--thinking off` runs are greedy with a 4-token budget. `--temperature 0` forces greedy.
- **Where the logprobs come from.** Paper: the first output token after `Answer:`. Here: the first
  non-whitespace token after `</think>`. With thinking on, the trace can already state the answer, so that
  distribution can be near one-hot and `calibrated` in `analyze.py` uninformative; the hybrid `off`/`on` pair
  keeps the paper's calibrated measure while varying thinking.
- **Verbal confidence.** Paper: 10-token budget, "NO REASONING". A thinking model reasons
  anyway; the class is parsed from the post-`</think>` content only, and the trace is saved.
- **Phase 4.** The prompt asks the model to rate its confidence "internally"; with thinking on
  that rating appears in the trace. Off by default (`--phases 0,1,2`); it is 11× the Phase-2 cost.
- **Unparseable answers** fall back to the argmax choice logprob exactly as in the paper;
  `parse_method` records `exact` / `regex` / `logprob`, and `truncated` flags traces that
  hit the budget without closing `</think>`. Exclude or report those rather than trusting them.

## Reading `analyze.py`
- `P1_auroc_correct`: `cal` (temperature-scaled, τ fit on Phase 0), `raw`, `verbal`, with a
  bootstrap CI on `cal − verbal`. Paper: cal > verbal. `frac_cal_above_0.99` measures saturation of `cal`.
  Thinking runs also report the trace's own signal (`neg_reasoning_tokens`, `neg_wait_count`).
- `P2_abstention`: Phase-2 abstention rate (paper: 27–82% across models; they dropped a model at 4%),
  abstention split by whether the Phase-1 answer was correct, and the nested logistic LR tests
  `verbal_beyond_cal` and `cal_beyond_verbal`. Paper: both significant, all p < 1e-6.
- `cloze` (base-mode runs): the same measures for the option-likelihood readout (`cloze_mean_k`, its own τ),
  plus `sum_raw` (unnormalised sum) and agreement with the digit answer. `phase<k>.mean_digit_mass` is the
  probability on the valid digits at the readout token; below ~0.95 the digit readout is not in MC format.
