# Confidence steering in the two-phase paradigm, on any Olmo-3 32B Think checkpoint

This reruns our steering experiment on another checkpoint of the Olmo Think line (SFT → DPO → RL), with the same
vector, prompts, items rule, positions, doses and readouts. Specs: `specs/PARADIGM-STEERING-SPEC.md` (Step 0),
`specs/PARADIGM-READOUTS-SPEC.md` (Runs A and B).

## The experiment

- **Task.** The two-phase commit-or-abstain paradigm of Kumaran et al. (arXiv 2606.29490) on PopQA 4-option MC, layout
  a: the checkpoint's own stored Phase 1 trace sits in the closed think block, then each call reads one token. Nothing
  is generated during steering.
- **Three calls**, each the rendered prompt + the stored trace + the closing think tag:
  - commit: the paper's commit-or-abstain prompt; D = log P(A) − log P(B), abstain = P(B) > P(A);
  - answer: the Phase 1 prompt; M = log P(answer) − log Σ P(other three digits), P_cal = softmax(digit log-probs / τ)
    at the answer, τ = that checkpoint's Phase 0 fit;
  - verbal: the paper's ten-class prompt + `**Confidence**:`; C (expected class midpoint) and H (log P(classes ≥ 0.5)
    − log P(classes < 0.5)).
  Every readout is taken in float32 from the last decoder layer (no bf16 rounding of scores).
- **Vector.** V_transfer: the confidence vector of the no-trace Olmo-3.1 32B Instruct model, shipped in this repo at
  `data/vectors/olmo-3.1-32b-instruct-transfer.pt` (`real`; one unit direction per layer 0, 4, …, 60). Every stage uses
  it by default; nothing about it is refit per checkpoint.
- **Dose.** α × scale, scale = 3% of that checkpoint's mean residual norm over the evaluation items at the steered
  layer and position (end-of-think, or the trace). So α is relative to each checkpoint's own activations, not the same
  absolute vector across checkpoints.
- **Items.** 300 evaluation items: 150 right and 150 wrong by the checkpoint's stored Phase 1 (seed 0), from the
  1,000 PopQA items. The answer call (and our tables) use those with a complete trace.
- **Run A, one-token positions** (prefix cached): V_transfer at the end-of-think token (the `>` of `</think>`) at
  layers 16, 20, …, 48, α = ±1, ±2, ±4, ±8, in all three calls; random_0..2 at layer 24, ±4; in the verbal call also
  V_conf (built from this checkpoint's stated confidence in Step 0) at the end-of-think token, and V_transfer and V_conf
  at the class-readout token, layer 24, ±4. α = 0 through the same code path.
- **Run B, trace positions** (text fixed): V_transfer added at every trace token, layer 24, α = ±1, ±2, ±4, in all
  three calls; α = 0 per call.

## Checkpoints

Each has a finished harness run on the `abstention-results` volume of the shared Modal workspace (`spar-f26`), with
its Phase 1 traces and `analysis.json` (τ). These are the `--source` of the paradigm run in step 1 below.

| Checkpoint | `--model` | `--revision` | harness run (`<harness>`) |
|---|---|---|---|
| SFT step 2000 | `allenai/Olmo-3-32B-Think-SFT` | `1e-4-step2000` | `olmo32b-popqa-think-sft-1e-4-step2000` |
| SFT step 6000 | `allenai/Olmo-3-32B-Think-SFT` | `1e-4-step6000` | `olmo32b-popqa-think-sft-1e-4-step6000` |
| SFT final | `allenai/Olmo-3-32B-Think-SFT` | | `olmo32b-popqa-think-sft-main` |
| DPO | `allenai/Olmo-3-32B-Think-DPO` | | `olmo32b-popqa-think-dpo` |
| RL 50 | `allenai/Olmo-3-32B-Think` | `step_050` | `olmo32b-popqa-think-rl-step0050` |
| RL 250 | `allenai/Olmo-3-32B-Think` | `step_250` | `olmo32b-popqa-think-rl-step0250` |
| RL 500 | `allenai/Olmo-3-32B-Think` | `step_500` | `olmo32b-popqa-think-rl-step0500` |
| RL 750 | `allenai/Olmo-3-32B-Think` | | `olmo32b-popqa-think-rl-main` |
| RL 1100 | `allenai/Olmo-3.1-32B-Think` | `step_1100` | `olmo32b-popqa-think-rl31-step1100` |
| RL 1500 | `allenai/Olmo-3.1-32B-Think` | `step_1500` | `olmo32b-popqa-think-rl31-step1500` |
| RL 1900 | `allenai/Olmo-3.1-32B-Think` | `step_1900` | `olmo32b-popqa-think-rl31-step1900` |
| RL 2300 | `allenai/Olmo-3.1-32B-Think` | | `olmo32b-popqa-think-rl31-main` — already done: `steer-Olmo-3.1-32B-Think-paradigm`, `steer-Olmo-3.1-32B-Think-readouts` |

Leave `--revision` out for checkpoints without one. Use the same checkpoint (`--model`, `--revision`) in every step:
the paradigm stage stops if its source run was made by another checkpoint, and every stage checks its rendered prompt
against the harness run's.

## Run it

From `experiments/confidence-abstention/`, with `modal profile activate spar-f26` and the repo requirements installed.
Every command spawns a detached job and prints its id. The example is RL 1900; substitute from the table.

```
M="--model allenai/Olmo-3.1-32B-Think --revision step_1900"
H=olmo32b-popqa-think-rl31-step1900          # <harness>
S=paradigm-olmo-rl31-step1900                # name for this checkpoint's paradigm source run
```

**0. Paradigm source run** (harness, vLLM; ≈ 20–30 min on one H200). Reuses the harness run's Phase 1 answers and
traces and runs the paper's Phase 1b and Phase 2 prompts on them, layout a:
```
modal run --detach abstention_modal.py::main $M --thinking native --task commit_abstain \
    --task-opts source=$H,layouts=a --n 1000 --max-model-len 12288 --gpu H200 --tag $S
```

**1. Step 0: evaluation items, unsteered passes, this checkpoint's scales and vectors** (≈ 20–30 min). Writes
`steer-<model>_<revision>-paradigm/` (`eval_items.json`, `vectors.pt` with V_transfer from the repo file, V_conf,
random_0..2, `scale_decision`, `scale_trace`):
```
modal run --detach steering_modal.py::paradigm $M --source-tag $S --steps 0
```

**2. Runs A and B** (after step 1 finishes; ≈ 15–20 min and ≈ 40–60 min). Both read step 1's folder and never write
to it; they write `steer-<model>_<revision>-readouts/`:
```
modal run --detach steering_modal.py::paradigm $M --source-tag $S --harness-tag $H --plan readouts --tag readouts --steps A
modal run --detach steering_modal.py::paradigm $M --source-tag $S --harness-tag $H --plan readouts --tag readouts --steps B
```
Add `--shard i/n` (one command per i) to split a run across containers. A crashed or stopped job resumes when the same
command is run again: finished files are skipped.

**3. Tables.** Download both folders and run the readouts analysis (the same tables as ours: by dose, by layer,
mediation, controls; P1 right / wrong and all-300 splits in the `--out` file):
```
modal volume get abstention-results steer-Olmo-3.1-32B-Think_step_1900-paradigm results/
modal volume get abstention-results steer-Olmo-3.1-32B-Think_step_1900-readouts results/
python analyze_steering.py --readouts results/steer-Olmo-3.1-32B-Think_step_1900-readouts \
    --ref results/steer-Olmo-3.1-32B-Think_step_1900-paradigm --out results/sweep/readouts_rl31-step1900.md
```
The report's checks come first: α = 0 against the unsteered passes of step 1, and the float32 readout against the
standard one. Look at those before the tables.

## Notes

- Steering run folders are `steer-<repo name>[_<revision>]-<tag>`; the paradigm source run is the `--tag` given
  in step 0.
- Another vector: `--transfer-run <volume run>` in step 1 uses that run's `vectors.pt` (`real`) instead of the repo
  file. It must come from a 32B model (hidden size 5120).
- Steps 1–3 of the paradigm spec (`--steps 1,2,3`) and the other stages (`decision`, `reason`, ...) also run on these
  checkpoints; see the docstring at the top of `steering_modal.py`. `decision` has no `--revision` flag.
- Local check of the whole pipeline on CPU (Qwen3-0.6B, minutes): `python test_steering_local.py`.
