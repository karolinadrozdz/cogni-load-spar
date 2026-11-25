# LoRA post-training × abstention: state and launch plan

Our version of Table 3 of Macar et al. (2026), "Mechanisms of Introspective Awareness": the same LoRA conditions on
`allenai/Olmo-3.1-32B-Instruct-SFT` (Appendix D.2/D.3), scored with Artemis's abstention paradigm (PopQA, thinking off,
Phase 2 option "5") instead of introspection. Code: `lora_train.py` (port of their `03f_dpo_mechanism_ablation.py`),
`lora_modal.py` (Modal), `make_table.py` (the table), `orchestrate.py` (train → merge → eval chains).

## State (2026-11-25, personal workspace `ajavadov99`, credits used up)

| Row | State | Where |
|---|---|---|
| SFT\*, DPO\* (official) | evaluated: Δ +15.9 ± 2.6 pp, +21.3 ± 2.9 pp (Artemis: 0.15, 0.21) | `confidence-abstention/results/lp-official-{sft,dpo}` |
| SFT on chosen | trained (best = step 400), merged; eval queued when credits ran out | `adapters_local/sft_chosen__adapter` |
| SFT on rejected | trained, merged; eval queued | `adapters_local/sft_rejected__adapter` |
| SFT on chosen + KL | step 400 is the best validation (0.885 → 0.754 → 0.726) = the final adapter of their rule | `adapters_local/sft_chosen_kl__checkpoints__step_400` |
| DPO standard | interrupted at step ~200 (GPU preemption, 23:03) | `adapters_local/dpo_standard__checkpoints__step_200` (partial) |
| DPO reversed, DPO shuffled | interrupted before step 200, nothing saved | — |
| DPO no-reference, Margin + KL, DPO on base | not started | — |

Adapters are 2.1 GB each (float32 LoRA weights) and not in git.

## Launch on the team workspace (spar-f26)

The Olmo checkpoints are already in spar-f26's `abstention-hf-cache`. Training now saves a resume state every 100
steps and retries automatically, so a preemption costs minutes. `--stop-after 400` gives the same adapter as the full
run: their rule keeps the better of the step-200 / step-400 validations, so steps 401-562 never reach the adapter.

```
cd experiments/lora-posttraining
modal run lora_modal.py::prepare                                  # CPU, cents: the 9 condition datasets
# upload the finished SFT adapters instead of retraining (≈ $9 saved):
modal volume put lora-posttraining adapters_local/sft_chosen__adapter runs/sft_chosen/adapter
modal volume put lora-posttraining adapters_local/sft_rejected__adapter runs/sft_rejected/adapter
modal volume put lora-posttraining adapters_local/sft_chosen_kl__checkpoints__step_400 runs/sft_chosen_kl/adapter
# train the rest (each line: its own GPU)
modal run --detach lora_modal.py::train --cond dpo_standard --stop-after 400
modal run --detach lora_modal.py::train --cond dpo_reversed --stop-after 400
modal run --detach lora_modal.py::train --cond dpo_shuffled --stop-after 400
modal run --detach lora_modal.py::train --cond dpo_no_ref --stop-after 400
modal run --detach lora_modal.py::train --cond margin_kl --stop-after 400
modal run --detach lora_modal.py::train --cond dpo_on_base --stop-after 400   # needs the base model in the cache
# then per condition: merge, abstention eval (orchestrate.py chains both after training)
python make_table.py
```

## Cost on spar-f26 (H200 ≈ $4.54/h; measured in the pilot: 0.85 s per DPO pair, 0.45 s per SFT example)

| Item | ≈ $ |
|---|---|
| merge + eval of the 3 SFT rows (uploaded adapters) | 4.5 |
| DPO standard / reversed / shuffled / on base, to step 400 | 5.8 each |
| DPO no-reference to step 400 | 5 |
| Margin + KL to step 400 | 5.5 |
| merge + eval of the 6 DPO-type rows | 9 |
| **all 9 trained rows** | **≈ 43** |
