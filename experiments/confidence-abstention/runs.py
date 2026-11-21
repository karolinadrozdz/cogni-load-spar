"""Which run is which checkpoint: the run tags (directories under results/ and in the Modal volume) that the cross-run
analyses read, and the checkpoint behind each. Add a checkpoint line or point an analysis at other runs here."""

# Olmo-3 32B Think line in training order: label -> (tag suffix, HF model, revision). Harness runs are
# olmo32b-<questions>-think-<suffix> (popqa: olmo32b-popqa-think-, simpleqa: olmo32b-think-); base-mode bridge runs
# olmo32b-popqa-bridge-think-<suffix>.
THINK = {
    "SFT step 2000": ("sft-1e-4-step2000", "allenai/Olmo-3-32B-Think-SFT", "1e-4-step2000"),
    "SFT step 6000": ("sft-1e-4-step6000", "allenai/Olmo-3-32B-Think-SFT", "1e-4-step6000"),
    "SFT final": ("sft-main", "allenai/Olmo-3-32B-Think-SFT", None),
    "DPO": ("dpo", "allenai/Olmo-3-32B-Think-DPO", None),
    "RL 50": ("rl-step0050", "allenai/Olmo-3-32B-Think", "step_050"),
    "RL 250": ("rl-step0250", "allenai/Olmo-3-32B-Think", "step_250"),
    "RL 500": ("rl-step0500", "allenai/Olmo-3-32B-Think", "step_500"),
    "RL 750": ("rl-main", "allenai/Olmo-3-32B-Think", None),
    "RL 1100": ("rl31-step1100", "allenai/Olmo-3.1-32B-Think", "step_1100"),
    "RL 1500": ("rl31-step1500", "allenai/Olmo-3.1-32B-Think", "step_1500"),
    "RL 1900": ("rl31-step1900", "allenai/Olmo-3.1-32B-Think", "step_1900"),
    "RL 2300": ("rl31-main", "allenai/Olmo-3.1-32B-Think", None),
}
# Olmo-3.1 32B Instruct line: label -> (tag suffix, HF model); harness runs olmo32b-popqa-instruct-<suffix>
INSTRUCT = {
    "Instruct SFT": ("sft", "allenai/Olmo-3.1-32B-Instruct-SFT"),
    "Instruct DPO": ("dpo", "allenai/Olmo-3.1-32B-Instruct-DPO"),
    "Instruct RL": ("rl", "allenai/Olmo-3.1-32B-Instruct"),
}
# default system prompts of the Olmo-3 / 3.1 templates (the Think templates differ only in this)
SYSTEM_PROMPTS = {"You are a helpful AI assistant.": "3.0",
                  "You are Olmo, a helpful AI assistant built by Ai2. Your date cutoff is December 2024, and your model "
                  "weights are available at https://huggingface.co/allenai.": "3.1"}


def think_tag(label, prefix="olmo32b-popqa-think-"):
    return prefix + THINK[label][0]


def instruct_tag(label):
    return "olmo32b-popqa-instruct-" + INSTRUCT[label][0]


# ---- analyze_sweep.py --readout (READOUT-SPEC Exp 1): label -> (behaviour run, signal run) --------------------------
READOUT_LINES = {
    "instruct": {label: (instruct_tag(label),) * 2 for label in INSTRUCT},
    "think": {label: (think_tag(label), think_tag(label, "olmo32b-popqa-bridge-think-")) for label in THINK},
}
READOUT_PAIRS = {"instruct": [("Instruct SFT", "Instruct DPO"), ("Instruct DPO", "Instruct RL")],
                 "think": [("SFT final", "DPO"), ("DPO", "RL 750"), ("RL 750", "RL 2300")]}

# ---- analyze_sweep.py --entropy (ENTROPY-SPEC Exp A): label -> run tag, in table order -----------------------------
ENTROPY_RUNS = {
    "DPO T0.6": "olmo32b-popqa-think-dpo", "DPO T0.3": "olmo32b-popqa-think-dpo-T0.3",
    "DPO T0.1": "olmo32b-popqa-think-dpo-T0.1", "DPO T0": "olmo32b-popqa-think-dpo-T0",
    "RL 750": "olmo32b-popqa-think-rl-main", "RL 2300": "olmo32b-popqa-think-rl31-main",
    "RL 2300 s43": "olmo32b-popqa-think-rl31-main-s43",
    # system-prompt controls (--chat-template-from), Phases 1-2 only
    "RL 750, 3.1 prompt": "olmo32b-popqa-think-rl-main-sys31", "RL 2300, 3.0 prompt": "olmo32b-popqa-think-rl31-main-sys30",
}

# ---- entropy_kl.py (ENTROPY-SPEC Exp B): short name -> Think-line label; pairs earlier-later ------------------------
KL_CHECKPOINTS = {"sft": "SFT final", "dpo": "DPO", "rl750": "RL 750", "rl2300": "RL 2300"}
KL_PAIRS = ("sft-dpo", "dpo-rl750", "rl750-rl2300", "dpo-rl2300")

# ---- analyze.py --phase4 (READOUT-SPEC Exp 2): label -> (Phase 4 run, existing run its Phases 0-2 must reproduce) --
PHASE4_RUNS = {
    "Instruct SFT": ("olmo32b-popqa-instruct-sft-p4", "olmo32b-popqa-instruct-sft"),
    "Instruct DPO": ("olmo32b-popqa-instruct-dpo-p4", "olmo32b-popqa-instruct-dpo"),
    "Instruct RL (DPO prompt)": ("olmo32b-popqa-instruct-rl-p4-sysdpo", "olmo32b-popqa-instruct-rl"),
    "Instruct RL (default prompt)": ("olmo32b-popqa-instruct-rl-p4", "olmo32b-popqa-instruct-rl"),
}
PHASE4_PAIRS = [("Instruct SFT", "Instruct DPO"), ("Instruct DPO", "Instruct RL (DPO prompt)"),
                ("Instruct DPO", "Instruct RL (default prompt)")]

# ---- analyze_length.py ----------------------------------------------------------------------------------------------
LENGTH_RUN_SETS = {
    "think_popqa": [think_tag(label) for label in THINK],
    "qwen_simpleqa": ["8b-on", "30b-thinking-greedy", "80b-thinking", "80b-thinking-p2neutral", "80b-thinking-p2skip"],
    "think_simpleqa": [think_tag(label, "olmo32b-think-") for label in ("SFT final", "DPO", "RL 750", "RL 2300")],
}
LENGTH_QWEN_PROXY = ["8b-on", "30b-thinking-greedy", "80b-thinking"]  # one run per model for item difficulty
LENGTH_PROBE_RUNS = [think_tag(label) for label in ("SFT final", "DPO", "RL 2300")]  # runs with checkpoints.csv
LENGTH_ROUTE_RUNS = [think_tag("SFT final"), think_tag("RL 2300"), "80b-thinking"]  # runs with trace_labels.csv

# ---- steering runs ----------------------------------------------------------------------------------------------
STEER_EVAL_RUN = "steer-Olmo-3.1-32B-Think-main"  # its eval_items.json: the 300 items entropy_kl.py reads
TRANSFER_RUN = "steer-Olmo-3.1-32B-Instruct-main"  # default V_transfer source of steering_modal.py::decision
