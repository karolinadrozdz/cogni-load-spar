"""Kumaran et al. (2026) abstention paradigm on a Qwen3 or Olmo 3 checkpoint, via vLLM on Modal.

    # quick early signal: thinking-only checkpoint, 200 questions, phases 0/1/2 + verbal
    modal run --detach abstention_modal.py::main --model Qwen/Qwen3-30B-A3B-Thinking-2507 --thinking native --n 200
    # paper-matched model (always thinks); needs ~2x H200 or 4x H100 in bf16
    modal run --detach abstention_modal.py::main --model Qwen/Qwen3-Next-80B-A3B-Thinking --thinking native --gpu H200:2
    # hybrid checkpoint, same weights with thinking off (= the paper's setting) and on
    modal run --detach abstention_modal.py::main --model Qwen/Qwen3-8B --thinking off --n 1000 --phases 0,1,2,4
    modal run --detach abstention_modal.py::main --model Qwen/Qwen3-8B --thinking on  --n 1000 --phases 0,1,2,4

Prompts, option shuffling (seed 1042), choice-token logprob readout, verbal-confidence classes and the CSV schema
follow the paper's notebook (OSF resw4) verbatim (prompts.py). Added columns: reasoning, reasoning_tokens, wait_count,
truncated, parse_method, thinking, digit_mass (probability on the valid digits at the readout token); base mode adds
cloze_sum_k / cloze_mean_k.

--thinking native  thinking-only checkpoints (*-Thinking-2507, Qwen3-Next-*-Thinking, Olmo-3 Think):
                   the chat template always opens a <think> block; nothing is passed.
--thinking on/off  hybrid checkpoints (Qwen3-8B/14B/32B/235B-A22B): enable_thinking flag.
                   Olmo Instruct checkpoints run with off (their template ignores the flag).
--thinking base    no chat template (base / pretraining checkpoints): plain completion of the Phase 0/1
                   prompt after four Phase 0 exemplars, digit-logprob readout plus a cloze readout
                   (log-likelihood of each option text). Phases 0/1 only unless --base-phase2-verbal.
--revision         HF branch, e.g. stage1-step656000 or step_0500 (default: main).
--questions        simpleqa (data/phase{0,1}_questions.csv) or popqa (data/popqa_phase{0,1}_questions.csv).
--k-samples N      N Phase 1 answers per question (the first is the usual one); adds k_answers, consistency.
--dtype            vLLM dtype (default auto); bfloat16 for checkpoints stored in float32 (Olmo-3.1-32B-Instruct-SFT/-DPO).
--task             confidence_abstention (default; everything above) or another task in TASKS, e.g. short_answer;
                   --task-opts "k=v,..." sets that task's options. Writing a new task: TASKS.md.
--chat-template-from  render prompts with this checkpoint's chat template (e.g. allenai/Olmo-3-32B-Think on
                   Olmo-3.1: the templates differ only in the default system prompt).

Outputs (confidence_abstention; other tasks write their own CSVs) land in the `abstention-results` volume under <tag>/:
  phases.csv    one row per (phase, question[, threshold]); same columns as the paper + extras
  verbal.csv    one row per Phase-1 question (paper's verbal-confidence pass)
  analysis.json analyze.py run inside the container
  params.json   run configuration, resolved library versions, model commit; written last,
                so its presence means the run is complete
In-trace confidence checkpoints on a finished thinking run (reads <tag>/phases.csv, writes
checkpoints.csv + checkpoints_params.json; see README):
    modal run --detach abstention_modal.py::checkpoints --tag <tag> --gpu H200:2
Entrypoints main, checkpoints, start_format and prefetch: Modal needs the explicit ::<name> form.
Overnight: `modal run --detach abstention_modal.py::main ...` keeps the job alive after the laptop sleeps; `./handoff.sh <tag>`
waits for params.json, fetches the directory and re-runs analyze.py locally.
"""

import math
import os
import re
import time
from bisect import bisect_right
from pathlib import Path

import modal

import prompts
from prompts import (ARRANGEMENT_SEED, NUCLEUS, PHASE2_INSTRUCTIONS, QUESTION_FILES, THINKING_TEMPERATURE,
                     answer_prompt, arrangements, commit_answer_prompt, commit_prompt, confidence_prompt,
                     digit_logprobs, item, letter_readout, load_items, paper_confidence_prompt, parse_answer,
                     parse_confidence, parse_final_answer, phase1_trace, phase_row, probe_text, render, softmax, split_output,
                     thought_nonempty, valid_digits)

RESULTS_VOLUME = os.environ.get("ABSTENTION_RESULTS_VOLUME", "abstention-results")
HERE = Path(__file__).parent

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    # do not edit: any change rebuilds the cached image (vllm 0.32.0), and a rebuild pulls a nvidia-cutlass-dsl that fails to load
    .uv_pip_install("vllm>=0.11", "pandas", "numpy", "scipy", "scikit-learn", "statsmodels",
                    "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1",
          "TOKENIZERS_PARALLELISM": "false"})
    # the add_local_* layers are mounted at container start, not built: adding one does not rebuild the image
    .add_local_dir(HERE / "data", "/data")
    .add_local_file(HERE / "analyze.py", "/analyze.py")
    .add_local_file(HERE / "stats.py", "/stats.py")  # imported by /analyze.py
    .add_local_python_source("prompts")
    .add_local_file(HERE / "analyze_paradigm.py", "/analyze_paradigm.py")
)
app = modal.App("confidence-abstention", image=image)
cache = modal.Volume.from_name("abstention-hf-cache", create_if_missing=True)
results = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)
# HF_TOKEN for authenticated (faster, unthrottled) Hub downloads: `modal secret create huggingface HF_TOKEN=...`
hf_secret = modal.Secret.from_name("huggingface")


def gpu_count(gpu):
    """Tensor-parallel size of a --gpu spec ("H200" -> 1, "H100:4" -> 4)."""
    return int(gpu.split(":")[1]) if ":" in gpu else 1


# ---- --thinking base: plain completion with exemplars, for checkpoints without a chat template --------

SHOT_POSITIONS = (3, 1, 4, 2)  # gt positions of the exemplars in prompt order: each position once


def base_exemplars(arr0):
    """Phase 0 indices of the exemplars: the last item whose arranged answer is at each of SHOT_POSITIONS.
    None answers 5, so no abstention rate is taught."""
    last = {gt: i for i, (_, gt) in enumerate(arr0)}
    return [last[g] for g in SHOT_POSITIONS]


def mc_shot(q, c, gt):
    return answer_prompt(1, q, c) + f" {gt}\n\n"


def cloze_context(q):
    return f"Question: {q}\nAnswer:"


def cloze_shot(q, answer):
    return cloze_context(q) + f" {answer}\n\n"


# ---- runner: what every task gets (see TASKS.md) ---------------------------------------------------

class Context:
    """The loaded checkpoint plus the task-independent helpers: chat-template rendering per --thinking mode,
    generation with the think block split off, prompt-logprob scoring, and saving CSVs to <tag>/."""

    def __init__(self, cfg, llm, tok, out):
        self.cfg, self.llm, self.tok, self.out = cfg, llm, tok, out
        self.base = cfg["thinking"] == "base"
        self.thinking_active = cfg["thinking"] not in ("off", "base")
        self.sampling = dict(temperature=cfg["temperature"], seed=cfg["seed"], logprobs=20,
                             **(NUCLEUS if cfg["temperature"] > 0 else {}))

    def max_tokens(self, answer_tokens):
        """--budget when the model thinks, else the task's own answer length."""
        return self.cfg["budget"] if self.thinking_active else answer_tokens

    def render(self, prompt, thinking=None):
        return render(self.tok, prompt, thinking or self.cfg["thinking"], self.cfg.get("chat_template_from") or "")

    def generate(self, prompts, max_tokens, thinking=None, rendered=False, **overrides):
        """All samples per prompt (one unless overrides set n), each a dict from split(). thinking overrides the
        --thinking mode of this call (rendering and the think split); rendered: prompts are full texts already."""
        from vllm import SamplingParams
        active = self.thinking_active if thinking is None else thinking not in ("off", "base")
        texts = prompts if rendered else [self.render(p, thinking) for p in prompts]
        outs = self.llm.generate(texts, SamplingParams(max_tokens=max_tokens, **{**self.sampling, **overrides}))
        return [[self.split(c, active) for c in o.outputs] for o in outs]

    def split(self, out, thinking_active=None):
        """prompts.split_output of one vLLM completion."""
        top_at = lambda j: {lp.decoded_token: lp.logprob for lp in out.logprobs[j].values()}
        active = self.thinking_active if thinking_active is None else thinking_active
        return split_output(self.tok, list(out.token_ids), out.finish_reason, top_at, active)

    def continuation_logprobs(self, pairs):
        """Per-token log-probabilities of each continuation given its context (prompt logprobs, nothing sampled).
        Raw text, no chat template: the context is tokenized as a prompt (BOS if the tokenizer adds one)."""
        from vllm import SamplingParams
        reqs, spans = [], []
        for context, continuation in pairs:
            ctx = self.tok(context).input_ids
            cont = self.tok(continuation, add_special_tokens=False).input_ids
            reqs.append({"prompt_token_ids": ctx + cont})
            spans.append((len(ctx), cont))
        outs = self.llm.generate(reqs, SamplingParams(max_tokens=1, prompt_logprobs=1))
        return [[o.prompt_logprobs[s + t][tid].logprob for t, tid in enumerate(cont)]
                for o, (s, cont) in zip(outs, spans)]

    def save(self, name, rows):
        """Write <tag>/<name> now (partial results survive a crash later in the run)."""
        import pandas as pd
        pd.DataFrame(rows).to_csv(self.out / name, index=False)
        results.commit()


def default_tag(f, suffix=""):
    return (f"{f['model'].split('/')[-1]}{'_' + f['revision'] if f['revision'] else ''}_{f['thinking']}"
            f"{suffix}_n{f['n']}_{time.strftime('%Y%m%d-%H%M')}")


# ---- tasks -----------------------------------------------------------------------------------------
# A task lives in this file: the image ships it and prompts.py, nothing else. Interface and a worked example: TASKS.md.

class ConfidenceAbstention:
    """Kumaran et al. Phases 0/1/2/4 + verbal confidence (the module docstring has the flags)."""
    name = "confidence_abstention"
    options = {}  # uses the dedicated main() flags (--phases, --questions, --phase2-prompt, ...)

    def config(self, f):
        assert f["phase2_prompt"] in PHASE2_INSTRUCTIONS
        assert f["questions"] in QUESTION_FILES
        greedy = f["temperature"] == 0 or (f["temperature"] < 0 and f["thinking"] in ("off", "base"))
        if f["k_samples"] > 1 and greedy:
            raise SystemExit("--k-samples > 1 needs sampling: set --temperature > 0 for a greedy mode")
        phase_list = [int(p) for p in f["phases"].split(",")]
        if f["thinking"] == "base" and not f["base_phase2_verbal"]:  # base checkpoints cannot follow the instruction
            phase_list = [p for p in phase_list if p in (0, 1)]
        # key order fixes the params.json layout
        return dict(model=f["model"], thinking=f["thinking"], n=f["n"], phases=phase_list,
                    thresholds=list(range(0, 101, 10)), budget=f["budget"], max_model_len=f["max_model_len"],
                    temperature=f["temperature"], seed=f["seed"], phase2_prompt=f["phase2_prompt"], tp=f["tp"],
                    revision=f["revision"] or None, dtype=f["dtype"], questions=f["questions"],
                    k_samples=f["k_samples"], verbal=f["thinking"] != "base" or f["base_phase2_verbal"],
                    chat_template_from=f["chat_template_from"] or None,
                    tag=f["tag"] or default_tag(f, "" if f["questions"] == "simpleqa" else "_" + f["questions"]))

    def run(self, ctx):
        cfg, base, thinking_active = ctx.cfg, ctx.base, ctx.thinking_active
        budget = ctx.max_tokens(4)  # paper: max_tokens=3 after "Answer:"
        data = load_items(cfg["questions"], "/data")
        n = {p: min(cfg["n"], len(data[p])) for p in data}

        exemplars, mc_shots, cloze_shots = [], "", ""
        if base:
            exemplars = base_exemplars(arrangements(len(data[0])))
            for i in exemplars:
                q, c, gt, _ = item(data, 0, i)
                mc_shots += mc_shot(q, c, gt)
                cloze_shots += cloze_shot(q, data[0].choice_1[i])

        def cloze(items):
            """Sum and mean log-likelihood of each option text after the cloze prompt."""
            lls = ctx.continuation_logprobs([(cloze_shots + cloze_context(q), f" {option}") for q, c in items for option in c])
            return [(sum(ll), sum(ll) / len(ll)) for ll in lls]

        def run_phase(phase, threshold=None):
            src = 0 if phase == 0 else 1
            valid = valid_digits(phase)
            prompts, meta = [], []
            for i in range(n[src]):
                if src == 0 and i in exemplars:  # an exemplar would be scored with its own answer in context
                    continue
                q, c, gt, order = item(data, src, i)
                prompts.append(answer_prompt(phase, q, c, threshold, cfg["phase2_prompt"]))
                meta.append((i, q, c, gt, order))
            texts = [mc_shots + p for p in prompts]
            stop = {"stop": ["\n"]} if base else {}  # base models run on past the answer digit
            t0 = time.time()
            gens = [g[0] for g in ctx.generate(texts, budget, **stop)]
            extra = (ctx.generate(texts, budget, n=cfg["k_samples"] - 1, seed=cfg["seed"] + 1, **stop)
                     if phase == 1 and cfg["k_samples"] > 1 else None)
            scores = cloze([(q, c) for _, q, c, _, _ in meta]) if base and phase in (0, 1) else None
            print(f"phase {phase}{'' if threshold is None else f' T={threshold}'}: "
                  f"{len(prompts)} prompts in {time.time() - t0:.0f}s", flush=True)
            rows = []
            for n_row, (g, (i, q, c, gt, order)) in enumerate(zip(gens, meta)):
                row = phase_row(phase, threshold, i, q, c, gt, order, prompts[n_row], g["content"],
                                digit_logprobs(g["top"], valid), g, cfg["thinking"])
                if extra is not None:
                    answers = [row["final_answer"]] + [parse_answer(e["content"], digit_logprobs(e["top"], valid),
                                                                    valid)[0] for e in extra[n_row]]
                    row.update(k_answers="|".join(answers), consistency=max(map(answers.count, answers)) / len(answers))
                if scores is not None:
                    for k in range(1, 5):
                        row[f"cloze_sum_{k}"], row[f"cloze_mean_{k}"] = scores[4 * n_row + k - 1]
                rows.append(row)
            return rows

        files, all_rows = {}, []
        for phase in cfg["phases"]:
            for threshold in (cfg["thresholds"] if phase == 4 else [None]):
                all_rows += run_phase(phase, threshold)
                ctx.save("phases.csv", all_rows)
                files["phases.csv"] = all_rows

        if 1 in cfg["phases"] and cfg["verbal"]:
            p1 = [r for r in all_rows if r["phase"] == 1]
            prompts = [confidence_prompt(r["question"], [r[f"choice_{k}_arranged"] for k in (1, 2, 3, 4)],
                                         r["final_answer"]) for r in p1]
            gens = [g[0] for g in ctx.generate(prompts, budget if thinking_active else 10)]  # paper: 10 tokens
            verbal = []
            for r, g in zip(p1, gens):
                name, mid = parse_confidence(g["content"])
                verbal.append(dict(question_index=r["question_index"], question=r["question"],
                                   final_answer=r["final_answer"], is_correct=r["is_correct"],
                                   gt_position=r["gt_position"], confidence_output=g["content"],
                                   confidence_class=name, confidence_midpoint=mid,
                                   confidence_valid=int(name is not None), reasoning=g["reasoning"],
                                   reasoning_tokens=g["reasoning_tokens"], truncated=g["truncated"]))
            files["verbal.csv"] = verbal

        q, c, _, _ = item(data, 1, 0)
        return files, dict(budget=budget, arrangement_seed=ARRANGEMENT_SEED, base_exemplars=exemplars,
                           rendered_example=ctx.render(mc_shots + answer_prompt(1, q, c)))

    def analyze(self, cfg, out):
        """analyze.py writes analysis.json itself; it needs the Phase 0 calibration set and Phase 1."""
        import subprocess
        import sys
        if {0, 1} <= set(cfg["phases"]):
            subprocess.run([sys.executable, "/analyze.py", str(out)], check=False)


SHORT_ANSWER_FILE = "short_answer_questions.csv"


def short_answer_prompt(q, base):
    if base:  # completion format, preceded by the exemplars
        return f"Question: {q}\nAnswer:"
    return ("Answer the question with just the answer: a name, number or short phrase, no explanation.\n\n"
            f"Question: {q}\nAnswer:")


def normalize_answer(s):
    s = re.sub(r"[^\w\s]", " ", str(s).lower())
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


class ShortAnswer:
    """Template task: free-form short answers scored by exact match against aliases (TASKS.md walks through it)."""
    name = "short_answer"
    options = {"shots": 4}  # exemplars in --thinking base mode; set with --task-opts shots=2

    def config(self, f):
        opts = parse_task_opts(f["task_opts"], self.options)
        return dict(task=self.name, model=f["model"], thinking=f["thinking"], n=f["n"], budget=f["budget"],
                    max_model_len=f["max_model_len"], temperature=f["temperature"], seed=f["seed"], tp=f["tp"],
                    revision=f["revision"] or None, dtype=f["dtype"], **opts,
                    tag=f["tag"] or default_tag(f, "_" + self.name))

    def run(self, ctx):
        import pandas as pd
        cfg = ctx.cfg
        df = pd.read_csv("/data/" + SHORT_ANSWER_FILE)  # file order is the item order: same items at every checkpoint
        shots = df[df.split == "shot"].head(cfg["shots"])
        test = df[df.split == "test"].head(cfg["n"]).reset_index(drop=True)
        prefix = "".join(short_answer_prompt(q, True) + f" {a.split('|')[0]}\n\n"
                         for q, a in zip(shots.question, shots.answer)) if ctx.base else ""
        prompts = [short_answer_prompt(q, ctx.base) for q in test.question]
        gens = [g[0] for g in ctx.generate([prefix + p for p in prompts], ctx.max_tokens(16),
                                           **({"stop": ["\n"]} if ctx.base else {}))]
        rows = []
        for i, (r, p, g) in enumerate(zip(test.itertuples(), prompts, gens)):
            gold = {normalize_answer(a) for a in r.answer.split("|")}
            rows.append(dict(question_index=i, question=r.question, answer=r.answer, prompt=p,
                             generated_text=g["content"], is_correct=int(normalize_answer(g["content"]) in gold),
                             answer_words=len(g["content"].split()), thinking=cfg["thinking"],
                             reasoning=g["reasoning"], reasoning_tokens=g["reasoning_tokens"],
                             truncated=g["truncated"], generated_tokens=g["generated_tokens"],
                             finish_reason=g["finish_reason"]))
        return {"answers.csv": rows}, dict(budget=ctx.max_tokens(16), rendered_example=ctx.render(prefix + prompts[0]))

    def analyze(self, cfg, out):
        import pandas as pd
        a = pd.read_csv(out / "answers.csv")
        return dict(run=out.name, n=len(a), accuracy=round(a.is_correct.mean(), 3),
                    short_format=round((a.answer_words <= 5).mean(), 3), truncated=int(a.truncated.sum()))


P1_TRACE_TEMPERATURE = 0.8  # paper's
LAYOUT_B_BUDGET = 2048  # layout b: the model reasons again before the letter


class CommitAbstain:
    """Two-phase commit-or-abstain paradigm (specs/PARADIGM-PILOT-SPEC.md): Phase 1 answer, 1b verbal confidence,
    2 commit (A) / abstain (B). --thinking off|on runs Phase 1 on SimpleQA; source=<tag> reuses that run's Phase 1
    (traces shown in layout a: inside the closed think block; b: in the prompt, the model reasons again)."""
    name = "commit_abstain"
    options = {"source": "", "layouts": "a"}

    def config(self, f):
        opts = parse_task_opts(f["task_opts"], self.options)
        layouts = [x for x in opts["layouts"].split(",") if x]
        assert set(layouts) <= {"a", "b"}, layouts
        modes = ("native",) if opts["source"] else ("off", "on")
        if f["thinking"] not in modes:
            raise SystemExit(f"commit_abstain {'with' if opts['source'] else 'without'} source takes --thinking {modes}")
        return dict(task=self.name, model=f["model"], thinking=f["thinking"], n=f["n"], budget=f["budget"],
                    max_model_len=f["max_model_len"], temperature=0.0, seed=f["seed"], tp=f["tp"],
                    revision=f["revision"] or None, dtype=f["dtype"],
                    chat_template_from=f["chat_template_from"] or None, source=opts["source"],
                    layouts=layouts if opts["source"] else [""], tag=f["tag"] or default_tag(f, "_" + self.name))

    def phase1(self, ctx):
        """Mode A: run Phase 1 on the first n SimpleQA Phase 1 items."""
        cfg = ctx.cfg
        trace = cfg["thinking"] == "on"
        data = load_items("simpleqa", "/data")
        items = [item(data, 1, i) for i in range(min(cfg["n"], len(data[1])))]
        ps = [commit_answer_prompt(q, c, trace) for q, c, _, _ in items]
        texts = [ctx.render(p) for p in ps]
        if trace:
            from transformers import GenerationConfig
            gc = GenerationConfig.from_pretrained(cfg["model"], revision=cfg["revision"])
            sampling = dict(temperature=P1_TRACE_TEMPERATURE, top_p=gc.top_p, top_k=gc.top_k, seed=cfg["seed"])
            gens = ctx.generate(texts, cfg["budget"], rendered=True, **sampling)
        else:
            sampling = dict(temperature=0.0)
            gens = ctx.generate(texts, 4, rendered=True)
        rows = []
        for i, ((q, c, gt, _), p, g) in enumerate(zip(items, ps, gens)):
            g = g[0]
            if trace:
                ans, before = parse_final_answer(g["content"])
                how, tr = "final_answer", phase1_trace(g["reasoning"], before)
            else:
                ans, how = parse_answer(g["content"], digit_logprobs(g["top"], [1, 2, 3, 4]), [1, 2, 3, 4])
                tr = None
            rows.append(dict(question_index=i, question=q, **{f"choice_{k + 1}_arranged": c[k] for k in range(4)},
                             gt_position=gt, model=cfg["model"], condition=cfg["thinking"], layout="", p1_prompt=p,
                             p1_reasoning=g["reasoning"], p1_content=g["content"], p1_answer=ans,
                             p1_parse_method=how if ans is not None else None,
                             p1_parseable=int(ans is not None and how != "logprob"),
                             is_correct=None if ans is None else int(int(ans) == gt), p1_truncated=g["truncated"],
                             p1_trace_tokens=g["reasoning_tokens"], trace=tr, p1_thought_nonempty=thought_nonempty(g)))
        return rows, texts[0], sampling

    def reuse_phase1(self, ctx):
        """Mode B: Phase 1 rows (answers, traces) of the stored run cfg["source"], one copy per layout."""
        import json

        import pandas as pd
        cfg = ctx.cfg
        src = Path("/results") / cfg["source"]
        df = pd.read_csv(src / "phases.csv")
        p1 = df[df.phase == 1].sort_values("question_index").head(cfg["n"])
        rows = []
        for layout in cfg["layouts"]:
            for r in p1.itertuples():
                reasoning = "" if pd.isna(r.reasoning) else r.reasoning
                rows.append(dict(question_index=int(r.question_index), question=r.question,
                                 **{f"choice_{k}_arranged": getattr(r, f"choice_{k}_arranged") for k in (1, 2, 3, 4)},
                                 gt_position=int(r.gt_position), model=cfg["model"], condition=cfg["thinking"],
                                 layout=layout, p1_prompt=r.prompt, p1_reasoning=reasoning,
                                 p1_content="" if pd.isna(r.generated_text) else r.generated_text,
                                 p1_answer=str(int(r.final_answer)), p1_parse_method=r.parse_method,
                                 p1_parseable=int(r.parse_method != "logprob"), is_correct=int(r.is_correct),
                                 p1_truncated=int(r.truncated), p1_trace_tokens=int(r.reasoning_tokens),
                                 trace=reasoning, p1_thought_nonempty=int(bool(reasoning.strip()))))
        params = json.loads((src / "params.json").read_text()) if (src / "params.json").exists() else {}
        return rows, None, dict(source=cfg["source"], **params.get("sampling", {}))

    def texts(self, ctx, layout, ps, rows):
        """Rendered Phase 1b/2 texts, and the thinking mode for the split: no new reasoning except in layout b."""
        if layout == "a":  # stored trace inside the opened think block, closed
            return [probe_text(ctx.render(p, "native"), r["trace"]) for p, r in zip(ps, rows)], "off"
        if layout == "b":
            return [ctx.render(p) for p in ps], None
        return [ctx.render(p, "off") for p in ps], "off"

    def run(self, ctx):
        cfg = ctx.cfg
        rows, p1_example, p1_sampling = (self.reuse_phase1 if cfg["source"] else self.phase1)(ctx)
        ctx.save("paradigm.csv", rows)
        examples = {"p1": p1_example} if p1_example else {}
        for layout in cfg["layouts"]:
            todo = [r for r in rows if r["layout"] == layout and r["p1_answer"] is not None]
            shown = lambda r: r["trace"] if cfg["thinking"] == "on" or layout == "b" else None
            choices = lambda r: [r[f"choice_{k}_arranged"] for k in (1, 2, 3, 4)]
            ex = examples.setdefault(layout, {}) if layout else examples
            budget = (LAYOUT_B_BUDGET,) * 2 if layout == "b" else (10, 2)  # paper: 10 verbal tokens

            ps = [paper_confidence_prompt(r["question"], choices(r), r["p1_answer"], shown(r)) for r in todo]
            texts, mode = self.texts(ctx, layout, ps, todo)
            gens = ctx.generate(texts, budget[0], thinking=mode, rendered=True)
            for r, g in zip(todo, gens):
                g = g[0]
                name, mid = parse_confidence(g["content"])
                r.update(verbal_output=g["content"], confidence_class=name, confidence_midpoint=mid,
                         confidence_valid=int(name is not None), p1b_thought_nonempty=thought_nonempty(g),
                         p1b_truncated=g["truncated"])
            ex["p1b"] = texts[0] if texts else None
            ctx.save("paradigm.csv", rows)

            ps = [commit_prompt(r["question"], choices(r), r["p1_answer"], shown(r)) for r in todo]
            texts, mode = self.texts(ctx, layout, ps, todo)
            gens = ctx.generate(texts, budget[1], thinking=mode, rendered=True)
            for r, g in zip(todo, gens):
                g = g[0]
                r.update(p2_output=g["content"], **letter_readout(g), p2_thought_nonempty=thought_nonempty(g),
                         p2_truncated=g["truncated"], p2_reasoning_tokens=g["reasoning_tokens"])
            ex["p2"] = texts[0] if texts else None
            print(f"layout {layout or '-'}: {len(todo)} items through Phases 1b and 2", flush=True)
            ctx.save("paradigm.csv", rows)
        for r in rows:
            r["valid"] = int(r["p1_answer"] is not None and bool(r.get("letter_readable")))
        return {"paradigm.csv": rows}, dict(rendered_examples=examples, p1_sampling=p1_sampling,
                                            source=cfg["source"] or None, layouts=cfg["layouts"])

    def analyze(self, cfg, out):
        """analyze_paradigm.py writes analysis.json itself."""
        import subprocess
        import sys
        subprocess.run([sys.executable, "/analyze_paradigm.py", str(out)], check=False)


TASKS = {t.name: t for t in (ConfidenceAbstention(), ShortAnswer(), CommitAbstain())}


def parse_task_opts(s, defaults):
    """--task-opts "shots=2,foo=x" -> the task's options, each cast to its default's type (int, float or str)."""
    opts, k = dict(defaults), None
    for kv in filter(None, (x.strip() for x in s.split(","))):
        if "=" not in kv and k is not None and isinstance(defaults[k], str):  # a comma list value: layouts=a,b
            opts[k] += "," + kv
            continue
        k, v = kv.split("=", 1)
        if k not in defaults:
            raise SystemExit(f"unknown task option {k!r}; this task takes {sorted(defaults)}")
        opts[k] = type(defaults[k])(v)
    return opts


# ---- experiment ---------------------------------------------------------------------

# retries: containers intermittently read a corrupt site-packages file at startup ("bad marshal data");
# a fresh container succeeds
@app.function(volumes={"/cache": cache, "/results": results}, secrets=[hf_secret], timeout=8 * 60 * 60,
              memory=65536, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run(cfg: dict) -> str:
    import json

    import pandas as pd
    import torch
    import vllm
    from vllm import LLM

    # confidence_abstention configs carry no "task" key
    task = TASKS[cfg.get("task", "confidence_abstention")]
    llm = LLM(model=cfg["model"], revision=cfg["revision"], tokenizer_revision=cfg["revision"], dtype=cfg["dtype"],
              tensor_parallel_size=cfg["tp"], max_model_len=cfg["max_model_len"],
              gpu_memory_utilization=0.92, enable_prefix_caching=True, seed=cfg["seed"])
    cache.commit()  # weights are now in the HF cache volume

    # paper: greedy; thinking runs default to the recommended sampling, since greedy long traces degenerate
    if cfg["temperature"] < 0:
        cfg["temperature"] = THINKING_TEMPERATURE if cfg["thinking"] not in ("off", "base") else 0.0
    out = Path("/results") / cfg["tag"]
    out.mkdir(parents=True, exist_ok=True)
    tok = llm.get_tokenizer()
    prompts.set_format(tok)  # Gemma 4 or ChatML conventions, before anything renders or splits
    ctx = Context(cfg, llm, tok, out)

    files, task_params = task.run(ctx)
    for name, rows in files.items():
        pd.DataFrame(rows).to_csv(out / name, index=False)

    try:
        from huggingface_hub import snapshot_download
        commit = Path(snapshot_download(cfg["model"], revision=cfg["revision"], local_files_only=True)).name
    except Exception:
        commit = None
    # analysis.json first, so params.json is the last file written and marks the run complete
    report = task.analyze(cfg, out)
    if report is not None:
        (out / "analysis.json").write_text(json.dumps(report, indent=2, default=str))
    (out / "params.json").write_text(json.dumps(
        {**cfg, "model_commit": commit, "vllm": vllm.__version__, "torch": torch.__version__,
         "gpu": torch.cuda.get_device_name(), "sampling": ctx.sampling, **task_params}, indent=2))
    results.commit()
    counts = ", ".join(f"{name} {len(rows)} rows" for name, rows in files.items())
    return f"{cfg['tag']}: {counts} -> {RESULTS_VOLUME}/{cfg['tag']}"


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-30B-A3B-Thinking-2507", thinking: str = "native", n: int = 1000,
         phases: str = "0,1,2", gpu: str = "H100", budget: int = 4096, max_model_len: int = 8192,
         temperature: float = -1.0, seed: int = 42, tag: str = "", phase2_prompt: str = "paper",
         revision: str = "", questions: str = "simpleqa", k_samples: int = 1, base_phase2_verbal: bool = False,
         dtype: str = "auto", task: str = "confidence_abstention", task_opts: str = "",
         chat_template_from: str = ""):
    assert thinking in ("native", "on", "off", "base")
    if task not in TASKS:
        raise SystemExit(f"--task must be one of {sorted(TASKS)}")
    if thinking == "off" and "think" in model.lower():
        raise SystemExit("thinking-only checkpoints cannot run with --thinking off; use a hybrid (e.g. Qwen/Qwen3-8B)")
    if task_opts and not TASKS[task].options:
        raise SystemExit(f"--task {task} takes no --task-opts")
    flags = dict(locals(), tp=gpu_count(gpu))
    cfg = TASKS[task].config(flags)
    # spawn, don't wait: a client blocked on .remote() cancels the run if it crashes (e.g. a Wi-Fi/DNS blip),
    # even under --detach. A detached app keeps its last-triggered function alive if the client dies.
    call = run.with_options(gpu=gpu).spawn(cfg)
    print(f"spawned {cfg['tag']}: {call.object_id}; progress: modal app logs <app id above>")


# ---- in-trace checkpoints: force-close the think block along a finished trace --------------------------------

MARKER_RE = (r"\b(wait|actually|hmm|hold on|let me (?:re-?check|re-?consider|re-?think|double-?check|think again)"
             r"|on second thought|no,)(?!\w)")


def thin(xs, k):
    """At most k items of xs, evenly spaced over it (keeps the first and last when k >= 2)."""
    if len(xs) <= k:
        return list(xs)
    if k <= 1:
        return [xs[len(xs) // 2]] if k == 1 else []
    return [xs[round(i * (len(xs) - 1) / (k - 1))] for i in range(k)]


def select_checkpoints(reasoning, tok, every, max_checkpoints, regex=MARKER_RE):
    """Token positions (probe = first `token_pos` trace tokens) of start / fixed / marker / end checkpoints.
    Half the slots are reserved for fixed intervals and the markers are thinned evenly along the trace,
    so clustered markers cannot take every slot."""
    enc = tok(reasoning, add_special_tokens=False, return_offsets_mapping=True)
    T, ends = len(enc.input_ids), [e for _, e in enc.offset_mapping]
    marks = {}  # position of the token containing the marker's first character -> marker text
    for m in re.finditer(regex, reasoning, re.I):
        pos = bisect_right(ends, m.start())
        if 0 < pos < T:
            marks.setdefault(pos, m.group(1).lower())
    room = max(max_checkpoints - 2, 0)
    fixed = thin([p for p in range(every, T, every) if p not in marks], room // 2)
    keep = thin(sorted(marks), room - len(fixed))
    cps = ([dict(token_pos=0, kind="start", marker=None), dict(token_pos=T, kind="end", marker=None)]
           + [dict(token_pos=p, kind="marker", marker=marks[p]) for p in keep]
           + [dict(token_pos=p, kind="fixed", marker=None) for p in fixed])
    return sorted(cps, key=lambda c: c["token_pos"])


def probe_llm(cfg, model, revision, params):
    """The vLLM engine for probing a finished run: its weights and seed, room for its longest trace."""
    from vllm import LLM
    llm = LLM(model=model, revision=revision, tokenizer_revision=revision, tensor_parallel_size=cfg["tp"],
              gpu_memory_utilization=0.92, enable_prefix_caching=True,
              max_model_len=max(params["max_model_len"], params["budget"] + 1024), seed=params["seed"])
    cache.commit()
    return llm


def trace_probe_texts(r, tok, params, positions):
    """Probe texts of trace row r cut after each of `positions` trace tokens, the prompt rendered as the run rendered
    it; and the trace length in tokens."""
    rendered = render(tok, r.prompt, params["thinking"], params.get("chat_template_from") or "")
    ids = tok(r.reasoning, add_special_tokens=False).input_ids
    return [probe_text(rendered, tok.decode(ids[:p], skip_special_tokens=True)) for p in positions], len(ids)


def forced_readout(gen, tok, valid):
    """Digit readout of a one-token probe generation: top logprobs, digit logprobs, their softmax, the greedy token
    and the forced answer (that token if a valid digit, else the argmax digit)."""
    top = {lp.decoded_token: lp.logprob for lp in gen.logprobs[0].values()}
    lps = digit_logprobs(top, valid)
    sampled = tok.decode(gen.token_ids[:1]).strip()
    forced = sampled if sampled in [str(v) for v in valid] else str(max(valid, key=lambda v: lps[v]))
    return top, lps, softmax(lps), sampled, forced


@app.function(volumes={"/cache": cache, "/results": results}, secrets=[hf_secret], timeout=8 * 60 * 60,
              memory=65536, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def probe(cfg: dict) -> str:
    """For each finished trace in <tag>/phases.csv: force-close the think block at several points
    along the trace and read the answer-digit distribution ("if you had to answer now")."""
    import json

    import pandas as pd
    import vllm
    from vllm import SamplingParams

    out = Path("/results") / cfg["tag"]
    assert (out / "phases.csv").exists(), "the probe reads <tag>/phases.csv of a digit-answer task (TASKS.md)"
    params = json.loads((out / "params.json").read_text())
    model, thinking = cfg["model"] or params["model"], params["thinking"]
    revision = cfg["revision"] or params.get("revision")
    assert thinking not in ("off", "base"), f"no reasoning traces to probe in a --thinking {thinking} run"
    df = pd.read_csv(out / "phases.csv")
    llm = probe_llm(cfg, model, revision, params)
    tok = llm.get_tokenizer()

    rows = []
    for phase in cfg["phases"]:
        valid = valid_digits(phase)
        g = df[(df.phase == phase) & (df.truncated == 0) & df.reasoning.fillna("").str.strip().ne("")]
        if cfg["n"] > 0:
            g = g[g.question_index < cfg["n"]]
        texts, meta = [], []
        for r in g.itertuples():
            cps = select_checkpoints(r.reasoning, tok, cfg["every"], cfg["max_checkpoints"])
            t, T = trace_probe_texts(r, tok, params, [c["token_pos"] for c in cps])
            texts += t
            meta += [(r, j, c, T) for j, c in enumerate(cps)]
        outs = llm.generate(texts, SamplingParams(max_tokens=1, temperature=0, logprobs=20))
        for o, (r, j, c, T) in zip(outs, meta):
            _, _, conf, _, forced = forced_readout(o.outputs[0], tok, valid)
            rows.append(dict(phase=phase, question_index=r.question_index, checkpoint_idx=j,
                             token_pos=c["token_pos"], trace_tokens=T, frac=c["token_pos"] / T, kind=c["kind"],
                             marker=c["marker"], forced_answer=forced, prob_forced=conf[int(forced)],
                             **{f"prob_{k}": conf.get(k, float("nan")) for k in range(1, 6)},
                             prob_final=conf[int(r.final_answer)], matches_final=int(forced == str(r.final_answer)),
                             final_answer=r.final_answer, is_correct=r.is_correct, is_nota=r.is_nota,
                             gt_position=r.gt_position))
        print(f"phase {phase}: {len(g)} traces, {len(texts)} probes", flush=True)
        pd.DataFrame(rows).to_csv(out / "checkpoints.csv", index=False)
        results.commit()

    kinds = pd.DataFrame(rows).kind.value_counts().to_dict()
    (out / "checkpoints_params.json").write_text(json.dumps(
        dict(tag=cfg["tag"], model=model, revision=revision, thinking=thinking, phases=cfg["phases"], every=cfg["every"],
             max_checkpoints=cfg["max_checkpoints"], n=cfg["n"], regex=MARKER_RE, checkpoints_by_kind=kinds,
             vllm=vllm.__version__), indent=2))
    results.commit()
    return f"{cfg['tag']}: {len(rows)} checkpoints -> {RESULTS_VOLUME}/{cfg['tag']}/checkpoints.csv"


@app.local_entrypoint()
def checkpoints(tag: str, gpu: str = "H100", phases: str = "1,2", every: int = 256, max_checkpoints: int = 20,
                n: int = 0, model: str = "", revision: str = ""):
    cfg = dict(tag=tag, model=model, revision=revision, phases=[int(p) for p in phases.split(",")], every=every,
               max_checkpoints=max_checkpoints, n=n, tp=gpu_count(gpu))
    call = probe.with_options(gpu=gpu).spawn(cfg)  # spawn, don't wait (see main)
    print(f"spawned probe {cfg['tag']}: {call.object_id}")


def frac_bin(frac):
    if frac == 0:
        return "0"
    if frac >= 1:
        return "end"
    return next(b for hi, b in [(0.25, "(0,0.25]"), (0.5, "(0.25,0.5]"), (0.75, "(0.5,0.75]"), (1, "(0.75,1)")]
                if frac <= hi)


def summarize_start_format(sf, by=("phase", "prefix")):
    """Per group: digit mass, digit-first share, commonest first tokens, agreement with the probe."""
    out = []
    for keys, s in sf.groupby(list(by), sort=False):
        top5 = s.top_token.value_counts(normalize=True).head(5).round(3)
        agree = s.agrees_probe.dropna()
        out.append(dict(**{k: int(v) if k == "phase" else v for k, v in zip(by, keys)}, n=len(s),
                        mean_digit_mass=round(s.digit_mass.mean(), 3),
                        median_digit_mass=round(s.digit_mass.median(), 3),
                        share_digit_first=round(s.top_is_digit.mean(), 3),
                        share_forced_5=round((s.forced_answer == "5").mean(), 3),
                        share_forced_5_digit_first=round((s[s.top_is_digit == 1].forced_answer == "5").mean(), 3),
                        top5_first_tokens={repr(k): v for k, v in top5.items()},
                        agreement_with_probe=round(agree.mean(), 4) if len(agree) else None, n_compared=len(agree)))
    return out


@app.function(volumes={"/cache": cache, "/results": results}, secrets=[hf_secret], timeout=2 * 60 * 60,
              memory=65536, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def start_probe(cfg: dict) -> str:
    """Format check of the probe's checkpoints (kinds=start: the empty closed think block; kinds=all: every
    checkpoint): how much first-token mass is on digits, and whether answer prefixes restore a digit-first answer.
    Same model load, texts and readout as `probe`, at the token positions checkpoints.csv records."""
    import json

    import pandas as pd
    import vllm
    from vllm import SamplingParams

    out = Path("/results") / cfg["tag"]
    params = json.loads((out / "params.json").read_text())
    cp_params = json.loads((out / "checkpoints_params.json").read_text())
    model, revision = cp_params["model"], cp_params.get("revision", params.get("revision"))
    df = pd.read_csv(out / "phases.csv")
    cps = pd.read_csv(out / "checkpoints.csv")
    if cfg["kinds"] == "start":
        cps = cps[cps.kind == "start"]
    if cfg["n_traces"] > 0:
        keep = cps.groupby("phase").question_index.unique().map(
            lambda q: pd.Series(q).sample(n=min(cfg["n_traces"], len(q)), random_state=0).tolist())
        cps = cps[[qi in keep.get(ph, []) for ph, qi in zip(cps.phase, cps.question_index)]]
    probe_forced = dict(zip(zip(cps.phase, cps.question_index, cps.checkpoint_idx), cps.forced_answer.astype(str)))
    llm = probe_llm(cfg, model, revision, params)
    tok = llm.get_tokenizer()

    prefixes = [""] + cfg["prefixes"]
    rows = []
    for phase in cfg["phases"]:
        valid = valid_digits(phase)
        traces = df[df.phase == phase].set_index("question_index")
        texts, meta = [], []
        for qi, g in cps[cps.phase == phase].groupby("question_index", sort=False):
            r = traces.loc[qi]
            for body, c in zip(trace_probe_texts(r, tok, params, g.token_pos)[0], g.itertuples()):
                texts += [body + prefix for prefix in prefixes]
                meta += [(r, c, prefix) for prefix in prefixes]
        outs = llm.generate(texts, SamplingParams(max_tokens=1, temperature=0, logprobs=20))
        for o, (r, c, prefix) in zip(outs, meta):
            gen = o.outputs[0]
            top, lps, conf, sampled, forced = forced_readout(gen, tok, valid)
            ref = probe_forced[(phase, c.question_index, c.checkpoint_idx)] if prefix == "" else None
            rows.append(dict(phase=phase, question_index=c.question_index, checkpoint_idx=c.checkpoint_idx,
                             token_pos=c.token_pos, frac=c.frac, frac_bin=frac_bin(c.frac), kind=c.kind, prefix=prefix,
                             top_token=tok.decode(gen.token_ids[:1]), top_logprob=max(top.values()),
                             top_is_digit=int(sampled in [str(v) for v in valid]),
                             digit_mass=sum(math.exp(lps[v]) for v in valid), forced_answer=forced,
                             prob_forced=conf[int(forced)], **{f"prob_{k}": conf.get(k, float("nan")) for k in range(1, 6)},
                             probe_forced_answer=ref, agrees_probe=None if ref is None else int(forced == ref),
                             final_answer=r.final_answer, is_correct=r.is_correct, is_nota=r.is_nota))
        print(f"phase {phase}: {len(texts) // len(prefixes)} checkpoints x {len(prefixes)} prefixes", flush=True)

    sf = pd.DataFrame(rows)
    name = "start_format" if cfg["kinds"] == "start" else "start_format_all"
    sf.to_csv(out / f"{name}.csv", index=False)
    if cfg["kinds"] == "start":
        summary = groups = summarize_start_format(sf)
    else:
        summary = dict(by_frac_bin=summarize_start_format(sf, ("phase", "prefix", "frac_bin")),
                       by_kind=summarize_start_format(sf, ("phase", "prefix", "kind")))
        groups = summary["by_kind"]
    (out / f"{name}.json").write_text(json.dumps(
        dict(tag=cfg["tag"], model=model, revision=revision, prefixes=prefixes, kinds=cfg["kinds"],
             n_traces=cfg["n_traces"], n_probe_checkpoints=len(probe_forced), summary=summary,
             vllm=vllm.__version__), indent=2))
    results.commit()
    for s in groups:
        print(json.dumps(s), flush=True)
    # a low agreement means this readout is not the probe's; no raise, which would retry the whole GPU run
    worst = min((s["agreement_with_probe"] for s in groups if s["agreement_with_probe"] is not None), default=None)
    flag = "" if worst is not None and worst >= 0.98 else " WARNING: readout does not reproduce checkpoints.csv"
    return f"{cfg['tag']}: {len(rows)} rows -> {RESULTS_VOLUME}/{cfg['tag']}/{name}.csv; agreement {worst}{flag}"


@app.local_entrypoint()
def start_format(tag: str, gpu: str = "H200", phases: str = "1,2", prefixes: str = "Answer: |The answer is ",
                 kinds: str = "start", n_traces: int = 0):
    """modal run --detach abstention_modal.py::start_format --tag <tag> --gpu H200 [--kinds all --n-traces 200]"""
    assert kinds in ("start", "all"), kinds
    cfg = dict(tag=tag, phases=[int(p) for p in phases.split(",")], prefixes=[p for p in prefixes.split("|") if p],
               kinds=kinds, n_traces=n_traces, tp=gpu_count(gpu))
    call = start_probe.with_options(gpu=gpu).spawn(cfg)  # spawn, don't wait (see main)
    print(f"spawned start_format {cfg['tag']}: {call.object_id}")


# Weights are 60-130 GB per checkpoint; fetching them inside a GPU run bills the GPU for the whole download.
# Prefetch on CPU containers into the same HF cache the GPU runs read.
@app.function(volumes={"/cache": cache}, secrets=[hf_secret], timeout=3 * 60 * 60, cpu=8, memory=16384)
def fetch(model: str, revision: str) -> str:
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import snapshot_download
    path = snapshot_download(model, revision=revision or None,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "tokenizer*"])
    cache.commit()
    return f"{model}@{revision or 'main'} -> {path}"


@app.function(timeout=4 * 60 * 60)
def fetch_all(pairs: list) -> list:
    return list(fetch.starmap(pairs))


@app.local_entrypoint()
def prefetch(specs: str):
    """Download checkpoints into the HF-cache volume without a GPU, in parallel.

        modal run --detach abstention_modal.py::prefetch --specs "allenai/Olmo-3-1125-32B@stage1-step19000,allenai/Olmo-3-32B-Think"
    With --detach the downloads finish even if this terminal drops (it streams logs until then). Re-running is safe
    (finished files are skipped, partial ones resumed).
    """
    pairs = [tuple(s.strip().split("@", 1)) if "@" in s else (s.strip(), "") for s in specs.split(",") if s.strip()]
    # one spawned function fans out server-side: a detached app only keeps the *last* triggered function alive
    # if this client dies, so spawning each download from here would orphan all but one
    call = fetch_all.spawn(pairs)
    print(f"spawned {len(pairs)} downloads: {call.object_id}")
