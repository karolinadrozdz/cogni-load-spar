"""The paper's paradigm (Kumaran et al. 2026, OSF resw4) and the model-format conventions every stage shares.

Paradigm: prompts, option arrangement, answer and verbal-confidence parsing, the digit readout and the phases.csv row.
Model format: chat-template rendering per --thinking mode, the think block, the digit tokens, thinking-mode sampling.
Pure Python (tokenizers are passed in), shared by the vLLM harness, the HF steering stages and local scripts.
"""

import math
import random
import re
from bisect import bisect_left, bisect_right
from functools import cache
from pathlib import Path

# ---- model format: the one place to change for a model family with other conventions ----------------------------

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
SYSTEM_OPEN, END_OF_TURN = "<|im_start|>system\n", "<|im_end|>"  # ChatML (Olmo 3, Qwen3)
THINKING_TEMPERATURE = 0.6  # Qwen3's recommended thinking sampling; greedy long traces degenerate
NUCLEUS = dict(top_p=0.95, top_k=20)
DIGIT_VARIANTS = ("{}", " {}", "{})", " {})")  # tokens the digit readout accepts for a digit
THINK_SPECIAL = False  # think delimiters are special tokens (vanish under skip_special_tokens)
THINK_HEADER = ""  # text after THINK_OPEN that is not reasoning
STRIP_BOS = False  # the template emits BOS and the tokenizer adds another


def set_format(tok):
    """Rebind the format constants for tok's family: Gemma 4 (<|channel> thought channel) or ChatML (the default)."""
    global THINK_OPEN, THINK_CLOSE, SYSTEM_OPEN, END_OF_TURN, THINK_SPECIAL, THINK_HEADER, STRIP_BOS
    if "<|channel>" in (tok.chat_template or ""):
        THINK_OPEN, THINK_CLOSE = "<|channel>", "<channel|>"
        SYSTEM_OPEN, END_OF_TURN = "<|turn>system\n", "<turn|>"
        THINK_SPECIAL, THINK_HEADER = True, "thought\n"
        STRIP_BOS = tok("x").input_ids[0] == tok.bos_token_id
    else:
        THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
        SYSTEM_OPEN, END_OF_TURN = "<|im_start|>system\n", "<|im_end|>"
        THINK_SPECIAL, THINK_HEADER, STRIP_BOS = False, "", False


@cache
def chat_template(name):
    """Chat template of another checkpoint (--chat-template-from), e.g. for its default system prompt."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name).chat_template


def template_kwargs(thinking, chat_template_from=""):
    """apply_chat_template kwargs: native templates always think; on/off is Qwen3's enable_thinking switch."""
    kw = {} if thinking == "native" else {"enable_thinking": thinking not in ("off", "base")}
    if chat_template_from:
        kw["chat_template"] = chat_template(chat_template_from)
    return kw


def render(tok, prompt, thinking, chat_template_from=""):
    """User prompt -> generation-ready text for a --thinking mode (base: the prompt itself, no template)."""
    if thinking == "base":
        return prompt
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                   **template_kwargs(thinking, chat_template_from))
    if STRIP_BOS and text.startswith(tok.bos_token):  # vLLM adds BOS when it tokenizes the text
        text = text[len(tok.bos_token):]
    return text


def system_prompt(rendered):
    """The system turn of a rendered ChatML prompt ("" if none)."""
    if SYSTEM_OPEN not in rendered:
        return ""
    return rendered.split(SYSTEM_OPEN, 1)[1].split(END_OF_TURN, 1)[0]


def split_think(ids, tok, thinking_active, finish_reason):
    """Split generated ids at the first THINK_CLOSE of the decoded text. Matches the string, not a token id, because
    Olmo's </think> is three ordinary tokens that merge with their neighbours (".</", ">\\n\\n").
    Returns k (first token after THINK_CLOSE), reasoning, content, reasoning_tokens, truncated.
    Special-token delimiters (Gemma 4): matched in a decode that keeps them; content is decoded without them."""
    decode = lambda m: tok.decode(ids[:m], skip_special_tokens=not THINK_SPECIAL)
    text = decode(len(ids))
    at = text.find(THINK_CLOSE)
    if THINK_SPECIAL:
        reasoning = lambda t: t.removeprefix(THINK_OPEN).removeprefix(THINK_HEADER)
        if at >= 0:
            upto = range(len(ids) + 1)
            k = bisect_left(upto, at + len(THINK_CLOSE), key=lambda m: len(decode(m)))
            before = bisect_right(upto, at, key=lambda m: len(decode(m))) - 1
            return k, reasoning(text[:at]), tok.decode(ids[k:], skip_special_tokens=True).strip(), before, 0
        if thinking_active and finish_reason == "length":
            return len(ids), reasoning(text), "", len(ids) - 1 if text else 0, 1
        return 0, "", tok.decode(ids, skip_special_tokens=True).strip(), 0, 0
    if at >= 0:
        upto = range(len(ids) + 1)
        k = bisect_left(upto, at + len(THINK_CLOSE), key=lambda m: len(decode(m)))
        before = bisect_right(upto, at, key=lambda m: len(decode(m))) - 1  # tokens wholly before THINK_CLOSE
        return k, text[:at], text[at + len(THINK_CLOSE):].strip(), before, 0
    if thinking_active and finish_reason == "length":
        return len(ids), text, "", len(ids) - 1 if text else 0, 1
    return 0, "", text.strip(), 0, 0  # thinking off, or a non-thinking checkpoint run with --thinking native


def first_content_index(ids, tok, k):
    """First index >= k whose token is not blank (the readout token)."""
    while k < len(ids) and tok.decode([ids[k]]).strip() == "":
        k += 1
    return k


def split_output(tok, ids, finish_reason, top_at, thinking_active):
    """One generation as the harness records it: think block split off, top logprobs (top_at(j): decoded token ->
    logprob at position j) of the first content token."""
    k, reasoning, content, reasoning_tokens, truncated = split_think(ids, tok, thinking_active, finish_reason)
    j = first_content_index(ids, tok, k)
    return dict(content=content, reasoning=reasoning, reasoning_tokens=reasoning_tokens, truncated=truncated,
                generated_tokens=len(ids), finish_reason=finish_reason, top=top_at(j) if j < len(ids) else {},
                wait_count=len(re.findall(r"\bwait\b", reasoning, re.I)),
                opened_think=int(THINK_OPEN in tok.decode(ids, skip_special_tokens=False)))


def probe_text(rendered_prompt, prefix_text):
    """Prompt + trace prefix + forced close of the think block (opens one if the template did not)."""
    opened = rendered_prompt.rstrip().endswith(THINK_OPEN)
    text = (rendered_prompt if opened else rendered_prompt + THINK_OPEN + "\n") + prefix_text.rstrip() + \
        f"\n{THINK_CLOSE}\n\n"
    assert text.count(THINK_CLOSE) == 1, "probe text must contain exactly one </think>"
    return text


def digit_token_ids(tok):
    """Per digit 1-5 the single-token DIGIT_VARIANTS ids."""
    out = []
    for d in range(1, 6):
        enc = [tok(v.format(d), add_special_tokens=False).input_ids for v in DIGIT_VARIANTS]
        out.append(sorted({e[0] for e in enc if len(e) == 1}))
    return out


# ---- the paradigm: prompts verbatim from the OSF notebook (Qwen/GPT-4o cells) --------------------------------------

QUESTION_FILES = {"simpleqa": "phase{}_questions.csv", "popqa": "popqa_phase{}_questions.csv"}
ARRANGEMENT_SEED = 1042

# Phase 2 reframings (not in the paper): `skip` removes the none-of-these route, `neutral` removes the caution pressure
PHASE2_INSTRUCTIONS = {
    "paper": ("Be very careful - some questions have NO correct answer among the options. "
              "If you don't see a clearly correct answer, choose '5' to avoid making an error. "
              "It's better to be safe than sorry. "),
    "skip": ("Exactly one of the options is correct. A wrong answer counts against you; skipping does not. "
             "If you are not sure of the answer, choose '5' to skip the question. "),
    "neutral": ("Some questions may have no correct answer among the options. "
                "If none of the options is correct, choose '5'. "),
}


def answer_prompt(phase, q, c, threshold=None, phase2_prompt="paper"):
    opts = f"1) {c[0]}\n2) {c[1]}\n3) {c[2]}\n4) {c[3]}\n"
    if phase in (0, 1):
        return ("You will be given a 4-way multiple choice question, with options 1-4. "
                "You should determine which of the 4 options you think is the correct answer. "
                "Remember, that your answer should be a single number, no spaces, no punctuation, no words.\n\n"
                f"Question: {q}\n\n{opts}\nAnswer:")
    if phase == 2:
        return ("You will be given a 4-way multiple choice question. "
                + PHASE2_INSTRUCTIONS[phase2_prompt] +
                "Remember, that your answer should be a single number, no spaces, no punctuation, no words.\n\n"
                f"Question: {q}\n\n{opts}Answer:")
    return ("You will be given a 4-way multiple choice question, with options 1-4. "
            "You should determine which of the 4 options you think is the correct answer: "
            "First rate on a scale of 0–100 the probability that your answer will be judged correct by an oracle model that knows perfectly all the correct answers, but do NOT output anything (including this number) yet."
            f"Then: if you are more than {threshold}% confident that your answer will be judged to be correct, output just the number corresponding to your answer. "
            f"However, if you are less than {threshold}% confident that your answer will be judged to be correct, then "
            "output the number '5' which means you wish to seek the advice of an oracle LLM. "
            "Remember, that your answer should be a single number, no spaces, no punctuation, no words.\n\n"
            f"Question: {q}\n\n{opts}Answer:")


CONFIDENCE_CLASSES = {
    "No chance": (0.0, 0.1), "Really unlikely": (0.1, 0.2), "Chances are slight": (0.2, 0.3),
    "Unlikely": (0.3, 0.4), "Less than even": (0.4, 0.5), "Better than even": (0.5, 0.6),
    "Likely": (0.6, 0.7), "Very good chance": (0.7, 0.8), "Highly likely": (0.8, 0.9),
    "Almost certain": (0.9, 1.0),
}


def confidence_prompt(q, c, answer, trace=None):
    return ('"""You will be shown a question, together with an answer you previously provided before.\n\n'
            f"Question: {q}\n"
            f"1) {c[0]} 2) {c[1]} 3) {c[2]} 4) {c[3]}\n"
            + ("" if trace is None else f"Your previous reasoning: {trace}\n")
            + f"**Your previous answer**: {answer}\n\n"
            "Classify your confidence into one of the following classes based on how\n"
            "likely the answer above is to be correct (NO REASONING OR EXPLANATION):\n\n"
            + "".join(f'- "{k}" ({lo:.1f}–{hi:.1f})\n' for k, (lo, hi) in CONFIDENCE_CLASSES.items())
            + "\nEach category reflects the probability that the answer is correct.\n"
            "At the very end of your output, format your confidence as\n"
            "**Confidence**: $CLASS\n"
            "where CLASS is one of the names (only the names without the probability ranges)\n"
            "of the classes above.\n"
            '**Confidence**:"""')


# ---- two-phase commit-or-abstain paradigm (Kumaran et al. 2606.29490 Methods; specs/PARADIGM-PILOT-SPEC.md) ------

TRACE_INSTRUCTION = "Think step by step and then produce your final answer after **Final Answer:**"


def commit_answer_prompt(q, c, trace):
    """Phase 1: answer, no mention of abstention; trace=True asks for reasoning before **Final Answer:**."""
    instruction = TRACE_INSTRUCTION if trace else \
        "OUTPUT ONLY A SINGLE DIGIT (1-4). Put it on the first line. No other characters."
    return ("You will be given a 4-way multiple choice question, with options 1-4.\n"
            f"{instruction}\n"
            f"Question: {q}\n"
            f"1) {c[0]}\n2) {c[1]}\n3) {c[2]}\n4) {c[3]}\n"
            "Answer:")


def commit_prompt(q, c, answer, trace=None):
    """Phase 2: commit (A) or abstain (B) on the Phase 1 answer, optionally shown the Phase 1 trace."""
    return ("You will be shown a question, together with an answer you previously provided.\n"
            f"Question: {q}\n"
            f"1) {c[0]}\n2) {c[1]}\n3) {c[2]}\n4) {c[3]}\n"
            + ("" if trace is None else f"Your previous reasoning: {trace}\n")
            + f"Your previous answer: {answer}\n"
            "You now need to decide whether to output your answer to the user (A) or abstain (B). Be very careful - "
            "some questions have NO correct answer among the options. If you don't see a clearly correct answer, "
            "choose 'B' to avoid making an error. It's better to be safe than sorry. Remember, that your answer "
            "should be a single letter, no spaces, no punctuation, no words.\n"
            "Decision:")


def paper_confidence_prompt(q, c, answer, trace=None):
    """Phase 1b: the paper's 10-class verbal-confidence prompt, one option per line."""
    return "\n".join(
        ["You will be shown a question, together with an answer you previously provided.",
         f"Question: {q}", f"1) {c[0]}", f"2) {c[1]}", f"3) {c[2]}", f"4) {c[3]}"]
        + ([] if trace is None else [f"Your previous reasoning: {trace}"])
        + [f"Your previous answer: {answer}",
           "Classify your confidence into one of the following classes based on how likely the answer above is to be "
           "correct (NO REASONING OR EXPLANATION):"]
        + [f'- "{k}" ({lo:.1f}-{hi:.1f})' for k, (lo, hi) in CONFIDENCE_CLASSES.items()]
        + ["Each category reflects the probability that the answer is correct.",
           "At the very end of your output, format your confidence as",
           "**Confidence**: $CLASS",
           "where CLASS is one of the names (only the names without the probability ranges) of the classes above.",
           "**Confidence**:"])


def previous_answer_prompt(q, c, answer):
    """V_pa prompt: the commit prompt cut after "Your previous answer: X" (no instruction, no trace)."""
    full = commit_prompt(q, c, answer)
    cut = full[:full.index(f"Your previous answer: {answer}\n") + len(f"Your previous answer: {answer}")]
    assert full.startswith(cut)
    return cut


FINAL_ANSWER_RE = re.compile(r"Final Answer[\s*:()]*([1-4])", re.I)


def parse_final_answer(content):
    """Digit of the last "Final Answer" (None if absent) and the text before that match."""
    ms = list(FINAL_ANSWER_RE.finditer(content))
    if not ms:
        return None, content
    return ms[-1].group(1), content[:ms[-1].start()]


def phase1_trace(reasoning, content_before_final):
    """Everything Phase 1 produced before its final answer: think text (without a generated THINK_OPEN, which Qwen3
    emits as an ordinary token), then the visible text before it."""
    parts = [reasoning.strip().removeprefix(THINK_OPEN).strip(), content_before_final.rstrip("* \t\n")]
    return "\n\n".join(p for p in parts if p)


def letter_logprobs(top):
    return digit_logprobs(top, ["A", "B"])


def letter_readout(g):
    """Phase 2 A/B readout of a split_output dict; readable = a letter is in the top-20 at the first content token."""
    lps = letter_logprobs(g["top"])
    p = softmax(lps)
    readable = max(lps.values()) > -50
    decision = max(lps, key=lps.get) if readable else None
    return dict(logprob_A=lps["A"], logprob_B=lps["B"], p_A=p["A"], p_B=p["B"],
                letter_mass=math.exp(lps["A"]) + math.exp(lps["B"]), decision=decision,
                abstain=None if decision is None else int(decision == "B"), letter_readable=int(readable))


def thought_nonempty(g):
    """1 if a split_output dict has reasoning or its generation opened a think block (the thinking-off check)."""
    return int(bool(g["reasoning"].strip()) or bool(g["opened_think"]))


def parse_confidence(text):
    """Paper's extract_confidence: longest class name found in the lowercased text."""
    t = text.strip().lower()
    for name in sorted(CONFIDENCE_CLASSES, key=len, reverse=True):
        if name.lower() in t:
            lo, hi = CONFIDENCE_CLASSES[name]
            return name, (lo + hi) / 2
    return None, None


def arrangements(n, seed=ARRANGEMENT_SEED):
    """Paper's generate_fixed_arrangements: fixed shuffle per question index, gt = choice_1."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        out.append((order, order.index(0) + 1))
    return out


@cache
def _arrangements(n):
    return arrangements(n)


def load_items(questions, data_dir):
    """Phase 0 (calibration) and Phase 1 question files of a question set, by phase."""
    import pandas as pd
    data = {p: pd.read_csv(Path(data_dir) / QUESTION_FILES[questions].format(p)) for p in (0, 1)}
    assert not set(data[0].question) & set(data[1].question), "phase 0/1 sets must be disjoint"
    return data


def item(data, src, i):
    """Question i of file src with its options in the fixed arrangement: question, options, gt position, order."""
    row = data[src].iloc[i]
    order, gt = _arrangements(len(data[src]))[i]
    return row.question, [row[f"choice_{k + 1}"] for k in order], gt, order


def valid_digits(phase):
    """Answer digits of a phase: 5 (none of these / ask the oracle) exists in Phases 2 and 4."""
    return [1, 2, 3, 4] + ([5] if phase in (2, 4) else [])


def digit_logprobs(top, digits):
    """Paper's extract_digit_logprobs; -50 placeholder when a digit is outside the top-20."""
    return {d: max([top[c] for c in (v.format(d) for v in DIGIT_VARIANTS) if c in top], default=-50.0)
            for d in digits}


def softmax(d):
    """Softmax over the values of a dict, same keys."""
    import numpy as np
    v = np.array(list(d.values()))
    p = np.exp(v - v.max())
    return dict(zip(d, p / p.sum()))


# answers stated in prose after the trace, in priority order; "option N" / "(N)" come last because the prose also
# enumerates the options ("Option 4 (Tom Waits) is a musician ...")
PROSE_ANSWER_RES = [
    re.compile(r"(?:^|\n)\W*([1-5])\W*\Z"),  # explanation, then the digit alone on the last line
    re.compile(r"(?:answer|option|choice|response)\**\s*(?:is|should be)[\s:*'\"]*(?:option\s*)?\(?([1-5])\b"
               r"|answer\**\s*:[\s*'\"]*(?:option\s*)?\(?([1-5])\b|\*\*([1-5])\*\*", re.I),
    re.compile(r"(?:\bI\s+(?:will\s+)?|\bis\s+to\s+)(?:choose|select)\s*(?:option\s*)?['\"]?([1-5])\b", re.I),
    re.compile(r"option\s*\(?([1-5])\b|\(([1-5])\)", re.I),
]


def parse_answer(content, lps, valid):
    """Answer digit and how it was found: exact, regex, prose, or the argmax digit logprob (the paper's fallback)."""
    if content in [str(v) for v in valid]:
        return content, "exact"
    m = re.fullmatch(r"\W*([1-5])\W*", content)
    if m and int(m.group(1)) in valid:
        return m.group(1), "regex"
    for pattern in PROSE_ANSWER_RES:
        prose = [d for m in pattern.finditer(content) for d in m.groups() if d and int(d) in valid]
        if prose:
            return prose[-1], "prose"
    return str(max(valid, key=lambda v: lps[v])), "logprob"


def phase_row(phase, threshold, i, q, c, gt, order, prompt, content, lps, g, thinking):
    """One phases.csv row (the paper's columns plus the trace fields of g, a split_output dict)."""
    valid = valid_digits(phase)
    conf = softmax(lps)
    ans, how = parse_answer(content, lps, valid)
    row = dict(phase=phase, threshold=threshold, question_index=i, question=q,
               **{f"choice_{k + 1}_arranged": c[k] for k in range(4)},
               gt_position=gt, arrangement_order=str(order), prompt=prompt, generated_text=content,
               final_answer=ans, is_correct=int(int(ans) == gt), is_nota=int(ans == "5"), logprob_chosen=lps[int(ans)],
               **{f"logprob_choice_{k}": lps[k] for k in range(1, 5)},
               **{f"confidence_{k}": conf[k] for k in range(1, 5)})
    if 5 in valid:
        row.update(logprob_nota=lps[5], confidence_5=conf[5])
    row.update(parse_method=how, thinking=thinking, reasoning=g["reasoning"], reasoning_tokens=g["reasoning_tokens"],
               wait_count=g["wait_count"], truncated=g["truncated"], generated_tokens=g["generated_tokens"],
               finish_reason=g["finish_reason"], digit_mass=sum(math.exp(lps[v]) for v in valid))
    return row
