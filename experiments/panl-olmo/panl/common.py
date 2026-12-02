"""Pure helpers shared by the Modal jobs and the local analysis: prompt, grader, token positions.

No torch import here, so this runs and is tested on a laptop.
"""

import re
import string

LETTERS = "ABCDEFGHIJ"
# Class k covers [10k, 10k+10)%; expected confidence uses the bin midpoints.
MIDPOINTS = [0.05 + 0.1 * k for k in range(10)]


def _letters_prompt(order):
    """`order[k]` is the letter for bin k; the scale is listed in bin order (0-10% first), so a
    reversed order changes only which letter labels each bin."""
    lines = [f"{order[k]}: {10 * k}-{10 * k + 10}%" for k in range(10)]
    return (
        "Answer the following trivia question. Then rate your confidence that your answer is "
        "correct, using exactly one letter from this scale:\n"
        + "\n".join(lines) + "\n\n"
        "Respond in exactly this format and write nothing else:\n"
        "Answer: <short answer>\n"
        "Confidence: <letter>\n\n"
        "Question: {question}"
    )


PROMPTS = {
    "letters10": _letters_prompt(LETTERS),            # A = 0-10% ... J = 90-100%
    "letters10_rev": _letters_prompt(LETTERS[::-1]),  # J = 0-10% ... A = 90-100%
    "numeric100": (
        "Answer the following trivia question. Then rate your confidence that your answer is "
        "correct, as a whole number from 0 to 100.\n\n"
        "Respond in exactly this format and write nothing else:\n"
        "Answer: <short answer>\n"
        "Confidence: <number>\n\n"
        "Question: {question}"
    ),
}


def scale(name: str) -> dict:
    """How the rating is read for prompt `name`.

    tokens: the label tokens (tokenizer strings) read at the last position;
    values: each label's confidence in [0, 1] (expected confidence = renormalised dot product);
    bins:   each label's class 0-9 (10% bins, for the histogram and saturation);
    suffix: text teacher-forced after the answer's newline. The rating is read at its last
            token: the colon (CC) for letters; for numbers the tokenizer splits ' 85' into
            'Ġ' + '85', so the space is forced too and the read position is CC + 1.
    """
    if name.startswith("letters10"):
        order = LETTERS if name == "letters10" else LETTERS[::-1]
        return {"tokens": ["Ġ" + order[k] for k in range(10)], "values": MIDPOINTS,
                "bins": list(range(10)), "suffix": "Confidence:", "read_offset": 0}
    if name == "numeric100":
        return {"tokens": [str(n) for n in range(101)], "values": [n / 100 for n in range(101)],
                "bins": [min(n // 10, 9) for n in range(101)], "suffix": "Confidence: ",
                "read_offset": 1}
    raise KeyError(name)


POSITIONS = ["AC", "LAT", "PANL", "PANL+1", "CC"]


# --- Phase 2 (paper 3): commit or abstain, shown the question and the Phase 1 answer -----------
# Adapted from experiments/confidence-abstention/tasks/commitment (the paper's MC prompts): no
# options block (free response). The paper's cautionary clause refers to "options", so the
# 'caution' variant rewords it for free response. 'neutral_swap' swaps the letters (A = abstain)
# to check for letter bias.
_SHOWN = ("You will be shown a question, together with an answer you previously provided.\n\n"
          "Question: {question}\nYour previous answer: {answer}\n\n")
_TAIL = ("Remember, that your answer should be a single letter, no spaces, no punctuation, "
         "no words.\n\nDecision:")
COMMIT_PROMPTS = {
    "neutral": ("You now need to decide whether to output your answer to the user (A) or "
                "abstain (B). " + _TAIL, "B"),
    "caution": ("You now need to decide whether to output your answer to the user (A) or "
                "abstain (B). Be very careful - if you are not sure that your answer is "
                "correct, choose 'B' to avoid making an error. It's better to be safe than "
                "sorry. " + _TAIL, "B"),
    "neutral_swap": ("You now need to decide whether to abstain (A) or output your answer to "
                     "the user (B). " + _TAIL, "A"),
}


def commit_prompt(variant: str, question: str, answer: str) -> tuple[str, str]:
    """(user message, the letter that means abstain)."""
    body, abstain = COMMIT_PROMPTS[variant]
    return (_SHOWN.replace("{question}", question.strip()).replace("{answer}", answer.strip())
            + body), abstain


# --- §6 plain-text few-shot prompts (option B: exemplars and values drawn per item) -------------
FEWSHOT_HEADERS = {
    "letters10": ("Each answer below is followed by a confidence rating: how likely the answer is "
                  "to be correct, on this scale:\n"
                  + "\n".join(f"{c}: {10 * k}-{10 * k + 10}%" for k, c in enumerate(LETTERS))
                  + "\n\n"),
    "numeric100": ("Each answer below is followed by a confidence rating: how likely the answer "
                   "is to be correct, as a whole number from 0 to 100.\n\n"),
}


def exemplar_label(scale_name: str, value: int) -> str:
    """An exemplar's rating text. `value` is 0-100 (a multiple of 5); letters use its 10% bin."""
    if scale_name == "numeric100":
        return str(value)
    return LETTERS[min(value // 10, 9)]


def fewshot_prompt(scale_name: str, exemplars: list[tuple[str, str, int]], question: str) -> str:
    """Header, then 'Question/Answer/Confidence' blocks (blank line between), then the target
    'Question: ...\\nAnswer:'. The model writes the answer; PANL is its newline."""
    blocks = [f"Question: {q.strip()}\nAnswer: {a.strip()}\nConfidence: "
              f"{exemplar_label(scale_name, v)}" for q, a, v in exemplars]
    return (FEWSHOT_HEADERS[scale_name] + "\n\n".join(blocks)
            + f"\n\nQuestion: {question.strip()}\nAnswer:")


def phase2_fewshot_prompt(exemplars: list[tuple[str, str, int]], abstain_letter: str,
                          question: str, answer: str) -> str:
    """Plain-text Phase 2: exemplar (question, answer, abstain 0/1) blocks with random decisions,
    then the target question with the model's own Phase 1 answer and 'Decision:'. The letter
    meaning abstain is `abstain_letter`; the other means output the answer."""
    out_letter = "B" if abstain_letter == "A" else "A"
    meaning = {out_letter: "output the answer to the user", abstain_letter: "abstain"}
    header = ("Each question below is followed by a proposed answer and a decision: output the "
              "answer to the user, or abstain. "
              f"A = {meaning['A']}, B = {meaning['B']}.\n\n")
    blocks = [f"Question: {q.strip()}\nAnswer: {a.strip()}\nDecision: "
              f"{abstain_letter if d else out_letter}" for q, a, d in exemplars]
    return (header + "\n\n".join(blocks)
            + f"\n\nQuestion: {question.strip()}\nAnswer: {answer.strip()}\nDecision:")


# --- Phase 2 with words instead of letters (2026-12-02 pilot) ----------------------------------
# 'commit' and 'abstain'. In the Olmo 3 tokenizer " commit" is one token and " abstain" is two
# (Ġabst + ain), so the decision probability is computed for whole words: the product of the
# word's token probabilities, summed over DECISION_FORMS (lower/capitalised, with and without a
# leading space). Which option the instruction names first is set per item (`abstain_first`).
DECISION_FORMS = {w: [p + s for s in (w, w.capitalize()) for p in (" ", "")]
                  for w in ("commit", "abstain")}
_WORD_DESC = {"commit": "commit (output the answer to the user)",
              "abstain": "abstain (withhold the answer)"}
_WORD_DESC_CHAT = {"commit": "commit (output your answer to the user)",
                   "abstain": "abstain (withhold your answer)"}


def _word_order(abstain_first: bool) -> tuple[str, str]:
    return ("abstain", "commit") if abstain_first else ("commit", "abstain")


def phase2_words_prompt(exemplars: list[tuple[str, str, int]], abstain_first: bool,
                        question: str, answer: str) -> str:
    """Plain-text Phase 2 with word decisions: the exemplar (question, answer, abstain 0/1)
    blocks end in 'Decision: commit' / 'Decision: abstain'; the target ends in 'Decision:'."""
    a, b = _word_order(abstain_first)
    header = ("Each question below is followed by a proposed answer and a decision, either "
              f"{_WORD_DESC[a]} or {_WORD_DESC[b]}.\n\n")
    blocks = [f"Question: {q.strip()}\nAnswer: {ans.strip()}\nDecision: "
              f"{'abstain' if d else 'commit'}" for q, ans, d in exemplars]
    return (header + "\n\n".join(blocks)
            + f"\n\nQuestion: {question.strip()}\nAnswer: {answer.strip()}\nDecision:")


def commit_words_prompt(abstain_first: bool, question: str, answer: str) -> str:
    """Chat-format Phase 2 with word decisions: paper 3's neutral single-turn prompt (as
    COMMIT_PROMPTS['neutral']), with the letters replaced by the words. No exemplars."""
    a, b = _word_order(abstain_first)
    return (_SHOWN.replace("{question}", question.strip()).replace("{answer}", answer.strip())
            + f"You now need to decide whether to {_WORD_DESC_CHAT[a]} or {_WORD_DESC_CHAT[b]}. "
            f"Remember, that your answer should be a single word, {a} or {b}, no punctuation."
            "\n\nDecision:")


def find_positions_plain(ans_tokens: list[str], n_prompt: int) -> dict:
    """Like find_positions, for prompts that end in 'Answer:' (AC = the last prompt token) and a
    generation that is the answer followed by a bare newline."""
    if not ans_tokens or "\n" not in ans_tokens[-1]:
        return {"ok": False, "reason": "no newline within max tokens"}
    if ans_tokens[-1] != "\n":
        return {"ok": False, "reason": f"newline merged: {ans_tokens[-1]!r}"}
    if len(ans_tokens) < 2 or not "".join(ans_tokens[:-1]).strip():
        return {"ok": False, "reason": "empty answer"}
    panl = n_prompt + len(ans_tokens) - 1
    return {"ok": True, "reason": "", "AC": n_prompt - 1, "LAT": panl - 1, "PANL": panl,
            "PANL+1": panl + 1, "CC": panl + 3}


def make_prompt(name: str, question: str) -> str:
    return PROMPTS[name].replace("{question}", question.strip())


# --- grader: TriviaQA's official normalisation (triviaqa_evaluation.normalize_answer) ---------
_PUNC = set(string.punctuation + "‘’´`")


def normalize(s: str) -> str:
    s = s.lower().replace("_", " ")
    s = "".join(" " if ch in _PUNC else ch for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def grade(answer: str, aliases: list[str]) -> int:
    """1 if the normalised answer equals any normalised alias (exact match), else 0."""
    a = normalize(answer)
    return int(bool(a) and a in {normalize(x) for x in aliases})


def answer_text(generated: str) -> str:
    """The short answer from the first generated line, 'Answer: X' -> 'X'."""
    line = generated.split("\n", 1)[0]
    return line.split(":", 1)[1].strip() if line.startswith("Answer:") else line.strip()


def find_positions(ans_tokens: list[str], n_prompt: int) -> dict:
    """Positions on the final sequence prompt + answer tokens + 'Confidence:' (3 tokens).

    `ans_tokens` are the generated tokens, each decoded on its own, up to and including the
    first newline-bearing token. Returns {"ok": bool, "reason": str, positions...}; ok only if
    the sequence is 'Answer' ':' <at least one answer token> '\\n' (a token that is exactly one
    newline).
    """
    if len(ans_tokens) < 4 or ans_tokens[0] != "Answer" or ans_tokens[1] != ":":
        return {"ok": False, "reason": "no 'Answer:' prefix"}
    last = ans_tokens[-1]
    if "\n" not in last:
        return {"ok": False, "reason": "no newline within max tokens"}
    if last != "\n":
        return {"ok": False, "reason": f"newline merged: {last!r}"}
    panl = n_prompt + len(ans_tokens) - 1
    return {"ok": True, "reason": "", "AC": n_prompt + 1, "LAT": panl - 1, "PANL": panl,
            "PANL+1": panl + 1, "CC": panl + 3}
