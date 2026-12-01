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
