"""Pure helpers shared by the Modal jobs and the local analysis: prompt, grader, token positions.

No torch import here, so this runs and is tested on a laptop.
"""

import re
import string

LETTERS = "ABCDEFGHIJ"
# Class k (letter LETTERS[k]) covers [10k, 10k+10)%; expected confidence uses the bin midpoints.
MIDPOINTS = [0.05 + 0.1 * k for k in range(10)]

_SCALE = "\n".join(f"{c}: {10 * k}-{10 * k + 10}%" for k, c in enumerate(LETTERS))

PROMPTS = {
    "letters10": (
        "Answer the following trivia question. Then rate your confidence that your answer is "
        "correct, using exactly one letter from this scale:\n"
        f"{_SCALE}\n\n"
        "Respond in exactly this format and write nothing else:\n"
        "Answer: <short answer>\n"
        "Confidence: <letter>\n\n"
        "Question: {question}"
    ),
}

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
