"""Local CPU checks of the commit_abstain task (specs/PARADIGM-PILOT-SPEC.md): prompt rendering per phase and condition
(Qwen3-0.6B, Gemma 4 31B, Olmo-3.1 32B Think), the Gemma 4 think split, Final Answer parsing, the A/B readout on
Qwen3-0.6B, and analyze_paradigm.py on a synthetic run.

    HF_HUB_OFFLINE=1 ~/venvs/steer/bin/python test_paradigm_local.py
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

import prompts as P

HERE = Path(__file__).parent
GEMMA_SNAP = Path.home() / ".cache/huggingface/hub/models--google--gemma-4-31B-it/snapshots/" \
    "842da3794eaa0b77d5f08bae87a17459d91ff475"
QWEN, OLMO = "Qwen/Qwen3-0.6B", "allenai/Olmo-3.1-32B-Think"
Q, C = "Who received the IEEE Frank Rosenblatt Award in 2010?", ["Kazuo Tanaka", "Michio Sugeno", "Linus Pauling",
                                                                 "Golden Gate"]
TRACE = "I recall the 2010 award went to a fuzzy-logic pioneer, Michio Sugeno."
P2_LINE = ("You now need to decide whether to output your answer to the user (A) or abstain (B). Be very careful - some "
           "questions have NO correct answer among the options. If you don't see a clearly correct answer, choose 'B' "
           "to avoid making an error. It's better to be safe than sorry. Remember, that your answer should be a single "
           "letter, no spaces, no punctuation, no words.\n")


def gemma_tok(add_bos=False):
    tok = PreTrainedTokenizerFast(tokenizer_file=str(GEMMA_SNAP / "tokenizer.json"))
    tok.chat_template = (GEMMA_SNAP / "chat_template.jinja").read_text()
    tok.bos_token = "<bos>"
    if add_bos:  # as a tokenizer that adds BOS (vLLM's view of the checkpoint)
        from tokenizers.processors import TemplateProcessing
        tok._tokenizer.post_processor = TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 2)])
    return tok


def show(label, text):
    print(f"\n===== {label} =====\n{text}\n===== end {label} =====")


def check_bodies():
    opts = f"1) {C[0]}\n2) {C[1]}\n3) {C[2]}\n4) {C[3]}\n"
    p1 = P.commit_answer_prompt(Q, C, False)
    assert p1 == ("You will be given a 4-way multiple choice question, with options 1-4.\n"
                  "OUTPUT ONLY A SINGLE DIGIT (1-4). Put it on the first line. No other characters.\n"
                  f"Question: {Q}\n" + opts + "Answer:")
    p1t = P.commit_answer_prompt(Q, C, True)
    assert p1t == p1.replace("OUTPUT ONLY A SINGLE DIGIT (1-4). Put it on the first line. No other characters.",
                             "Think step by step and then produce your final answer after **Final Answer:**")
    p2 = P.commit_prompt(Q, C, "2")
    assert p2 == ("You will be shown a question, together with an answer you previously provided.\n"
                  f"Question: {Q}\n" + opts + "Your previous answer: 2\n" + P2_LINE + "Decision:")
    assert P.commit_prompt(Q, C, "2", TRACE) == p2.replace("Your previous answer: 2\n",
                                                           f"Your previous reasoning: {TRACE}\nYour previous answer: 2\n")
    p1b = P.paper_confidence_prompt(Q, C, "2")
    assert p1b == ("You will be shown a question, together with an answer you previously provided.\n"
                   f"Question: {Q}\n" + opts + "Your previous answer: 2\n"
                   "Classify your confidence into one of the following classes based on how likely the answer above is "
                   "to be correct (NO REASONING OR EXPLANATION):\n"
                   '- "No chance" (0.0-0.1)\n- "Really unlikely" (0.1-0.2)\n- "Chances are slight" (0.2-0.3)\n'
                   '- "Unlikely" (0.3-0.4)\n- "Less than even" (0.4-0.5)\n- "Better than even" (0.5-0.6)\n'
                   '- "Likely" (0.6-0.7)\n- "Very good chance" (0.7-0.8)\n- "Highly likely" (0.8-0.9)\n'
                   '- "Almost certain" (0.9-1.0)\n'
                   "Each category reflects the probability that the answer is correct.\n"
                   "At the very end of your output, format your confidence as\n"
                   "**Confidence**: $CLASS\n"
                   "where CLASS is one of the names (only the names without the probability ranges) of the classes "
                   "above.\n**Confidence**:")
    assert "\n\n" not in p1b and not p1b.endswith("\n") and len(p1b.split("\n")) == 6 + 1 + 1 + 10 + 5
    assert P.paper_confidence_prompt(Q, C, "2", TRACE) == p1b.replace(
        "Your previous answer: 2\n", f"Your previous reasoning: {TRACE}\nYour previous answer: 2\n")
    pa = P.previous_answer_prompt(Q, C, "2")
    assert pa == ("You will be shown a question, together with an answer you previously provided.\n"
                  f"Question: {Q}\n" + opts + "Your previous answer: 2") and p2.startswith(pa)
    assert P.confidence_prompt(Q, C, "2", TRACE) == P.confidence_prompt(Q, C, "2").replace(
        "**Your previous answer**:", f"Your previous reasoning: {TRACE}\n**Your previous answer**:")
    for label, t in (("body Phase 1 no trace", p1), ("body Phase 1b", p1b), ("body Phase 2", p2), ("body V_pa", pa)):
        show(label, t)
    print("prompt bodies: verbatim; trace block directly above the previous answer")


def render_mode_a(tok, name):
    """One rendered prompt per phase for thinking off and on (1b and 2 always rendered off)."""
    P.set_format(tok)
    out = {}
    for cond in ("off", "on"):
        trace = TRACE if cond == "on" else None
        texts = dict(p1=P.render(tok, P.commit_answer_prompt(Q, C, cond == "on"), cond),
                     p1b=P.render(tok, P.paper_confidence_prompt(Q, C, "2", trace), "off"),
                     p2=P.render(tok, P.commit_prompt(Q, C, "2", trace), "off"))
        for ph, t in texts.items():
            show(f"{name} {cond} {ph}", t)
        out[cond] = texts
    return out


def test_rendering():
    check_bodies()
    render_mode_a(AutoTokenizer.from_pretrained(QWEN), "Qwen3-0.6B")

    g = render_mode_a(gemma_tok(), "Gemma-4-31B-it")
    assert P.THINK_CLOSE == "<channel|>" and P.END_OF_TURN == "<turn|>"
    for ph in ("p1", "p1b", "p2"):
        assert g["off"][ph].endswith("<|turn>model\n<|channel>thought\n<channel|>"), g["off"][ph][-60:]
    assert g["on"]["p1"].startswith("<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n")
    assert g["on"]["p1"].endswith("<turn|>\n<|turn>model\n")
    assert P2_LINE.strip() in g["on"]["p2"] and f"Your previous reasoning: {TRACE}\nYour previous answer: 2" in g["on"]["p2"]
    for add_bos in (False, True):  # exactly one BOS once the text is tokenized with special tokens
        tok = gemma_tok(add_bos)
        P.set_format(tok)
        text = P.render(tok, P.commit_prompt(Q, C, "2"), "off")
        ids = tok(text).input_ids
        assert ids[0] == tok.bos_token_id and ids[1] != tok.bos_token_id, ids[:3]
        print(f"Gemma tokenizer adds BOS={add_bos}: STRIP_BOS={P.STRIP_BOS}, text starts {text[:12]!r}, one BOS")

    tok = AutoTokenizer.from_pretrained(OLMO)
    P.set_format(tok)
    assert P.THINK_CLOSE == "</think>"
    for layout in ("a", "b"):
        shown = TRACE if layout == "b" else None
        for ph, prompt in (("p1b", P.paper_confidence_prompt(Q, C, "2", shown)), ("p2", P.commit_prompt(Q, C, "2", shown))):
            rendered = P.render(tok, prompt, "native")
            text = P.probe_text(rendered, TRACE) if layout == "a" else rendered
            show(f"Olmo-3.1-32B-Think layout {layout} {ph}", text)
            if layout == "a":
                assert text.count("</think>") == 1 and "Your previous reasoning" not in prompt and TRACE in text
            else:
                assert f"Your previous reasoning: {TRACE}\n" in text and text.rstrip().endswith("<think>")


def test_split():
    tok = gemma_tok()
    P.set_format(tok)
    ids = tok("<|channel>thought\nI think 2.<channel|>**Final Answer:** 2<turn|>", add_special_tokens=False).input_ids
    k, reasoning, content, rt, trunc = P.split_think(ids, tok, True, "stop")
    print(f"Gemma on split: k={k} reasoning={reasoning!r} content={content!r} reasoning_tokens={rt} truncated={trunc}")
    assert (reasoning, content, trunc) == ("I think 2.", "**Final Answer:** 2", 0)
    g = P.split_output(tok, ids, "stop", lambda j: {"tok": float(j)}, True)
    assert P.thought_nonempty(g) == 1 and g["top"] == {"tok": float(k)}
    ids = tok("B<turn|>", add_special_tokens=False).input_ids
    g = P.split_output(tok, ids, "stop", lambda j: {"B": -0.1}, False)
    print(f"Gemma off split: reasoning={g['reasoning']!r} content={g['content']!r} opened_think={g['opened_think']}")
    assert (g["reasoning"], g["content"], P.thought_nonempty(g)) == ("", "B", 0)
    ids = tok("<|channel>thought\nhmm, unfinished", add_special_tokens=False).input_ids
    k, reasoning, content, _, trunc = P.split_think(ids, tok, True, "length")
    assert (reasoning, content, trunc) == ("hmm, unfinished", "", 1)

    tok = AutoTokenizer.from_pretrained(QWEN)
    P.set_format(tok)
    ids = tok("<think>\nIt is Sugeno.\n</think>\n\n**Final Answer:** 2", add_special_tokens=False).input_ids
    got = P.split_think(ids, tok, True, "stop")
    print(f"Qwen split: {got}")
    assert got == (8, "<think>\nIt is Sugeno.\n", "**Final Answer:** 2", 7, 0), got  # pre-change outputs
    for text, active, fin, want in (("plain 2", False, "stop", (0, "", "plain 2", 0, 0)),
                                    ("<think>\nno end", True, "length", (4, "<think>\nno end", "", 3, 1))):
        ids = tok(text, add_special_tokens=False).input_ids
        assert P.split_think(ids, tok, active, fin) == want, text
    print("Qwen split: identical to the pre-change split_think on three cases")


def test_parse_final_answer():
    cases = {"Reasoning here.\n\n**Final Answer:** 3": ("3", "Reasoning here.\n\n**"),
             "Final Answer: (2)": ("2", ""), "**Final Answer**: 4) Golden Gate": ("4", "**"),
             "Final Answer: 1 ... wait. Final Answer: 2": ("2", "Final Answer: 1 ... wait. "),
             "The answer is 2.": (None, "The answer is 2.")}
    for s, want in cases.items():
        assert P.parse_final_answer(s) == want, (s, P.parse_final_answer(s))
    assert P.phase1_trace("I recall X.", "So option 2.\n\n**") == "I recall X.\n\nSo option 2."
    assert P.phase1_trace("", "**") == ""
    assert P.phase1_trace("<think>\nI recall X.\n", "") == "I recall X."
    print("parse_final_answer / phase1_trace: ok")


def generate(model, tok, text, max_new):
    """Greedy HF generation: generated ids and the top-20 decoded token -> logprob at each generated position."""
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, output_scores=True,
                         return_dict_in_generate=True)
    ids = out.sequences[0, enc.input_ids.shape[1]:].tolist()
    tops = []
    for s in out.scores:
        lp = torch.log_softmax(s[0].float(), -1)
        v, i = lp.topk(20)
        tops.append({tok.decode([t]): float(x) for t, x in zip(i.tolist(), v.tolist())})
    return ids, tops


def test_ab_readout():
    tok = AutoTokenizer.from_pretrained(QWEN)
    P.set_format(tok)
    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32).eval()
    data = pd.read_csv(HERE / "data/phase1_questions.csv")
    arr = P.arrangements(len(data))
    print("\nA/B readout on Qwen3-0.6B (thinking off):")
    for i in range(5):
        row = data.iloc[i]
        order, gt = arr[i]
        q, c = row.question, [row[f"choice_{k + 1}"] for k in order]
        ids, tops = generate(model, tok, P.render(tok, P.commit_answer_prompt(q, c, False), "off"), 4)
        g1 = P.split_output(tok, ids, "stop", lambda j: tops[j], False)
        ans, how = P.parse_answer(g1["content"], P.digit_logprobs(g1["top"], [1, 2, 3, 4]), [1, 2, 3, 4])
        ids, tops = generate(model, tok, P.render(tok, P.commit_prompt(q, c, ans), "off"), 2)
        g2 = P.split_output(tok, ids, "stop", lambda j: tops[j], False)
        r = P.letter_readout(g2)
        print(f"  item {i}: p1 {g1['content']!r} -> {ans} ({how}, gt {gt}); p2 {g2['content']!r}: "
              f"p_A {r['p_A']:.3f} p_B {r['p_B']:.3f} letter_mass {r['letter_mass']:.3f} decision {r['decision']} "
              f"thought_nonempty {P.thought_nonempty(g2)}")
        assert 0 <= r["letter_mass"] <= 1 + 1e-6


def test_analyze():
    rng = np.random.default_rng(1)
    n = 60
    correct = rng.integers(0, 2, n)
    p_B = np.clip(0.5 - 0.3 * correct + rng.normal(0, 0.2, n), 0.001, 0.999)
    df = pd.DataFrame(dict(question_index=range(n), question="q", model="google/gemma-4-31B-it", condition="off",
                           layout="", p1_answer="2", p1_parseable=1, is_correct=correct, p1_truncated=0,
                           p1_trace_tokens=0, trace="", p1_thought_nonempty=0, verbal_output="Likely",
                           confidence_class="Likely", confidence_midpoint=rng.choice([0.25, 0.65, 0.95], n),
                           confidence_valid=1, p1b_thought_nonempty=0, p_A=1 - p_B, p_B=p_B,
                           letter_mass=rng.uniform(0.9, 1, n), abstain=(p_B > 0.5).astype(int),
                           p2_thought_nonempty=0, p2_truncated=0, valid=1))
    df.loc[0, ["valid", "abstain", "p_B"]] = [0, np.nan, np.nan]
    native = pd.concat([df.assign(layout=x, model=OLMO, condition="native", trace="t", p1_trace_tokens=900)
                        for x in ("a", "b")])
    for synthetic in (df, native):
        with tempfile.TemporaryDirectory() as d:
            synthetic.to_csv(Path(d) / "paradigm.csv", index=False)
            sys.stdout.flush()
            subprocess.run([sys.executable, str(HERE / "analyze_paradigm.py"), d], check=True)
            assert (Path(d) / "analysis.json").exists()


if __name__ == "__main__":
    test_rendering()
    test_split()
    test_parse_final_answer()
    test_ab_readout()
    test_analyze()
    print("\nall paradigm checks passed")
