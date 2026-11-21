"""Judge batches of 5 for the abstentions of the reframed Phase-2 runs (S = skip, N = neutral).

    python trace_labels/build_reframed.py [results]    # -> results/80b-thinking-reframed-judging/trace_judging/
"""
import sys
from pathlib import Path

import pandas as pd

from build_batches import write_batches

RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
BATCH_SIZE = 5
RUNS = {"S": "80b-thinking-p2skip", "N": "80b-thinking-p2neutral"}


def main():
    rows = []
    for s, tag in RUNS.items():
        p = pd.read_csv(RESULTS / tag / "phases.csv")
        p1 = p[p.phase == 1].set_index("question_index")
        a = p[(p.phase == 2) & (p.truncated == 0) & (p.is_nota == 1)]
        for _, r in a.iterrows():
            rows.append(dict(id=f"{s}{r.question_index}", set=s, question_index=int(r.question_index), phase=2,
                             is_correct=int(r.is_correct), is_nota=1, phase1_correct=int(p1.loc[r.question_index, "is_correct"]),
                             gt_position=int(r.gt_position), final_answer=5, question=r.question,
                             phase2_instruction=r.prompt.split("Remember,")[0].replace("You will be given a 4-way multiple choice question. ", "").strip(),
                             options={k: r[f"choice_{k}_arranged"] for k in (1, 2, 3, 4)}, reasoning=r.reasoning))
    write_batches(rows, RESULTS / "80b-thinking-reframed-judging" / "trace_judging", BATCH_SIZE,
                  ("id", "phase", "phase2_instruction", "question", "options", "final_answer", "reasoning"))
    print(pd.DataFrame(rows).set.value_counts().to_dict(), "total", len(rows))


if __name__ == "__main__":
    main()
