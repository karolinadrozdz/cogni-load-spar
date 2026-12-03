"""Reference: the final model's chat-format letters Phase 2 (results/minimal/commit.md, neutral
prompt; PANL -> binary decision AUROC 0.913), recomputed with the continuous decision metrics of
analyze_stage.decision_probes: ranked P(abstain) R² and the median-split AUROC, each with PANL's
gain over AC + log-probs. The letter is fixed (B = abstain) and there are no exemplars, so there
are no covariates. Grouped CV and bootstrap by question (the minimal run has duplicates).

    python analyze_ref_letters.py configs/minimal.yaml   # -> results/minimal/ref_letters_metrics.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from analyze import boot, load_run  # noqa: E402
from analyze_stage import decision_probes  # noqa: E402

HERE = Path(__file__).parent


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    cache, res = HERE / "cache" / cfg["run"], HERE / "results" / cfg["run"]
    d, _ = load_run(cfg)
    c = json.load(open(res / "commit.json"))
    assert c["items"] == d.item.tolist()
    v = c["variants"]["neutral"]
    pa = np.array(v["p_abstain"])
    groups = d.question_id.values
    m = {"n": len(d), "letter_mass": float((np.array(v["p_A"]) + np.array(v["p_B"])).mean()),
         "abstain_rate": float((pa > 0.5).mean()),
         "auroc_p_commit_correct": boot(roc_auc_score, d.correct.values, 1 - pa, groups=groups)}
    m.update(decision_probes(d, cache, pa, None, groups, cfg["seed"]))
    (res / "ref_letters_metrics.json").write_text(json.dumps(m, indent=1))
    for t in ("probe_decision_rank", "probe_decision_median"):
        p = m[t]
        print(t, p["kind"], "best", p["best_layer"],
              {k: round(x["est"], 3) for k, x in p["models"].items()},
              "gain %.3f [%.3f, %.3f]" % tuple(p["gain_PANL_over_AC+LP"][k]
                                               for k in ("est", "lo", "hi")))


if __name__ == "__main__":
    main(sys.argv[1])
