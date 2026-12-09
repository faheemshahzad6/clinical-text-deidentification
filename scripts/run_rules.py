"""Stage 2: the baseline, regular expressions and training-pool dictionaries, scored on dev and test."""

from __future__ import annotations

import argparse
import json
import time

from clinical_text_deidentification.generate import TYPES
from clinical_text_deidentification.io import DATA, notes, train_pools, write_json
from clinical_text_deidentification.metrics import score
from clinical_text_deidentification.rules import RuleRecognizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="dev,test")
    args = ap.parse_args()
    rec = RuleRecognizer(train_pools())
    out = {}
    for split in args.splits.split(","):
        ns = notes(split)
        t0 = time.time()
        full = [rec(n["text"]) for n in ns]
        fixed = [rec.fixed_shape(n["text"]) for n in ns]
        secs = time.time() - t0
        (DATA / f"preds_rules_{split}.json").write_text(json.dumps({"full": full, "fixed": fixed}))
        out[split] = {"rules_full": score(ns, full, TYPES), "rules_fixed_shape_only": score(ns, fixed, TYPES),
                      "seconds_both_passes": round(secs, 1)}
        o = out[split]["rules_full"]["overall"]
        print(split, f"recall {o['recall']:.4f} precision {o['precision']:.4f} over {o['over_redaction_rate']:.4f}")
        for t, v in out[split]["rules_full"]["per_type"].items():
            print(f"  {t:9s} R {v['recall']} P {v['precision']} n={v['gold']}")
    write_json("rules.json", out)


if __name__ == "__main__":
    main()
