"""Stage 3: run the two ready-made recognisers (Presidio default, GLiNER PII) on dev and test, untrained."""

from __future__ import annotations

import argparse
import json
import time

from clinical_text_deidentification.generate import TYPES
from clinical_text_deidentification.io import DATA, notes, write_json
from clinical_text_deidentification.metrics import score
from clinical_text_deidentification.pretrained import GLINER_ID, GLINER_REV, Gliner, Presidio, gliner_spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="dev,test")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    pres, gl = Presidio(), Gliner(args.device)
    out = {"gliner_model": GLINER_ID, "gliner_revision": GLINER_REV, "gliner_device": args.device,
           "presidio": "AnalyzerEngine() default, spaCy en_core_web_lg", "gliner_score_floor_saved": 0.1}
    for split in args.splits.split(","):
        ns = notes(split)
        t0 = time.time()
        p = [pres(n["text"]) for n in ns]
        t1 = time.time()
        g = gl.raw([n["text"] for n in ns])
        t2 = time.time()
        (DATA / f"preds_pretrained_{split}.json").write_text(json.dumps({"presidio": p, "gliner_raw": g}))
        out[split] = {"presidio_default": score(ns, p, TYPES),
                      "gliner_at_0.5": score(ns, [gliner_spans(r, 0.5) for r in g], TYPES),
                      "seconds": {"presidio": round(t1 - t0, 1), "gliner": round(t2 - t1, 1)}}
        for k in ("presidio_default", "gliner_at_0.5"):
            o = out[split][k]["overall"]
            print(split, k, f"recall {o['recall']:.4f} precision {o['precision']:.4f}", flush=True)
    write_json("pretrained.json", out)


if __name__ == "__main__":
    main()
