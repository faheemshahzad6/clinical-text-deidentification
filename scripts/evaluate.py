"""Stage 5: pick each model's threshold on dev, then score every system once on test and run replacement."""

from __future__ import annotations

import json
import random
import re

import numpy as np
from transformers import AutoTokenizer

from clinical_text_deidentification.generate import TYPES
from clinical_text_deidentification.io import DATA, MODELS, SEED, notes, train_pools, write_json
from clinical_text_deidentification.metrics import score
from clinical_text_deidentification.model import encode_note, spans_from_probs
from clinical_text_deidentification.pretrained import gliner_spans
from clinical_text_deidentification.surrogate import Surrogator

GRID = [0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GLINER_GRID = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
THRESHOLD_RULE = "highest F2 (recall weighted four times precision) on dev, of fixed-shape rules plus that model"


def load_split(split: str, tok) -> dict:
    ns = notes(split)
    z = np.load(DATA / f"probs_{split}.npz")
    rules = json.loads((DATA / f"preds_rules_{split}.json").read_text())
    pre = json.loads((DATA / f"preds_pretrained_{split}.json").read_text())
    return {"notes": ns, "probs": [z[f"arr_{i}"] for i in range(len(ns))],
            "offsets": [encode_note(tok, n["text"], None)["offsets"] for n in ns],
            "fixed": [[tuple(x) for x in r] for r in rules["fixed"]],
            "full": [[tuple(x) for x in r] for r in rules["full"]],
            "presidio": [[tuple(x) for x in r] for r in pre["presidio"]], "gliner_raw": pre["gliner_raw"]}


def model_spans(d: dict, thr: float | None) -> list:
    return [spans_from_probs(n["text"], o, p, thr) for n, o, p in zip(d["notes"], d["offsets"], d["probs"])]


def gl_spans(d: dict, thr: float) -> list:
    return [gliner_spans(r, thr) for r in d["gliner_raw"]]


def plus(*systems: list) -> list:
    return [[s for part in parts for s in part] for parts in zip(*systems)]


def short(s: dict) -> dict:
    o = s["overall"]
    return {k: o[k] for k in ("recall", "precision", "f2", "missed", "over_redaction_rate")}


def pick(d: dict, grid: list, spans_at) -> tuple[float, list]:
    sweep = []
    for thr in grid:
        alone = spans_at(d, thr)
        sweep.append({"threshold": thr, "alone": short(score(d["notes"], alone, TYPES)),
                      "with_fixed_shape_rules": short(score(d["notes"], plus(alone, d["fixed"]), TYPES))})
    best = max(sweep, key=lambda r: (r["with_fixed_shape_rules"]["f2"], -r["threshold"]))
    return best["threshold"], sweep


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODELS / "deid-token-classifier")
    dev = load_split("dev", tok)
    m_thr, m_sweep = pick(dev, GRID, model_spans)
    g_thr, g_sweep = pick(dev, GLINER_GRID, gl_spans)
    print("dev thresholds: model", m_thr, "gliner", g_thr)

    d = load_split("test", tok)
    ns = d["notes"]
    m, g = model_spans(d, m_thr), gl_spans(d, g_thr)
    systems = {
        "presidio_default": d["presidio"],
        "rules": d["full"],
        "gliner_alone": g,
        "rules_fixed_shape_plus_gliner": plus(g, d["fixed"]),
        "model_argmax": model_spans(d, None),
        "model_alone": m,
        "rules_fixed_shape_plus_model": plus(m, d["fixed"]),
        "rules_fixed_shape_plus_model_plus_gliner": plus(m, g, d["fixed"]),
    }
    test = {k: score(ns, v, TYPES) for k, v in systems.items()}
    for k, v in test.items():
        print(f"{k:42s}", {a: round(b, 4) for a, b in short(v).items()})

    pools = train_pools()
    sur = Surrogator(pools["first"] + pools["last"], pools["city"])
    ours = systems["rules_fixed_shape_plus_model"]
    leaks, checked, dates, date_fallback = 0, 0, 0, 0
    replaced = []
    for n, sp in zip(ns, ours):
        out = sur.replace(n["text"], sp, n["id"])
        replaced.append(out)
        for a, b, t in sp:
            if t == "DATE":
                dates += 1
                date_fallback += sur.stand_in(n["text"][a:b], "DATE", n["id"]) == "[DATE]"
        for a, b, _ in n["spans"]:
            s = n["text"][a:b]
            if len(s) >= 3:
                checked += 1
                leaks += re.search(rf"(?<!\w){re.escape(s)}(?!\w)", out) is not None
    k = next(i for i, n in enumerate(ns) if n["spans"] and n["spans"][0][2] == "NAME")
    demo = {"system": "rules_fixed_shape_plus_model", "note_id": ns[k]["id"], "input": ns[k]["text"],
            "found": [{"text": ns[k]["text"][a:b], "type": t} for a, b, t in sorted(set(ours[k]))],
            "output": replaced[k]}
    sample = random.Random(SEED).sample(range(len(ns)), 10)
    review = [{"note_id": ns[i]["id"], "original": ns[i]["text"], "replaced": replaced[i]} for i in sample]
    write_json("evaluate.json", {
        "threshold_rule": THRESHOLD_RULE, "model_threshold": m_thr, "gliner_threshold": g_thr,
        "dev_sweep_model": m_sweep, "dev_sweep_gliner": g_sweep, "test_notes": len(ns), "test": test,
        "replacement_check": {
            "system": "rules_fixed_shape_plus_model",
            "gold_identifiers_checked_3_chars_or_more": checked,
            "gold_identifier_text_still_present_as_whole_word_after_replacement": leaks,
            "date_spans_replaced": dates, "date_spans_in_a_format_the_shifter_cannot_read": date_fallback},
    })
    write_json("demo.json", demo)
    write_json("review_sample.json", {"note": "10 random test notes, seed 13, for the release-gate review",
                                      "notes": review})


if __name__ == "__main__":
    main()
