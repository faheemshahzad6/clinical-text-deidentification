"""Stage 1: generate the synthetic notes with disjoint templates and value pools per split."""

from __future__ import annotations

import argparse
import json
from collections import Counter

from clinical_text_deidentification import templates as T
from clinical_text_deidentification.generate import TYPES, generate, split_list, template_seed
from clinical_text_deidentification.io import DATA, SEED, SIZES, write_json, write_jsonl
from clinical_text_deidentification.pools import build_pools


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="shrink the split sizes for a smoke run")
    args = ap.parse_args()
    sizes = {k: max(2, int(v * args.scale)) for k, v in SIZES.items()}
    data = generate(sizes, SEED)
    for s, rows in data.items():
        write_jsonl(DATA / f"notes_{s}.jsonl", rows)
    pools = build_pools(SEED)
    (DATA / "pools_train.json").write_text(json.dumps(pools["train"], ensure_ascii=False))
    overlap = {k: len(set(pools["train"][k]) & set(pools["test"][k])) for k in pools["train"]}
    ts = template_seed()
    tsplit = {name: {s: len(v) for s, v in split_list(lst, ts + i).items()}
              for i, (name, lst) in enumerate([("header", T.HEADERS), ("body", T.BODY), ("filler", T.FILLER)])}
    counts = {s: dict(Counter(t for n in rows for _, _, t in n["spans"])) for s, rows in data.items()}
    write_json("data.json", {
        "seed": SEED, "template_seed": ts, "split_sizes": sizes, "templates_per_split": tsplit,
        "value_pool_sizes": {s: {k: len(v) for k, v in pools[s].items()} for s in pools},
        "train_test_value_overlap": overlap,
        "identifiers_per_split": {s: {t: counts[s].get(t, 0) for t in TYPES} for s in counts},
        "identifiers_total": {s: sum(c.values()) for s, c in counts.items()},
        "mean_characters_per_note": {s: round(sum(len(n["text"]) for n in r) / len(r), 1) for s, r in data.items()},
    })
    print(json.dumps({"sizes": sizes, "overlap": overlap, "ids": {s: sum(c.values()) for s, c in counts.items()}}))


if __name__ == "__main__":
    main()
