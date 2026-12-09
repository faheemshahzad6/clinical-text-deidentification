"""Entity-level scoring for de-identification.

Recall: a gold identifier counts as caught only when every letter and digit of it is inside some
predicted span (of any type), because a partly replaced identifier still leaks the rest. Spaces and
punctuation inside it, such as the comma in "Berg, Anna", leak nothing and are not required.
Precision: a predicted span counts as correct when it overlaps a gold identifier.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

Span = tuple[int, int, str]


def merge_same_type(spans: list[Span]) -> list[Span]:
    """Merge overlapping or touching spans of the same type, so duplicates do not count twice."""
    out: list[Span] = []
    for typ in sorted({t for _, _, t in spans}):
        cur = sorted((a, b) for a, b, t in spans if t == typ)
        for a, b in cur:
            if out and out[-1][2] == typ and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(b, out[-1][1]), typ)
            else:
                out.append((a, b, typ))
    return sorted(out)


def covered_mask(n: int, spans: list[Span]) -> list[bool]:
    mask = [False] * n
    for a, b, _ in spans:
        for i in range(max(a, 0), min(b, n)):
            mask[i] = True
    return mask


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def score(notes: list[dict], preds: list[list[Span]], types: list[str]) -> dict:
    g_tot, g_hit, g_typed = defaultdict(int), defaultdict(int), defaultdict(int)
    p_tot, p_ok = defaultdict(int), defaultdict(int)
    words, words_red = 0, 0
    missed: list[dict] = []
    for note, pr in zip(notes, preds):
        text, gold = note["text"], [tuple(s) for s in note["spans"]]
        pr = merge_same_type([tuple(s) for s in pr])
        mask = covered_mask(len(text), pr)
        for a, b, t in gold:
            g_tot[t] += 1
            if all(mask[i] or not text[i].isalnum() for i in range(a, b)):
                g_hit[t] += 1
                if any(pt == t and pa < b and a < pb for pa, pb, pt in pr):
                    g_typed[t] += 1
            else:
                missed.append({"id": note["id"], "type": t, "text": text[a:b]})
        for a, b, t in pr:
            p_tot[t] += 1
            if any(ga < b and a < gb for ga, gb, _ in gold):
                p_ok[t] += 1
        gmask = covered_mask(len(text), gold)
        for m in re.finditer(r"\S+", text):
            if not any(gmask[m.start():m.end()]):
                words += 1
                if any(mask[m.start():m.end()]):
                    words_red += 1
    per_type = {}
    for t in types:
        n, k = g_tot[t], g_hit[t]
        per_type[t] = {"gold": n, "caught": k, "recall": k / n if n else None, "recall_ci95": wilson(k, n),
                       "caught_with_right_type": g_typed[t], "predicted": p_tot[t],
                       "precision": p_ok[t] / p_tot[t] if p_tot[t] else None}
    G, K = sum(g_tot.values()), sum(g_hit.values())
    P, PK = sum(p_tot.values()), sum(p_ok.values())
    rec, prec = K / G if G else 0.0, PK / P if P else 0.0
    f2 = 5 * prec * rec / (4 * prec + rec) if prec + rec else 0.0
    return {"overall": {"gold": G, "caught": K, "missed": G - K, "recall": rec, "recall_ci95": wilson(K, G),
                        "predicted": P, "precision": prec, "f2": f2,
                        "notes_with_any_miss": len({m["id"] for m in missed}), "notes": len(notes),
                        "non_identifier_words": words, "non_identifier_words_replaced": words_red,
                        "over_redaction_rate": words_red / words if words else 0.0},
            "per_type": per_type, "missed_examples": missed[:60]}
