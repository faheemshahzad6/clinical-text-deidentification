"""Token classification: labels from character spans, sliding windows, and spans back from token scores."""

from __future__ import annotations

import numpy as np

from .generate import TYPES

LABELS = ["O"] + TYPES
LABEL_ID = {lab: i for i, lab in enumerate(LABELS)}


def strip_offsets(text: str, offsets: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Tokenizers may include the leading space in a token's offsets; drop surrounding whitespace."""
    out = []
    for a, b in offsets:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        out.append((a, b))
    return out


def token_labels(offsets: list[tuple[int, int]], spans: list) -> list[int]:
    """IO labels: a token takes the type of the gold span it overlaps, else O."""
    labs = []
    for a, b in offsets:
        lab = 0
        if b > a:
            for sa, sb, t in spans:
                if a < sb and sa < b:
                    lab = LABEL_ID[t]
                    break
        labs.append(lab)
    return labs


def windows(n_tokens: int, size: int, stride: int) -> list[tuple[int, int]]:
    """Token windows [start, end) of at most `size` tokens that overlap by `size - stride`."""
    if n_tokens <= size:
        return [(0, n_tokens)]
    out, s = [], 0
    while True:
        e = min(s + size, n_tokens)
        out.append((s, e))
        if e == n_tokens:
            return out
        s += stride


def encode_note(tok, text: str, spans: list | None, size: int = 254, stride: int = 190) -> dict:
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = strip_offsets(text, [tuple(o) for o in enc["offset_mapping"]])
    labs = token_labels(offs, spans) if spans is not None else None
    chunks = []
    for s, e in windows(len(ids), size, stride):
        chunk = {"input_ids": [tok.cls_token_id] + ids[s:e] + [tok.sep_token_id], "start": s, "end": e}
        if labs is not None:
            chunk["labels"] = [-100] + labs[s:e] + [-100]
        chunks.append(chunk)
    return {"offsets": offs, "chunks": chunks, "n": len(ids)}


def expand_to_word(text: str, a: int, b: int) -> tuple[int, int]:
    """Grow a span to whole words: a half-replaced word still leaks."""
    while a > 0 and text[a - 1].isalnum():
        a -= 1
    while b < len(text) and text[b].isalnum():
        b += 1
    return a, b


def spans_from_probs(text: str, offsets: list[tuple[int, int]], probs: np.ndarray, threshold: float | None) -> list:
    """A token is an identifier when 1 - P(O) >= threshold (or, with None, when O is not the top label).
    Its type is the best non-O label.

    Neighbouring identifier tokens of the same type merge when only spaces separate them.
    """
    ent = 1.0 - probs[:, 0]
    typ = probs[:, 1:].argmax(axis=1) + 1
    spans: list[list] = []
    for i, (a, b) in enumerate(offsets):
        is_ent = probs[i].argmax() != 0 if threshold is None else ent[i] >= threshold
        if b <= a or not is_ent:
            continue
        t = LABELS[typ[i]]
        a, b = expand_to_word(text, a, b)
        if spans and spans[-1][2] == t and text[spans[-1][1]:a].strip() == "" or spans and spans[-1][2] == t and a < spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b, t])
    return [tuple(s) for s in spans]
