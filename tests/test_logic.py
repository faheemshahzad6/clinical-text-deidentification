import datetime as dt
from itertools import pairwise

import numpy as np

from clinical_text_deidentification.generate import TYPES, split_list
from clinical_text_deidentification.metrics import merge_same_type, score, wilson
from clinical_text_deidentification.model import LABEL_ID, spans_from_probs, token_labels, windows
from clinical_text_deidentification.pools import split_values
from clinical_text_deidentification.pretrained import gliner_spans, presidio_map
from clinical_text_deidentification.rules import RuleRecognizer
from clinical_text_deidentification.surrogate import Surrogator, shift_date


def note(text, spans):
    return {"id": "n", "text": text, "spans": spans}


def test_punctuation_inside_an_identifier_is_not_required():
    n = note("Re: Berg, Anna today", [[4, 14, "NAME"]])
    assert score([n], [[(4, 8, "NAME"), (10, 14, "NAME")]], TYPES)["overall"]["caught"] == 1


def test_partial_cover_is_a_miss():
    n = note("Seen by Anna Berg today", [[8, 17, "NAME"]])
    assert score([n], [[(8, 12, "NAME")]], TYPES)["overall"]["caught"] == 0
    assert score([n], [[(8, 12, "NAME"), (13, 17, "NAME")]], TYPES)["overall"]["caught"] == 1


def test_any_type_counts_for_recall_and_over_redaction():
    n = note("Seen by Anna Berg today", [[8, 17, "NAME"]])
    s = score([n], [[(8, 17, "CITY"), (18, 23, "DATE")]], TYPES)
    assert s["overall"]["recall"] == 1.0
    assert s["per_type"]["NAME"]["caught_with_right_type"] == 0
    assert s["overall"]["non_identifier_words_replaced"] == 1


def test_merge_and_wilson():
    assert merge_same_type([(0, 3, "NAME"), (3, 6, "NAME"), (8, 9, "NAME")]) == [(0, 6, "NAME"), (8, 9, "NAME")]
    lo, hi = wilson(90, 100)
    assert lo < 0.9 < hi


def test_splits_are_disjoint():
    vals = [f"v{i}" for i in range(100)]
    s = split_values(vals, 1)
    assert not set(s["train"]) & set(s["test"]) and sum(len(v) for v in s.values()) == 100
    t = split_list(list(range(10)), 3)
    assert sorted(t["train"] + t["dev"] + t["test"]) == list(range(10))


def test_windows_cover_everything():
    w = windows(600, 254, 190)
    assert w[0][0] == 0 and w[-1][1] == 600
    assert all(b[0] < a[1] for a, b in pairwise(w))


def test_token_labels_and_spans_back():
    text = "Dr Anna Berg"
    offs = [(0, 2), (3, 7), (8, 12)]
    assert token_labels(offs, [[3, 12, "NAME"]]) == [0, LABEL_ID["NAME"], LABEL_ID["NAME"]]
    probs = np.zeros((3, len(LABEL_ID)))
    probs[0, 0] = 1.0
    probs[1:, LABEL_ID["NAME"]] = 0.7
    probs[1:, 0] = 0.3
    assert spans_from_probs(text, offs, probs, 0.5) == [(3, 12, "NAME")]
    assert spans_from_probs(text, offs, probs, 0.8) == []


def test_date_shift_keeps_format_and_interval():
    assert shift_date("03/04/2026", 10) == "13/04/2026"
    assert shift_date("2026-12-30", 3) == "2027-01-02"
    assert shift_date("Oct 14", 3) == "Oct 17"
    assert shift_date("March 30, 2026", 3) == "April 2, 2026"
    assert shift_date("28-Feb-2026", 1) == "01-Mar-2026"
    assert shift_date("12/25/2026", 1) == "26/12/2026"
    assert shift_date("next week", 3) is None
    s = Surrogator(["Lena"], ["Talbrunn"])
    a = s.stand_in("01/01/2026", "DATE", "p1")
    b = s.stand_in("2026-01-11", "DATE", "p1")
    da = dt.date(int(a[6:]), int(a[3:5]), int(a[:2]))
    assert (dt.date.fromisoformat(b) - da).days == 10 and a != "01/01/2026"


def test_same_name_same_stand_in_within_patient():
    s = Surrogator(["Lena", "Hanna", "Mira"], ["Talbrunn"])
    out = s.replace("Berg met Berg.", [(0, 4, "NAME"), (9, 13, "NAME")], "p1")
    first, second = out.split(" met ")
    assert first == second.rstrip(".") and "Berg" not in out


def test_rules_catch_fixed_shapes():
    r = RuleRecognizer({})
    spans = r.fixed_shape("Call 0171 5550 1942 or mail a.b@mail.example on 03/04/2026.")
    assert {t for _, _, t in spans} == {"PHONE", "EMAIL", "DATE"}


def test_pretrained_mapping():
    raw = [{"start": 0, "end": 4, "label": "person", "score": 0.4}, {"start": 5, "end": 9, "label": "city", "score": 0.9}]
    assert gliner_spans(raw, 0.5) == [(5, 9, "CITY")]
    assert presidio_map("PERSON") == "NAME" and presidio_map("US_SSN") == "ID"
