"""Stage 6: write the README results tables from results/*.json, so the README cannot drift from the runs."""

from __future__ import annotations

import json
import re

from clinical_text_deidentification.generate import TYPES
from clinical_text_deidentification.io import RESULTS, ROOT

NAMES = {
    "presidio_default": "Presidio, default setup (baseline)",
    "rules": "Our rules: patterns plus name and place lists from the training notes",
    "gliner_alone": "GLiNER PII model alone, no training",
    "rules_fixed_shape_plus_gliner": "Fixed-shape rules plus GLiNER PII",
    "model_alone": "Fine-tuned small model alone",
    "rules_fixed_shape_plus_model": "Fixed-shape rules plus fine-tuned small model",
    "rules_fixed_shape_plus_model_plus_gliner": "Fixed-shape rules plus fine-tuned model plus GLiNER",
}
PER_TYPE = ["presidio_default", "rules", "rules_fixed_shape_plus_gliner", "rules_fixed_shape_plus_model"]
TYPE_NAMES = {"NAME": "Person names", "DATE": "Dates", "AGE": "Ages", "ID": "Record and insurance numbers",
              "PHONE": "Phone numbers", "EMAIL": "Email addresses", "STREET": "Street addresses", "CITY": "Towns and cities",
              "POSTCODE": "Postcodes", "HOSPITAL": "Hospitals and clinics"}


DEVICE = {"mps": "laptop GPU", "cpu": "CPU"}


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def tables() -> str:
    ev = json.loads((RESULTS / "evaluate.json").read_text())
    data = json.loads((RESULTS / "data.json").read_text())
    t = ev["test"]
    n_notes, n_ids = ev["test_notes"], data["identifiers_total"]["test"]
    out = [(f"Held-out test set: {n_notes:,} synthetic notes holding {n_ids:,} planted identifiers, written from "
           "sentence templates and names, places and streets that never appear in training. An identifier counts "
           "as caught only when every letter and digit of it is replaced."), "",
           ("| System | Identifiers caught (95% interval) | Identifiers missed | Notes with at least one miss | "
           "Ordinary words replaced by mistake |"), "|---|---|---|---|---|"]
    for k, name in NAMES.items():
        o = t[k]["overall"]
        lo, hi = o["recall_ci95"]
        out.append(f"| {name} | {pct(o['recall'], 2)} ({pct(lo, 2)} to {pct(hi, 2)}) | {o['missed']:,} | "
                   f"{o['notes_with_any_miss']:,} of {o['notes']:,} | {pct(o['over_redaction_rate'], 2)} |")
    out += ["", (f"Thresholds were chosen on the {data['split_sizes']['dev']:,} development notes, never on the test "
            f"set: fine-tuned model {ev['model_threshold']}, GLiNER {ev['gliner_threshold']} "
            f"({ev['threshold_rule']})."), "", "Share of identifiers caught, by kind:", "",
            "| Kind | Test count | " + " | ".join(NAMES[k] for k in PER_TYPE) + " |",
            "|---|---|" + "---|" * len(PER_TYPE)]
    for ty in TYPES:
        row = [TYPE_NAMES[ty], f"{t['rules']['per_type'][ty]['gold']:,}"]
        row += [pct(t[k]["per_type"][ty]["recall"], 2) for k in PER_TYPE]
        out.append("| " + " | ".join(row) + " |")
    rc = ev["replacement_check"]
    tr = json.loads((RESULTS / "train.json").read_text())
    pre = json.loads((RESULTS / "pretrained.json").read_text())
    out += ["", (f"Replacement check (fixed-shape rules plus fine-tuned model): of "
            f"{rc['gold_identifiers_checked_3_chars_or_more']:,} planted identifiers of 3 characters or more, "
            f"{rc['gold_identifier_text_still_present_as_whole_word_after_replacement']:,} could still be found as a whole word in "
            f"the replaced notes. Of {rc['date_spans_replaced']:,} dates replaced, "
            f"{rc['date_spans_in_a_format_the_shifter_cannot_read']:,} were in a format the date shifter does not "
            "read and became a plain [DATE] marker instead of a shifted date."), "",
            (f"Time on the test notes, on a laptop shared with other jobs: fine-tuned model "
            f"{tr['predict_seconds']['test']} seconds ({DEVICE[tr['device']]}), GLiNER {pre['test']['seconds']['gliner']} "
            f"seconds ({DEVICE[pre['gliner_device']]}), Presidio {pre['test']['seconds']['presidio']} seconds (CPU). Training took "
            f"{round(tr['train_seconds'] / 60, 1)} minutes on {tr['train_notes']:,} notes.")]
    return "\n".join(out)


def main() -> None:
    readme = ROOT / "README.md"
    text = readme.read_text()
    new = re.sub(r"(<!-- results:start -->\n).*?(\n<!-- results:end -->)", lambda m: m[1] + tables() + m[2], text,
                 flags=re.DOTALL)
    readme.write_text(new)
    print(tables())


if __name__ == "__main__":
    main()
