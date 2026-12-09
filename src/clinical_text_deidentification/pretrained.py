"""Two ready-made recognisers used without any training: Presidio with its default setup, and GLiNER PII."""

from __future__ import annotations

GLINER_ID = "urchade/gliner_multi_pii-v1"
GLINER_REV = "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d"

# GLiNER takes plain-language labels; each maps to one of our identifier types.
GLINER_LABELS = {
    "person": "NAME", "date": "DATE", "date of birth": "DATE", "age": "AGE", "medical record number": "ID",
    "health insurance number": "ID", "phone number": "PHONE", "email": "EMAIL", "street address": "STREET",
    "city": "CITY", "postal code": "POSTCODE", "hospital": "HOSPITAL", "organization": "HOSPITAL",
}

# Presidio's default entity names mapped to ours; anything else it finds counts as an ID.
PRESIDIO_TYPES = {"PERSON": "NAME", "NRP": "NAME", "DATE_TIME": "DATE", "PHONE_NUMBER": "PHONE",
                  "EMAIL_ADDRESS": "EMAIL", "LOCATION": "CITY"}


def presidio_map(entity_type: str) -> str:
    return PRESIDIO_TYPES.get(entity_type, "ID")


def gliner_spans(raw: list[dict], threshold: float) -> list[tuple[int, int, str]]:
    """Keep GLiNER entities scored at or above the threshold, as (start, end, type)."""
    return [(e["start"], e["end"], GLINER_LABELS[e["label"]]) for e in raw if e["score"] >= threshold]


class Presidio:
    def __init__(self):
        from presidio_analyzer import AnalyzerEngine
        self.engine = AnalyzerEngine()  # default: spaCy en_core_web_lg plus the built-in pattern recognisers

    def __call__(self, text: str) -> list[tuple[int, int, str]]:
        return [(r.start, r.end, presidio_map(r.entity_type)) for r in self.engine.analyze(text, language="en")]


class Gliner:
    def __init__(self, device: str = "cpu"):
        from gliner import GLiNER
        self.model = GLiNER.from_pretrained(GLINER_ID, revision=GLINER_REV).to(device)

    def raw(self, texts: list[str], floor: float = 0.1, batch_size: int = 8) -> list[list[dict]]:
        out = self.model.inference(texts, list(GLINER_LABELS), threshold=floor, batch_size=batch_size)
        return [[{"start": e["start"], "end": e["end"], "label": e["label"], "score": round(float(e["score"]), 4)}
                 for e in ents] for ents in out]
