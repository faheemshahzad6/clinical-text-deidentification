"""The baseline: regular expressions for fixed-shape identifiers plus dictionaries for names and places.

The dictionaries are built from the training value pools only, the same information the model is
trained on, so the comparison on unseen test names is fair to both sides.
"""

from __future__ import annotations

import re

MON = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:tember)?|"
       r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
D = r"(?:[0-2]?\d|3[01])"
DATE_PATTERNS = [
    rf"\b{D}[/.\-]{D}[/.\-](?:\d{{4}}|\d{{2}})\b",
    r"\b\d{4}-\d{2}-\d{2}\b",
    rf"\b{D}(?:st|nd|rd|th)?(?: of)? {MON}(?: \d{{4}})?\b",
    rf"\b{MON} {D}(?:st|nd|rd|th)?(?:, \d{{4}})?\b",
    rf"\b{D}-{MON}-\d{{4}}\b",
]
PHONE = r"(?<![\w/])(?:\+\d{1,3}[ .]?)?(?:\(\d{3}\)[ ]?)?\d{2,5}(?:[ .\-]\d{2,7}){1,4}(?![\w/])"
EMAIL = r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"
ID_TRIGGER = (r"(?:MRN|[Hh]ospital (?:number|no\.?)|[Pp]atient (?:ID|identifier)|ID|[Uu]nit no|[Rr]ecord no\.?|"
              r"[Ii]nsurance(?: number| no\.?)?|[Ii]nsured under|under number|NHS(?: number)?)")
ID_AFTER = rf"{ID_TRIGGER}[:\s]*\(?((?:MRN-)?[A-Z]{{0,3}}[ ]?\d[\d \-]{{4,14}}\d(?: [A-Z])?)"
ID_SHAPE = r"\b(?:[A-Z]{1,3}\d{6,9}|MRN-\d{6}|H\d{6})\b"
AGE = [r"\b(\d{1,3})(?=[- ]year[- ]old|[- ]?y/?o\b| years? old| years\b|y\b)", r"(?:aged|[Aa]ge) (\d{1,3})\b",
       r"(?:Mr|Mrs|Ms) [A-Z][\w'-]+,? \(?(\d{1,3})\)?[,)]"]
POSTCODE = [r"\b[A-Z]{1,2}\d{1,2}[A-Z]? \d[A-Z]{2}\b", r"\b\d{4} [A-Z]{2}\b", r"\b\d{2}-\d{3}\b",
            r"(?<=, )\d{5}\b(?! \d)", r"\b\d{5}(?= [A-Z][a-z])"]
TITLE_NAME = r"\b(?:Dr|Mr|Mrs|Ms|Miss|Prof|[Nn]urse|Pt|Patient|[Nn]eighbour|[Dd]aughter|[Ss]on|[Ww]ife|" \
             r"[Hh]usband)\.? ((?:[A-Z][\w'-]+)(?: [A-Z][\w'-]+){0,2})"
STREET_SFX = (r"(?:Street|St|Road|Rd|Lane|Avenue|Ave|Way|Drive|Close|Court|Place|Square|Gardens|Park|Row|Hill|"
              r"weg|straße|strasse|gasse|platz|allee|vej|gatan|vägen|laan|straat|ulica|sokak|caddesi|tie|katu)")
STREET = [rf"\b(?:Flat \d+, )?\d+[a-z]? (?:[A-Z][\w'.-]* ?){{1,4}}{STREET_SFX}\b",
          rf"\b[A-Z][\w'-]*{STREET_SFX}\.? \d+[a-z]?\b", rf"\b[A-Z][\w'-]* {STREET_SFX}\.? \d+[a-z]?\b",
          r"\b(?:Rue|Via|Calle|C\.|Avenida|Rua|Ulica|ul\.|Piazza|Viale|Plaza) [^\n,]{3,40}?(?= \d|,|\.|$)"]
HOSP = [(r"\b(?:St\.? [A-Z][\w'-]+'s |(?:[A-Z][\w'-]+ ){1,3})(?:General Hospital|University Hospital|Community "
        r"Hospital|Memorial Hospital|Children's Hospital|Royal Infirmary|Medical Center|Health Centre|Hospital|"
        r"Clinic|Infirmary)\b"),
        r"\bKlinikum (?:[A-Z][\w'-]+ ?){1,3}"]

STOP_CAPS = {"The", "Seen", "Dr", "Mr", "Mrs", "Ms", "Patient", "Pt", "Discharged", "Please", "Her", "His", "He",
             "She", "On", "Follow", "Signed", "Name", "Re", "To", "Address", "Date", "This", "Next", "Social",
             "Records", "Clinic", "Hospital", "Booked", "Admitted", "Further", "Contact", "Prescription", "Daughter",
             "Neighbour", "Ambulance", "Policy", "Email", "Repeat", "Postal", "Insurance", "Spoke", "Appointment",
             "Correspondence", "Daytime", "Last", "Nurse", "Lab", "Home", "Case", "Transfer", "Operation", "Emergency",
             "Physiotherapy", "Progress", "Surname", "Forename", "Unit", "Outpatient", "Referred", "MRI", "Plan"}


def _add(spans, m, typ, group=0):
    a, b = m.span(group)
    if b > a:
        spans.append((a, b, typ))


class RuleRecognizer:
    def __init__(self, train_pools: dict[str, list[str]] | None = None):
        p = train_pools or {}
        self.names = set(p.get("first", [])) | set(p.get("last", []))
        cities = sorted(p.get("city", []), key=len, reverse=True)
        self.city_re = re.compile(r"\b(?:" + "|".join(map(re.escape, cities)) + r")\b") if cities else None
        self.word_re = re.compile(r"\b[A-ZÀ-ÖØ-Þ][\w'-]+\b")

    def fixed_shape(self, text: str) -> list[tuple[int, int, str]]:
        """Only the fixed-shape rules: dates, phones, emails, ids, ages, postcodes."""
        s: list[tuple[int, int, str]] = []
        for pat in DATE_PATTERNS:
            for m in re.finditer(pat, text):
                _add(s, m, "DATE")
        for m in re.finditer(EMAIL, text):
            _add(s, m, "EMAIL")
        for m in re.finditer(ID_AFTER, text):
            _add(s, m, "ID", 1)
        for m in re.finditer(ID_SHAPE, text):
            _add(s, m, "ID")
        for pat in AGE:
            for m in re.finditer(pat, text):
                _add(s, m, "AGE", 1)
        for pat in POSTCODE:
            for m in re.finditer(pat, text):
                _add(s, m, "POSTCODE")
        taken = [(a, b) for a, b, _ in s]
        for m in re.finditer(PHONE, text):
            digits = sum(c.isdigit() for c in m.group())
            if digits >= 9 and not any(a <= m.start() and m.end() <= b for a, b in taken):
                _add(s, m, "PHONE")
        return s

    def dictionary(self, text: str) -> list[tuple[int, int, str]]:
        s: list[tuple[int, int, str]] = []
        for m in re.finditer(TITLE_NAME, text):
            _add(s, m, "NAME", 1)
        for m in self.word_re.finditer(text):
            w = m.group()
            if (w in self.names or w.title() in self.names) and w not in STOP_CAPS:
                _add(s, m, "NAME")
        if self.city_re:
            for m in self.city_re.finditer(text):
                _add(s, m, "CITY")
        for pat in STREET:
            for m in re.finditer(pat, text):
                _add(s, m, "STREET")
        for pat in HOSP:
            for m in re.finditer(pat, text):
                _add(s, m, "HOSPITAL")
        return s

    def __call__(self, text: str) -> list[tuple[int, int, str]]:
        return self.fixed_shape(text) + self.dictionary(text)
