"""Replace found identifiers with realistic stand-ins of the same kind.

Within one patient the same original text always gets the same stand-in, and every date of that
patient moves by one fixed number of days, so intervals between events are kept.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import random
import re

from .generate import MONTHS

MON = r"([A-Z][a-z]+)"
# Each form: pattern, the order of its day/month/year groups, and how to write a shifted date back.
DATE_FORMS = [
    (re.compile(r"^(\d{4})-(\d{2})-(\d{2})$"), "ymd", lambda d, m: d.isoformat()),
    (re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$"), "dmy",
     lambda d, m: f"{d.day:02d}/{d.month:02d}/{d.year}" if len(m[1]) == 2 else f"{d.day}/{d.month}/{d.year}"),
    (re.compile(r"^(\d{2})/(\d{2})/(\d{2})$"), "dmy2", lambda d, m: f"{d.day:02d}/{d.month:02d}/{d.year % 100:02d}"),
    (re.compile(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})$"), "dmy", lambda d, m: f"{d.day:02d}.{d.month:02d}.{d.year}"),
    (re.compile(rf"^(\d{{1,2}}) {MON} (\d{{4}})$"), "d mon y", lambda d, m: f"{d.day} {_mon(d, m[2])} {d.year}"),
    (re.compile(rf"^(\d{{1,2}})-{MON}-(\d{{4}})$"), "d mon y", lambda d, m: f"{d.day:02d}-{_mon(d, m[2])}-{d.year}"),
    (re.compile(rf"^{MON} (\d{{1,2}}), (\d{{4}})$"), "mon d y", lambda d, m: f"{_mon(d, m[1])} {d.day}, {d.year}"),
    (re.compile(rf"^(\d{{1,2}}) {MON}$"), "d mon", lambda d, m: f"{d.day} {_mon(d, m[2])}"),
    (re.compile(rf"^{MON} (\d{{1,2}})$"), "mon d", lambda d, m: f"{_mon(d, m[1])} {d.day}"),
]


def _mon(d: dt.date, like: str) -> str:
    """The month name of d, written full or short like the original."""
    return MONTHS[d.month - 1] if len(like) > 3 else MONTHS[d.month - 1][:3]


def _month_no(name: str) -> int | None:
    hits = [i for i, x in enumerate(MONTHS) if x.startswith(name[:3])]
    return hits[0] + 1 if hits and (len(name) == 3 or name in MONTHS) else None


def _parse(m: re.Match, kind: str) -> dt.date | None:
    g = m.groups()
    if kind == "ymd":
        y, mo, d = int(g[0]), int(g[1]), int(g[2])
    elif kind == "dmy":
        d, mo, y = int(g[0]), int(g[1]), int(g[2])
        if mo > 12 and d <= 12:  # written month first
            d, mo = mo, d
    elif kind == "dmy2":
        d, mo, y = int(g[0]), int(g[1]), 2000 + int(g[2])
    elif kind == "d mon y":
        d, mo, y = int(g[0]), _month_no(g[1]), int(g[2])
    elif kind == "mon d y":
        mo, d, y = _month_no(g[0]), int(g[1]), int(g[2])
    elif kind == "d mon":
        d, mo, y = int(g[0]), _month_no(g[1]), 2000  # no year written; 2000 is a leap year, so 29 Feb parses
    else:
        mo, d, y = _month_no(g[0]), int(g[1]), 2000
    if mo is None:
        return None
    try:
        return dt.date(y, mo, d)
    except ValueError:
        return None


def _rng(*parts: str) -> random.Random:
    h = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def date_shift_days(patient_key: str, secret: str) -> int:
    return _rng(secret, "shift", patient_key).randint(-180, 180) or 7


def shift_date(text: str, days: int) -> str | None:
    """Shift a date in a known format, keeping the format; None when the format is not recognised."""
    for rx, kind, write in DATE_FORMS:
        m = rx.match(text)
        if m:
            d = _parse(m, kind)
            return write(d + dt.timedelta(days=days), m) if d else None
    return None


def _same_shape(text: str, rng: random.Random) -> str:
    """Digits become random digits and letters random letters, keeping case and punctuation."""
    out = []
    for c in text:
        if c.isdigit():
            out.append(str(rng.randint(0, 9)))
        elif c.isalpha():
            ch = chr(rng.randint(0, 25) + 65)
            out.append(ch if c.isupper() else ch.lower())
        else:
            out.append(c)
    return "".join(out)


class Surrogator:
    def __init__(self, names: list[str], places: list[str], secret: str = "local-secret"):
        self.names, self.places, self.secret = names, places, secret

    def stand_in(self, original: str, typ: str, patient_key: str) -> str:
        rng = _rng(self.secret, patient_key, typ, original.lower())
        if typ == "DATE":
            return shift_date(original, date_shift_days(patient_key, self.secret)) or "[DATE]"
        if typ == "NAME":
            parts = re.split(r"(\W+)", original)
            return "".join(rng.choice(self.names) if p.isalpha() and len(p) > 1 else p for p in parts)
        if typ in ("CITY", "HOSPITAL", "STREET"):
            if typ == "CITY":
                return rng.choice(self.places)
            parts = re.split(r"(\W+)", original)
            return "".join(rng.choice(self.places) if p[:1].isupper() and len(p) > 3 and p.isalpha() else
                           _same_shape(p, rng) if p.isdigit() else p for p in parts)
        if typ == "EMAIL":
            return f"{rng.choice(self.names).lower()}@example.org"
        return _same_shape(original, rng)

    def replace(self, text: str, spans: list, patient_key: str) -> str:
        """Replace non-overlapping spans, longest first where they overlap."""
        chosen: list = []
        for a, b, t in sorted(spans, key=lambda s: (s[0], -(s[1] - s[0]))):
            if chosen and a < chosen[-1][1]:
                if b > chosen[-1][1]:
                    chosen[-1] = (chosen[-1][0], b, chosen[-1][2])
                continue
            chosen.append((a, b, t))
        out, pos = [], 0
        for a, b, t in chosen:
            out.append(text[pos:a])
            out.append(self.stand_in(text[a:b], t, patient_key))
            pos = b
        out.append(text[pos:])
        return "".join(out)
