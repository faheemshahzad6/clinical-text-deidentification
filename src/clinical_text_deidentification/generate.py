"""Synthetic clinical notes with planted identifiers and exact gold character spans."""

from __future__ import annotations

import datetime as dt
import random
import re
import string

from . import templates as T
from .pools import SPLITS, build_pools

TYPES = ["NAME", "DATE", "AGE", "ID", "PHONE", "EMAIL", "STREET", "CITY", "POSTCODE", "HOSPITAL"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
SLOT = re.compile(r"\{([A-Z0-9]+)\}")


def split_list(items: list, seed: int) -> dict[str, list]:
    """Split a template list 60/20/20 by item, deterministically."""
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    a, b = int(len(idx) * 0.6), int(len(idx) * 0.8)
    parts = {"train": idx[:a], "dev": idx[a:b], "test": idx[b:]}
    return {k: [items[i] for i in sorted(v)] for k, v in parts.items()}


# ---- value renderers -------------------------------------------------------------------------------

def render_date(rng: random.Random, d: dt.date) -> str:
    m = MONTHS[d.month - 1]
    fmts = [
        f"{d.day:02d}/{d.month:02d}/{d.year}", f"{d.day}/{d.month}/{d.year}", f"{d.day} {m} {d.year}",
        f"{m} {d.day}, {d.year}", d.isoformat(), f"{d.day:02d}.{d.month:02d}.{d.year}",
        f"{d.day} {m[:3]} {d.year}", f"{d.day:02d}/{d.month:02d}/{d.year % 100:02d}", f"{d.day} {m}",
        f"{m[:3]} {d.day}", f"{d.month}/{d.day}/{d.year}", f"{d.day:02d}-{m[:3]}-{d.year}",
    ]
    return rng.choice(fmts)


def random_date(rng: random.Random, start: int = 2015, end: int = 2026) -> dt.date:
    a = dt.date(start, 1, 1).toordinal()
    return dt.date.fromordinal(rng.randint(a, dt.date(end, 12, 28).toordinal()))


def render_mrn(rng: random.Random) -> str:
    d = lambda n: "".join(rng.choice(string.digits) for _ in range(n))
    L = lambda n: "".join(rng.choice(string.ascii_uppercase) for _ in range(n))
    return rng.choice([f"{d(4)} {d(4)}", d(7), d(8), f"{L(1)}{d(7)}", f"{d(2)}-{d(3)}-{d(3)}",
                       f"MRN-{d(6)}", f"{L(2)}{d(6)}", f"{d(3)} {d(3)} {d(4)}", f"H{d(6)}"])


def render_ins(rng: random.Random) -> str:
    d = lambda n: "".join(rng.choice(string.digits) for _ in range(n))
    L = lambda n: "".join(rng.choice(string.ascii_uppercase) for _ in range(n))
    return rng.choice([f"{d(3)} {d(3)} {d(4)}", f"{L(1)}{d(9)}", f"{L(3)}{d(9)}", f"{d(3)}-{d(2)}-{d(4)}",
                       f"{L(2)} {d(2)} {d(2)} {d(2)} {L(1)}", f"{d(10)}"])


def render_phone(rng: random.Random) -> str:
    d = lambda n: "".join(rng.choice(string.digits) for _ in range(n))
    return rng.choice([f"0{d(3)} {d(4)} {d(4)}", f"({d(3)}) {d(3)}-{d(4)}", f"+44 {d(2)} {d(4)} {d(4)}",
                       f"{d(3)}-{d(3)}-{d(4)}", f"+49 {d(3)} {d(7)}", f"07{d(3)} {d(6)}", f"0{d(4)} {d(6)}",
                       f"+1 {d(3)} {d(3)} {d(4)}", f"{d(3)}.{d(3)}.{d(4)}", f"0{d(2)} {d(2)} {d(2)} {d(2)} {d(2)}"])


def render_postcode(rng: random.Random) -> str:
    d = lambda n: "".join(rng.choice(string.digits) for _ in range(n))
    L = lambda n: "".join(rng.choice("ABCDEFGHJKLMNPRSTUWYZ") for _ in range(n))
    return rng.choice([d(5), f"{L(2)}{d(1)} {d(1)}{L(2)}", f"{L(1)}{d(2)} {d(1)}{L(2)}", d(5), f"{d(4)} {L(2)}",
                       f"{d(2)}-{d(3)}"])


def render_age(rng: random.Random) -> str:
    return str(rng.choice([rng.randint(18, 89), rng.randint(18, 89), rng.randint(90, 104), rng.randint(1, 17)]))


SLOT_TYPES = {"P": "NAME", "PF": "NAME", "PL": "NAME", "DR": "NAME", "DRF": "NAME", "GP": "NAME", "RF": "NAME",
              "RN": "NAME", "NU": "NAME", "MRN": "ID", "INS": "ID", "HOSP": "HOSPITAL", "HOSP2": "HOSPITAL",
              "CITY": "CITY", "STREET": "STREET", "PC": "POSTCODE", "EMAIL": "EMAIL", "PHONE": "PHONE",
              "PHONE2": "PHONE", "AGE": "AGE", "DOB": "DATE", "DATE": "DATE", "DATE2": "DATE"}


def template_seed() -> int:
    """The first seed from 1234 up whose template split gives every split every identifier type."""
    for seed in range(1234, 1334):
        h, b = split_list(T.HEADERS, seed), split_list(T.BODY, seed + 1)
        if all({SLOT_TYPES[k] for t in h[s] + b[s] for k in SLOT.findall(t) if k in SLOT_TYPES} == set(TYPES)
               for s in ("train", "dev", "test")):
            return seed
    raise RuntimeError("no template seed covers every type in every split")


class NoteMaker:
    def __init__(self, split: str, pools: dict, seed: int):
        self.split = split
        self.p = pools[split]
        self.rng = random.Random(seed)
        tseed = template_seed()  # fixed and independent of the note seed
        self.headers = split_list(T.HEADERS, tseed)[split]
        self.body = split_list(T.BODY, tseed + 1)[split]
        self.filler = split_list(T.FILLER, tseed + 2)[split]
        self.hsuffix = T.HOSP_SUFFIX

    def person(self) -> dict:
        r = self.rng
        return {"first": r.choice(self.p["first"]), "last": r.choice(self.p["last"])}

    def full(self, who: dict) -> str:
        r, f, last = self.rng, who["first"], who["last"]
        return r.choice([f"{f} {last}", f"{f} {last}", f"{last}, {f}", f"{f[0]}. {last}", f"{f} {last}".upper(),
                         f"{f} {r.choice(self.p['first'])} {last}"])

    def hospital(self) -> str:
        r = self.rng
        sfx = r.choice(self.hsuffix)
        base = r.choice([r.choice(self.p["city"]), r.choice(self.p["last"]), f"St {r.choice(self.p['first'])}'s"])
        if base.startswith("St "):
            sfx = r.choice(["Hospital", "Infirmary", "Medical Center"])
        return f"{sfx} {base}" if sfx == "Klinikum" else f"{base} {sfx}"

    def street(self) -> str:
        r = self.rng
        s, n = r.choice(self.p["street"]), str(r.randint(1, 240))
        return r.choice([f"{n} {s}", f"{s} {n}", f"Flat {r.randint(1, 30)}, {n} {s}", f"{n}{r.choice('ab')} {s}"])

    def email(self, who: dict) -> str:
        r = self.rng
        f, last = who["first"].lower(), who["last"].lower()
        user = r.choice([f"{f}.{last}", f"{f[0]}{last}", f"{f}{r.randint(1, 99)}", f"{last}.{f[0]}"])
        user = "".join(c for c in user if c.isascii() and (c.isalnum() or c in "._")) or "user"
        return f"{user}@{r.choice(self.p['domain'])}"

    def make(self, note_id: str) -> dict:
        r = self.rng
        pat, dr, gp, rel, nu = self.person(), self.person(), self.person(), self.person(), self.person()
        rel["last"] = pat["last"] if r.random() < 0.5 else rel["last"]
        base = random_date(r)
        fixed = {
            "P": ("NAME", None), "PF": ("NAME", pat["first"]), "PL": ("NAME", pat["last"]),
            "DR": ("NAME", dr["last"]), "DRF": ("NAME", f"{dr['first']} {dr['last']}"),
            "GP": ("NAME", gp["last"]), "RF": ("NAME", rel["first"]), "RN": ("NAME", None),
            "NU": ("NAME", nu["first"] if r.random() < 0.6 else f"{nu['first']} {nu['last']}"),
            "MRN": ("ID", render_mrn(r)), "INS": ("ID", render_ins(r)),
            "HOSP": ("HOSPITAL", self.hospital()), "HOSP2": ("HOSPITAL", self.hospital()),
            "CITY": ("CITY", r.choice(self.p["city"])), "STREET": ("STREET", self.street()),
            "PC": ("POSTCODE", render_postcode(r)), "EMAIL": ("EMAIL", self.email(r.choice([pat, rel]))),
            "PHONE": ("PHONE", render_phone(r)), "PHONE2": ("PHONE", render_phone(r)),
            "AGE": ("AGE", render_age(r)),
            "DOB": ("DATE", render_date(r, random_date(r, 1930, 2008))),
            "SEX": (None, r.choice(T.SEX)), "REL": (None, r.choice(T.REL)),
        }
        pieces = [r.choice(self.headers)]
        n_body, n_fill = r.randint(3, 7), r.randint(1, 3)
        sents = r.sample(self.body, n_body) + r.sample(self.filler, n_fill)
        r.shuffle(sents)
        pieces.append(" ".join(sents))
        if r.random() < 0.7:
            pieces.append(r.choice(["Dr {DRF}\n{HOSP}", "Signed: Dr {DR}", "Yours sincerely,\nDr {DRF}",
                                    "Electronically signed by {DRF} on {DATE}", "-- {NU}, staff nurse"]))
        tmpl = "\n\n".join(pieces)
        text, spans, pos = [], [], 0
        out_len = 0
        for m in SLOT.finditer(tmpl):
            lit = tmpl[pos:m.start()]
            text.append(lit)
            out_len += len(lit)
            key = m.group(1)
            typ, val = fixed.get(key, (None, None))
            if key == "P":
                val = self.full(pat)
            elif key == "RN":
                val = self.full(rel)
            elif key in ("DATE", "DATE2"):
                typ, val = "DATE", render_date(r, base + dt.timedelta(days=r.randint(0, 400)))
            text.append(val)
            if typ:
                spans.append([out_len, out_len + len(val), typ])
            out_len += len(val)
            pos = m.end()
        text.append(tmpl[pos:])
        return {"id": note_id, "split": self.split, "text": "".join(text), "spans": spans}


def generate(sizes: dict[str, int], seed: int = 13) -> dict[str, list[dict]]:
    pools = build_pools(seed)
    out = {}
    for i, s in enumerate(SPLITS):
        mk = NoteMaker(s, pools, seed * 100 + i)
        out[s] = [mk.make(f"{s}-{j:05d}") for j in range(sizes[s])]
    return out
