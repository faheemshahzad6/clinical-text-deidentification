"""Value pools (names, places, streets, email domains) drawn from Faker and split by value.

Each pool is split into train, dev and test parts with no value in common, so the test set holds
names and places that neither the model nor the dictionary rules ever saw.
"""

from __future__ import annotations

import random

from faker import Faker

LOCALES = ["en_US", "en_GB", "de_DE", "fr_FR", "es_ES", "it_IT", "nl_NL", "pl_PL", "tr_TR", "en_IN",
           "pt_BR", "sv_SE", "da_DK", "cs_CZ", "en_IE", "fi_FI"]
SPLITS = ("train", "dev", "test")
SHARES = {"train": 0.6, "dev": 0.2, "test": 0.2}

# Words that are names elsewhere but common clinical words or eponyms here; kept out of name pools
# so a hard-negative sentence about "Parkinson's disease" is never also a planted name.
CLINICAL_WORDS = {
    "Parkinson", "Crohn", "Hodgkin", "Alzheimer", "Addison", "Cushing", "Graves", "Bell", "Down", "Apgar",
    "Glasgow", "Wilson", "Raynaud", "Barrett", "Hashimoto", "Huntington", "Marfan", "Turner", "Paget",
    "Babinski", "Murphy", "Romberg", "Foley", "Doppler", "Gram", "Kernig", "Brudzinski", "Homans", "Lyme",
    "May", "June", "April", "August", "Will", "Mark", "Rose", "Hope", "Faith", "Grace", "Patience", "Major",
    "Young", "Little", "Long", "Short", "Strong", "Small", "White", "Black", "Brown", "Green", "Gray", "Grey",
    "Christian", "Page", "Day", "Ward", "Bed", "Rest", "Care", "Sharp", "Swift", "Moody", "Mild", "Best",
}

DOMAINS = ["mailbox.org", "post.example", "webmail.example", "inbox.example", "mail.example", "freemail.example",
           "online.example", "home.example", "net.example", "family.example", "posteo.example", "maildrop.example",
           "lettermail.example", "homepost.example", "quickmail.example", "openbox.example", "citymail.example",
           "privatemail.example", "corner.example", "telemail.example"]


def _collect(fn, n: int) -> list[str]:
    out = set()
    for _ in range(n):
        v = fn().strip()
        if v:
            out.add(v)
    return sorted(out)


def _ok_name(v: str) -> bool:
    return v[:1].isupper() and len(v) >= 3 and v.replace("-", "").replace("'", "").isalpha()


def build_raw_pools(seed: int = 0) -> dict[str, list[str]]:
    firsts, lasts, cities, streets = set(), set(), set(), set()
    for i, loc in enumerate(LOCALES):
        f = Faker(loc)
        f.seed_instance(seed + i)
        firsts.update(_collect(f.first_name, 600))
        lasts.update(_collect(f.last_name, 600))
        cities.update(_collect(f.city, 300))
        streets.update(_collect(f.street_name, 300))
    firsts = {v for v in firsts if _ok_name(v) and v not in CLINICAL_WORDS}
    lasts = {v for v in lasts if _ok_name(v) and v not in CLINICAL_WORDS}
    lasts -= firsts  # a value lives in one pool only, so splits stay clean across pools
    cities = {v for v in cities if v[:1].isupper() and len(v) >= 3 and not any(c.isdigit() for c in v)}
    cities = {v for v in cities if v.split()[0] not in CLINICAL_WORDS and v not in firsts | lasts}
    streets = {v for v in streets if v[:1].isupper() and not any(c.isdigit() for c in v) and len(v) >= 5}
    return {"first": sorted(firsts), "last": sorted(lasts), "city": sorted(cities), "street": sorted(streets),
            "domain": sorted(DOMAINS)}


def split_values(values: list[str], seed: int) -> dict[str, list[str]]:
    rng = random.Random(seed)
    vals = list(values)
    rng.shuffle(vals)
    n = len(vals)
    a, b = int(n * SHARES["train"]), int(n * (SHARES["train"] + SHARES["dev"]))
    return {"train": sorted(vals[:a]), "dev": sorted(vals[a:b]), "test": sorted(vals[b:])}


def build_pools(seed: int = 0) -> dict[str, dict[str, list[str]]]:
    """Returns pools[split][kind] -> list of values; the three splits share no value."""
    raw = build_raw_pools(seed)
    by_kind = {k: split_values(v, seed + j) for j, (k, v) in enumerate(sorted(raw.items()))}
    return {s: {k: by_kind[k][s] for k in by_kind} for s in SPLITS}
