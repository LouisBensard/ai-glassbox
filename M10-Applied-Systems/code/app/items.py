"""app/items.py — M10 Stage 2: the item set, keyed by program, phrased away from the record (chapter step 26).

  Item              one question with its truth record and canonical truth value
  category()        the fixed table: a record's product -> an everyday category phrase
  phrase()          brand + category, then a field's template
  generate()        seeded draw: record, field, truth from the ledger; keep only unique, low-overlap items
  counting_items()  questions whose answer is a count over the ledger (step 28's case)
  handwritten_slots()  the ~15 slots the reader fills by hand (phrasing only; truth comes from the ledger)

The items are private. They are written to a directory that .gitignore keeps
out of version control, the seed that drew them is kept there and never
printed, and every item carries the set's canary string. Nothing in this
module prints an item; the command line reports counts only.

Usage (from the repo root):
  python -m app.items --corpus app_out --private app/private                       # the real set (secret seed)
  python -m app.items --corpus app_out_smoke --private app/private/smoke --smoke   # public smoke seed
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import secrets
from collections import Counter
from dataclasses import asdict, dataclass, field

from app.lexical import terms

ASKABLE = ("units", "remedy", "month", "country", "retailer", "incidents")      # F_askable, step 26
OVERLAP_CAP = 0.5
KINDS = ("single", "free_text", "counting", "handwritten")


@dataclass
class Item:
    id: str
    kind: str                          # single | free_text | counting | handwritten
    question: str
    field: str | None                  # an ASKABLE field, "hazard" (free text) or "count"
    truth: object = None               # canonical value: int for units/incidents/count, str otherwise
    truth_id: str | None = None        # the record that holds the answer (the citation target)
    truth_ids: list[str] = field(default_factory=list)    # counting: every matching record
    rubric: list[dict] = field(default_factory=list)      # free text: M7's {criterion, pass_example, fail_example}
    meta: dict = field(default_factory=dict)              # template, overlap, canary, filter

    def __post_init__(self):
        assert self.kind in KINDS, f"{self.id}: unknown kind {self.kind!r}"


# ------------------------------------------------- the category table (step 26)
# Ordered: the first pattern that matches the title's product phrase (else the
# description) wins, so specific entries precede general ones. Each phrase avoids
# the words that trigger it, so the question does not copy the record.
CATEGORIES: list[tuple[str, str]] = [
    (r"rocking sleeper|rock(?:ing|er) bassinet|rocking cradle", "baby rockers"),
    (r"(?:infant|baby|inclined) (?:sleeper|lounger)s?|lounger|sleep(?:ing)? pod|baby nest", "baby sleep pods"),
    (r"bassinet", "baby cots"),
    (r"high ?chair", "baby seats with trays"),
    (r"stroller|pram\b|buggy|jogger", "baby buggies"),
    (r"(?:baby )?walker", "toddler walking frames"),
    (r"bath (?:seat|ring)|bather", "tub supports for infants"),
    (r"\bcrib", "baby beds"),
    (r"play ?yard|playpen", "travel cots"),
    (r"(?:baby|safety|pet) gate", "stair barriers"),
    (r"baby carrier|baby sling|wrap carrier", "front packs for infants"),
    (r"pacifier|teether|teething", "soothers for babies"),
    (r"helmet", "head protectors"),
    (r"electric bicycle|e-?bike", "battery-assisted bikes"),
    (r"hoverboard|self-balancing", "balance boards"),
    (r"scooter", "stand-on rides"),
    (r"bicycle|\bbike", "pedal cycles"),
    (r"kettle", "water boilers"),
    (r"space heater|heater", "room warmers"),
    (r"pressure cooker|multi-?cooker|slow cooker", "electric pots"),
    (r"air fryer", "hot-air cooking machines"),
    (r"blender", "smoothie makers"),
    (r"coffee maker|espresso", "brewing machines"),
    (r"toaster", "bread browners"),
    (r"dehumidifier", "damp-air extractors"),
    (r"humidifier", "mist machines"),
    (r"dishwasher", "dish cleaning machines"),
    (r"refrigerator|freezer|fridge", "cold storage appliances"),
    (r"portable charger|power bank|battery pack", "pocket power packs"),
    (r"charger", "power adapters"),
    (r"extension cord|power strip|surge protector", "plug boards"),
    (r"smoke alarm|smoke detector|carbon monoxide|co alarm", "home alarms"),
    (r"dresser|chests? of drawers|drawer chest", "bedroom storage units"),
    (r"bunk bed|loft bed", "stacked beds"),
    (r"mattress", "sleep pads"),
    (r"porch rocking chair|outdoor rocking chair|porch rocker", "outdoor rockers"),
    (r"rocking chair|rocker|glider", "swaying seats"),
    (r"chair", "seating"),
    (r"ladder|step stool", "climbing steps"),
    (r"water bead", "jelly beads"),
    (r"magnet", "snap-together tiles"),
    (r"plush|stuffed (?:toy|animal)|teddy", "soft toys"),
    (r"hood(?:ed|ie)|sweatshirt|drawstring|jacket", "kids' outerwear"),
    (r"pajama|sleepwear|nightgown", "nightwear"),
    (r"candle", "scented wax lights"),
    (r"fire ?pit|patio heater", "garden burners"),
    (r"grill|barbecue", "outdoor cookers"),
    (r"chain ?saw", "tree-cutting tools"),
    (r"mower", "grass cutters"),
    (r"trimmer|edger|leaf blower", "garden power tools"),
    (r"generator", "backup power units"),
    (r"trampoline", "bounce mats"),
    (r"\batv|all-terrain|off-road", "quad bikes"),
    (r"vacuum", "floor cleaners"),
    (r"\btoys?\b", "playthings"),
]
_CAT = [(re.compile(p, re.I), c) for p, c in CATEGORIES]

# Field templates. Templates 0 are the ones the toy questions use (chapter steps 15, 26).
TEMPLATES: dict[str, list[str]] = {
    "units": ["How many {x} were pulled from sale in the United States?",
              "Roughly how many {x} were affected?",
              "What number of {x} does the safety notice cover?"],
    "remedy": ["What are owners of the {x} offered: their money back, a fix, or a new one?",
               "What do buyers of the {x} get under the safety notice?"],
    "month": ["In which month and year were the {x} pulled from sale?",
              "When was the safety notice for the {x} issued? Give the month and year."],
    "country": ["In which country were the {x} made?",
                "Where were the {x} produced?"],
    "retailer": ["Which shop chain sold the {x}?",
                 "Which retail chain had the {x} on its shelves?"],
    "incidents": ["How many complaints did the maker of the {x} get before the safety notice?",
                  "How many complaints had been logged about the {x}?"],
    "hazard": ["What is the danger with the {x}?",
               "Why were the {x} pulled from sale?"],
}
COUNT_TEMPLATES = {
    "country": "How many recalls announced in {year} were for products made in {value}?",
    "remedy": "How many recalls announced in {year} offered {value}?",
    "hazard": "How many recalls announced in {year} were for a {value} hazard?",
}
REMEDY_PHRASE = {"refund": "a refund", "repair": "a repair", "replace": "a replacement"}


def category(row: dict) -> str | None:
    for text in (row.get("product") or "", row.get("description") or ""):
        for pat, cat in _CAT:
            if pat.search(text):
                return cat
    return None


def subject(brand: str, cat: str) -> str:
    """Brand, then category; a word repeated at the join is said once
    ('Larkspur Baby' + 'baby rockers' -> 'Larkspur baby rockers')."""
    b = brand.split()
    if b and b[-1].lower() == cat.split()[0].lower():
        b = b[:-1]
    return " ".join(b + [cat])


def phrase(fld: str, template: int, brand: str, cat: str) -> str:
    return TEMPLATES[fld][template].format(x=subject(brand, cat))


def overlap(question: str, record_text: str) -> float:
    """Share of the question's terms (step 9's processing) found in its record."""
    q = terms(question)
    r = set(terms(record_text))
    return sum(t in r for t in q) / len(q) if q else 0.0


def identity_counts(led: dict[str, dict]) -> Counter:
    """How many records share each (brand, category): the identifying attributes
    a generated question names. An item is kept only if its pair is unique."""
    return Counter((r["brand"].casefold(), category(r)) for r in led.values() if r.get("brand") and category(r))


# ------------------------------------------------------------- generation
def generate(rows: list[dict], led: dict[str, dict], seed: str, *, n_single: int = 300, n_free: int = 12,
             canary: str = "") -> tuple[list[Item], dict]:
    """Draw records in a seeded order; for each, a field with a defined value and a
    template; keep the item only if its (brand, category) is unique in the corpus
    and its overlap with the record is at most OVERLAP_CAP. One item per record.
    Returns (items, counts of every reason a draw was dropped)."""
    rng = random.Random(seed)
    text = {r["id"]: r["text"] for r in rows}
    ids = sorted(led)
    rng.shuffle(ids)
    uniq = identity_counts(led)
    hazards = sorted({r["hazard_phrase"].lower() for r in led.values() if r.get("hazard_phrase")}) or ["fire hazard"]
    drop = Counter()
    single, free = [], []
    for rid in ids:
        if len(single) >= n_single and len(free) >= n_free:
            break
        row = led[rid]
        cat = category(row)
        if not row.get("brand"):
            drop["no brand in title"] += 1
            continue
        if cat is None:
            drop["no category"] += 1
            continue
        if uniq[(row["brand"].casefold(), cat)] != 1:
            drop["brand and category not unique"] += 1
            continue
        if len(single) < n_single:
            fields = [f for f in ASKABLE if row.get(f) is not None]
            if not fields:
                drop["no askable field"] += 1
                continue
            fld = rng.choice(fields)
            t = rng.randrange(len(TEMPLATES[fld]))
            q = phrase(fld, t, row["brand"], cat)
            ov = overlap(q, text[rid])
            if ov > OVERLAP_CAP:
                drop["overlap above cap"] += 1
                continue
            single.append(Item(id="", kind="single", question=q, field=fld, truth=row[fld], truth_id=rid,
                               meta=dict(template=t, overlap=round(ov, 4), canary=canary)))
        elif row.get("hazard_phrase") and row.get("hazard_text"):
            t = rng.randrange(len(TEMPLATES["hazard"]))
            q = phrase("hazard", t, row["brand"], cat)
            ov = overlap(q, text[rid])
            if ov > OVERLAP_CAP:
                drop["overlap above cap"] += 1
                continue
            free.append(Item(id="", kind="free_text", question=q, field="hazard", truth_id=rid,
                             rubric=hazard_rubric(row, rng.choice(hazards)),
                             meta=dict(template=t, overlap=round(ov, 4), canary=canary)))
    rng.shuffle(single)
    for i, it in enumerate(single, 1):
        it.id = f"P-{i:04d}"
    for i, it in enumerate(free, 1):
        it.id = f"F-{i:02d}"
    drop["kept single"], drop["kept free text"] = len(single), len(free)
    return single + free, dict(drop)


def hazard_rubric(row: dict, other: str) -> list[dict]:
    """A free-text item's rubric, built from the record's hazard fields, in M7's
    format (criterion, an answer that passes, one that fails; eval/judge.py)."""
    hz = row["hazard_phrase"].lower()
    other = other if other != hz else "fire hazard" if hz != "fire hazard" else "fall hazard"
    return [dict(criterion=f"Names the hazard the notice gives ({hz}).", pass_example=f"It poses a {hz}.",
                 fail_example=f"It poses a {other}."),
            dict(criterion="Describes how the hazard arises, consistently with the record.",
                 pass_example=row["hazard_text"], fail_example="The product is unsafe."),
            dict(criterion="States nothing about the hazard that the record does not say.",
                 pass_example=row["hazard_text"], fail_example=row["hazard_text"] + " It has caused several deaths.")]


def matches(row: dict, flt: dict) -> bool:
    """The filter a counting item is defined by, applied to one ledger row: every
    condition present must hold (year, country, remedy, hazard word)."""
    from app.corpus import REMEDIES                                      # noqa: PLC0415
    if flt.get("year") is not None and row["year"] != int(flt["year"]):
        return False
    if "country" in flt and flt["country"] not in row["countries"]:
        return False
    if "remedy" in flt and flt["remedy"] not in {REMEDIES.get(o) for o in row["remedy_options"]}:
        return False
    if "hazard" in flt and flt["hazard"] not in row["hazard_words"]:
        return False
    return True


def count(led: dict[str, dict], flt: dict) -> list[str]:
    return sorted(r["id"] for r in led.values() if matches(r, flt))


def counting_items(led: dict[str, dict], seed: str, n: int = 8, canary: str = "", min_count: int = 2,
                   min_year_records: int = 20) -> list[Item]:
    """n counting questions over (year, attribute) filters, cycling country,
    remedy, hazard; truth = the number of ledger rows matching, ids kept."""
    rng = random.Random(seed + "/count")
    years = Counter(r["year"] for r in led.values())
    pool_years = sorted(y for y, k in years.items() if k >= min_year_records) or sorted(years)
    out, seen, tries = [], set(), 0
    kinds = ["country", "remedy", "hazard"]
    while len(out) < n and tries < 2000:
        tries += 1
        kind, year = kinds[len(out) % 3], rng.choice(pool_years)
        rows = [r for r in led.values() if r["year"] == year]
        values = Counter(v for r in rows for v in
                         (r["countries"] if kind == "country" else
                          [o for o in r["remedy_options"] if o in ("refund", "repair", "replace", "replacement")]
                          if kind == "remedy" else r["hazard_words"]))
        if kind == "remedy":
            values = Counter({("replace" if v == "replacement" else v): k for v, k in values.items()})
        cands = sorted(v for v, k in values.items() if k >= min_count)
        if not cands:
            continue
        value = rng.choice(cands)
        flt = {"year": year, kind: value}
        if json.dumps(flt, sort_keys=True) in seen:
            continue
        seen.add(json.dumps(flt, sort_keys=True))
        ids = count(led, flt)
        if len(ids) < min_count:
            continue
        shown = (value.title() if kind == "country" else REMEDY_PHRASE[value] if kind == "remedy" else value)
        q = COUNT_TEMPLATES[kind].format(year=year, value=shown)
        out.append(Item(id=f"N-{len(out) + 1:02d}", kind="counting", question=q, field="count", truth=len(ids),
                        truth_ids=ids, meta=dict(filter=flt, canary=canary)))
    return out


def handwritten_slots(n: int = 15, canary: str = "") -> list[Item]:
    """Empty slots. The reader writes each question the way a colleague would ask
    it, names the record (truth_id) and the field; validate.py reads the truth
    from the ledger, so no answer is ever typed by hand."""
    return [Item(id=f"H-{i:02d}", kind="handwritten", question="TODO", field="TODO", truth_id="TODO",
                 meta=dict(canary=canary, note="field: one of " + ", ".join(ASKABLE)))
            for i in range(1, n + 1)]


def smoke_handwritten(rows, led, seed: str, n: int = 15, canary: str = "", exclude: set | None = None) -> list[Item]:
    """The smoke path's stand-in for the reader's hand-written items: the last
    template of each field, on records the generator did not use."""
    rng = random.Random(seed + "/hand")
    uniq, out = identity_counts(led), []
    ids = [i for i in sorted(led) if i not in (exclude or set())]
    rng.shuffle(ids)
    for rid in ids:
        row, cat = led[rid], category(led[rid])
        if len(out) >= n or not (row.get("brand") and cat) or uniq[(row["brand"].casefold(), cat)] != 1:
            continue
        fields = [f for f in ASKABLE if row.get(f) is not None]
        if not fields:
            continue
        fld = rng.choice(fields)
        out.append(Item(id=f"H-{len(out) + 1:02d}", kind="handwritten", question=phrase(fld, -1, row["brand"], cat),
                        field=fld, truth_id=rid, meta=dict(canary=canary, smoke=True)))
    return out


# --------------------------------------------------------------------- io
def save_jsonl(items: list[Item], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[Item]:
    return [Item(**json.loads(x)) for x in open(path, encoding="utf-8") if x.strip()]


def load_all(private: str) -> list[Item]:
    """The program-generated items plus the filled hand-written ones."""
    items = load_jsonl(os.path.join(private, "items.jsonl"))
    hw = os.path.join(private, "handwritten.jsonl")
    if os.path.exists(hw):
        items += [it for it in load_jsonl(hw) if it.question != "TODO"]
    return items


def secret(private: str, name: str, nbytes: int, smoke_value: str | None) -> str:
    """Read private/<name>, creating it on first use (owner-readable only)."""
    path = os.path.join(private, name)
    if smoke_value is not None:
        return smoke_value
    if not os.path.exists(path):
        os.makedirs(private, exist_ok=True)
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            f.write(secrets.token_hex(nbytes))
    return open(path).read().strip()


if __name__ == "__main__":
    from app.corpus import load_corpus                                   # noqa: PLC0415
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--private", required=True, help="git-ignored directory for the items, seed and canary")
    ap.add_argument("--n-single", type=int, default=300)
    ap.add_argument("--n-free", type=int, default=12)
    ap.add_argument("--n-count", type=int, default=8)
    ap.add_argument("--n-hand", type=int, default=15)
    ap.add_argument("--smoke", action="store_true", help="public seed; hand-written slots filled by program")
    ap.add_argument("--force", action="store_true", help="overwrite an existing item set")
    a = ap.parse_args()
    out = os.path.join(a.private, "items.jsonl")
    if os.path.exists(out) and not a.force:
        raise SystemExit(f"{out} exists; an item set is drawn once (its hash may be recorded). --force to redraw.")
    rows, led = load_corpus(a.corpus)
    seed = secret(a.private, "seed.txt", 16, "smoke-2026" if a.smoke else None)
    canary = "M10-CANARY-" + secret(a.private, "canary.txt", 12, "smoke0000000000000000000" if a.smoke else None)
    items, drops = generate(rows, led, seed, n_single=a.n_single, n_free=a.n_free, canary=canary)
    items += counting_items(led, seed, a.n_count, canary)
    save_jsonl(items, out)
    used = {it.truth_id for it in items if it.truth_id}
    hw_path = os.path.join(a.private, "handwritten.jsonl")
    if a.smoke:
        save_jsonl(smoke_handwritten(rows, led, seed, a.n_hand, canary, used), hw_path)
    elif not os.path.exists(hw_path):
        save_jsonl(handwritten_slots(a.n_hand, canary), hw_path)
    by = Counter((it.kind, it.field) for it in items)
    print(f"item set ({'SMOKE, public seed' if a.smoke else 'secret seed in ' + a.private + '/seed.txt'}):")
    for (k, f), n in sorted(by.items()):
        print(f"  {k:10s} {f:10s} {n:4d}")
    print("draws dropped / kept: " + ", ".join(f"{k} {v}" for k, v in sorted(drops.items())))
    print(f"-> {out} and {hw_path} (not printed; run app.validate)")
