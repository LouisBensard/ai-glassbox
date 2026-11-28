"""app/data.py — M10 Stage 0: the recall records (chapter step 7, "Bought").

  fetch()       one call to the CPSC recall service returns the whole collection
  load()        parse a saved file and check it has the shape the corpus expects
  synthetic()   CPSC-schema stand-in records for the smoke path (no network)

The download is untrusted input. It is written to its own directory, parsed as
JSON only (never executed, never unpickled), capped in size, and checked for
the fields the corpus needs before anything else reads it.

Usage (from the repo root):
  python -m app.data --dir data_cpsc                              # the real records (Mac; ~30 MB)
  python -m app.data --synthetic 3000 --seed 7 --dir data_cpsc_smoke   # the smoke stand-in
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import random
import ssl
import sys
import time
import urllib.request

URL = "https://www.saferproducts.gov/RestWebServices/Recall?format=json"
MAX_BYTES = 300 * 1024 * 1024          # the whole collection was ~27 MB in 2026; 10x headroom
REQUIRED = ("RecallNumber", "RecallDate", "Title")
LISTS = ("Products", "Hazards", "Remedies", "RemedyOptions", "Injuries", "Retailers",
         "Manufacturers", "Importers", "Distributors", "ManufacturerCountries", "Images",
         "Inconjunctions", "ProductUPCs")


# ------------------------------------------------------------------ fetch
def _ssl_context() -> ssl.SSLContext:
    """Verified TLS always. Python from python.org on macOS ships without root
    certificates; certifi (installed with requests/transformers) supplies them."""
    try:
        import certifi                                   # noqa: PLC0415
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def fetch(out_dir: str, url: str = URL, timeout: float = 600) -> dict:
    """Download the collection to out_dir/recalls.json; return the manifest.

    The bytes are streamed to a .part file under a size cap, parsed and checked,
    and only then renamed. A failed or partial download leaves no recalls.json."""
    os.makedirs(out_dir, exist_ok=True)
    part, final = os.path.join(out_dir, "recalls.json.part"), os.path.join(out_dir, "recalls.json")
    req = urllib.request.Request(url, headers={"User-Agent": "ai-2026-course/M10 (+recall QA lab)",
                                                "Accept": "application/json"})
    t0, h, n = time.time(), hashlib.sha256(), 0
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as r, open(part, "wb") as f:
        status, ctype = r.status, r.headers.get("Content-Type", "")
        while chunk := r.read(1 << 20):
            n += len(chunk)
            if n > MAX_BYTES:
                raise RuntimeError(f"download exceeded {MAX_BYTES} bytes; refusing (see MAX_BYTES)")
            h.update(chunk)
            f.write(chunk)
    records = load(part)                                  # raises if it is not the expected shape
    os.replace(part, final)
    manifest = dict(url=url, fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    http_status=status, content_type=ctype, bytes=n, sha256=h.hexdigest(),
                    n_records=len(records), seconds=round(time.time() - t0, 1), source="cpsc-recall-service")
    json.dump(manifest, open(os.path.join(out_dir, "fetch_manifest.json"), "w"), indent=1)
    return manifest


# ------------------------------------------------------------------- load
def load(path: str) -> list[dict]:
    """Parse and shape-check. Rejects a file that is not a list of objects, or in
    which more than 5% of records lack RecallNumber, RecallDate or Title (the
    corpus drops the few that do, and counts them)."""
    if os.path.getsize(path) > MAX_BYTES:
        raise RuntimeError(f"{path} is larger than {MAX_BYTES} bytes")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of records, got {type(data).__name__}")
    bad = check_schema(data)
    if bad["not_object"] or bad["missing_required"] > 0.05 * max(1, bad["n"]):
        raise ValueError(f"{path}: not the recall schema: {bad}")
    return data


def check_schema(records: list) -> dict:
    out = dict(n=len(records), not_object=0, missing_required=0, list_field_not_list=0)
    for r in records:
        if not isinstance(r, dict):
            out["not_object"] += 1
            continue
        if any(not r.get(k) for k in REQUIRED):
            out["missing_required"] += 1
        if any(k in r and r[k] is not None and not isinstance(r[k], list) for k in LISTS):
            out["list_field_not_list"] += 1
    return out


def save(records: list[dict], out_dir: str, manifest: dict) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "recalls.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    manifest["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    manifest["bytes"] = os.path.getsize(path)
    json.dump(manifest, open(os.path.join(out_dir, "fetch_manifest.json"), "w"), indent=1)
    return path


# -------------------------------------------------------------- synthetic
# Product kinds: (title phrase, description, hazard choices). Every kind except
# the last few is one the category table of items.py recognises.
_KINDS = [
    ("Rocking Sleepers", "{b} infant rocking sleepers with an inclined seat", ["Suffocation Hazard"]),
    ("Infant Loungers", "{b} infant loungers with padded sides", ["Suffocation Hazard"]),
    ("Bassinets", "{b} bassinets with mesh sides and a folding stand", ["Suffocation Hazard", "Fall Hazard"]),
    ("High Chairs", "{b} high chairs with a removable tray", ["Fall Hazard"]),
    ("Strollers", "{b} lightweight strollers with a folding frame", ["Fall Hazard", "Amputation Hazard"]),
    ("Baby Walkers", "{b} baby walkers with a tray and wheeled base", ["Fall Hazard"]),
    ("Baby Bath Seats", "{b} baby bath seats with suction cups", ["Drowning Hazard"]),
    ("Cribs", "{b} wooden cribs with drop-side rails", ["Entrapment and Suffocation Hazards"]),
    ("Children's Bicycle Helmets", "{b} children's bicycle helmets in sizes S and M", ["Risk of Head Injury"]),
    ("Electric Kettles", "{b} 1.7-litre electric kettles, model {m}", ["Fire and Burn Hazards", "Burn Hazard"]),
    ("Space Heaters", "{b} 1500-watt ceramic space heaters", ["Fire Hazard"]),
    ("Pressure Cookers", "{b} 6-quart electric pressure cookers, model {m}", ["Burn Hazard"]),
    ("Air Fryers", "{b} 5-quart air fryers, model {m}", ["Fire and Burn Hazards"]),
    ("Blenders", "{b} countertop blenders with a 64-ounce jar", ["Laceration Hazard"]),
    ("Portable Chargers", "{b} 10,000 mAh portable chargers, model {m}", ["Fire and Burn Hazards"]),
    ("Power Banks", "{b} power banks with two USB ports", ["Fire Hazard"]),
    ("Electric Bicycles", "{b} electric bicycles with a 48-volt battery", ["Fire Hazard", "Fall Hazard"]),
    ("Electric Scooters", "{b} folding electric scooters, model {m}", ["Fall Hazard", "Fire Hazard"]),
    ("Hoverboards", "{b} self-balancing scooters with LED wheels", ["Fire Hazard"]),
    ("Dressers", "{b} six-drawer dressers in white and oak finishes", ["Tip-Over and Entrapment Hazards"]),
    ("Chests of Drawers", "{b} four-drawer chests, model {m}", ["Tip-Over and Entrapment Hazards"]),
    ("Bunk Beds", "{b} twin-over-twin wooden bunk beds", ["Fall and Entrapment Hazards"]),
    ("Porch Rocking Chairs", "{b} porch rocking chairs", ["Fall Hazard"]),
    ("Folding Chairs", "{b} folding chairs with steel frames", ["Fall and Finger Pinch Hazards"]),
    ("Ladders", "{b} 6-foot aluminum step ladders", ["Fall Hazard"]),
    ("Smoke Alarms", "{b} battery-powered smoke alarms, model {m}", ["Risk of Failure to Alert"]),
    ("Extension Cords", "{b} 25-foot indoor extension cords", ["Fire and Shock Hazards"]),
    ("Toy Building Sets", "{b} magnetic toy building sets with 64 pieces", ["Ingestion Hazard"]),
    ("Water Beads", "{b} water bead activity kits", ["Ingestion and Choking Hazards"]),
    ("Plush Toys", "{b} plush toys with sewn-on eyes", ["Choking Hazard"]),
    ("Children's Hooded Sweatshirts", "{b} children's hooded sweatshirts with neck drawstrings", ["Strangulation Hazard"]),
    ("Children's Pajamas", "{b} children's two-piece pajama sets", ["Burn Hazard; Violation of Federal Flammability Standards"]),
    ("Candles", "{b} three-wick scented candles in glass jars", ["Fire and Burn Hazards"]),
    ("Gas Grills", "{b} four-burner propane gas grills", ["Fire and Burn Hazards"]),
    ("Chainsaws", "{b} 18-inch cordless chainsaws", ["Laceration Hazard"]),
    ("Lawn Mowers", "{b} self-propelled gas lawn mowers", ["Laceration Hazard"]),
    ("Dehumidifiers", "{b} 50-pint dehumidifiers, model {m}", ["Fire and Burn Hazards"]),
    ("Decorative Bowls", "{b} glazed decorative bowls", ["Laceration Hazard"]),          # no category: never askable
    ("Garden Hose Nozzles", "{b} eight-pattern hose nozzles", ["Injury Hazard"]),          # no category
]
_MECH = {
    "Suffocation": "Infants can roll onto their side or stomach, posing a suffocation hazard.",
    "Fall": "The {p} can break or tip during use, posing a fall hazard.",
    "Fire": "The {p} can overheat, posing a fire hazard.",
    "Burn": "Hot contents can escape during use, posing a burn hazard.",
    "Laceration": "The blade assembly can detach, posing a laceration hazard.",
    "Drowning": "The suction cups can release, allowing the seat to tip over, posing a drowning hazard.",
    "Entrapment": "A child's head can become entrapped between the rails, posing entrapment and suffocation hazards.",
    "Head": "The helmets fail to comply with the federal impact standard for bicycle helmets, posing a risk of head injury.",
    "Tip-Over": "The units are unstable if not anchored to the wall, posing tip-over and entrapment hazards.",
    "Alert": "The alarms can fail to sound in the presence of smoke, posing a risk of failure to alert.",
    "Ingestion": "Small parts can be swallowed, posing ingestion and choking hazards.",
    "Choking": "The eyes can detach, posing a choking hazard to young children.",
    "Strangulation": "The drawstrings can become entangled, posing a strangulation hazard.",
    "Shock": "The insulation can crack, posing fire and shock hazards.",
    "Amputation": "The hinge can pinch a child's fingertip, posing an amputation hazard.",
    "Injury": "The nozzle can separate under pressure and strike the user, posing an injury hazard.",
}
_SYL1 = ["Lark", "Pine", "Bright", "Corv", "Tess", "Nest", "Hal", "Trail", "Moss", "Fern", "Cedar", "Blue",
         "Stone", "Oak", "River", "Maple", "North", "Sun", "Iron", "Wren", "Ash", "Elm", "Coral", "Ember"]
_SYL2 = ["spur", "wood", "moor", "ane", "aly", "well", "vor", "head", "row", "field", "brook", "line", "gate",
         "crest", "dale", "ford", "ridge", "haven", "mark", "ton"]
_SUFFIX = ["", "", "", "", " Baby", " Home", " Kids", " Outdoors", " Living"]
_CHAINS = ["Nestwell", "Halvorsen Home", "Trailhead Sports", "Garden Row", "Brightway", "Kestrel Mart",
           "Juniper Market", "Harbor Goods", "Summit Supply", "Meadow & Main", "The Corner Depot"]
_COUNTRIES = ["China"] * 11 + ["Vietnam"] * 2 + ["Mexico", "United States", "Taiwan", "India", "Indonesia",
                                                  "Thailand", "Cambodia", "Malaysia"]
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]


def _units(rng: random.Random) -> str:
    u = rng.random()
    if u < 0.02:
        return ""
    if u < 0.14:
        s = f"About {rng.choice([1.1, 1.2, 1.5, 2.3, 3.4, 17.6])} million"
    elif u < 0.17:
        s = f"{rng.randrange(200, 90000):,}"
    else:
        s = f"About {rng.randrange(2, 900) * rng.choice([10, 100]):,}"
    if rng.random() < 0.2:
        s += f" (in addition, about {rng.randrange(1, 90) * 100:,} were sold in Canada)"
    return s


def _retailer(rng: random.Random, start: dt.date, end: dt.date, price: int) -> list[dict]:
    when = f"from {_MONTHS[start.month - 1]} {start.year} through {_MONTHS[end.month - 1]} {end.year} for about ${price}."
    u = rng.random()
    c = rng.choice(_CHAINS)
    if u < 0.45:
        txt = f"{c} stores nationwide and online at www.{c.split()[0].lower()}.com {when}"
    elif u < 0.65:
        txt = f"Sold exclusively at {c} stores nationwide {when}"
    elif u < 0.80:
        txt = f"Online at {rng.choice(['Amazon.com', 'Walmart.com', 'Etsy.com', 'Wayfair.com'])} {when}"
    elif u < 0.97:
        a, b = rng.sample(_CHAINS, 2)
        txt = f"{a}, {b} and other stores nationwide {when}"
    else:
        return []
    return [{"Name": txt, "CompanyID": ""}]


def synthetic(n: int, seed: int = 7) -> list[dict]:
    """n records in the CPSC schema, with the quirks Stage 0 looks for: unit counts
    in several formats (and a Canadian aside), several products or countries on one
    record, empty lists, remedies outside refund/repair/replace, multi-store retail
    lines, non-breaking spaces and curly quotes, Windows line ends, a few very long
    descriptions, and re-announcements that repeat a brand and product."""
    rng = random.Random(seed)
    brands = sorted({a + b + s for a in _SYL1 for b in _SYL2 for s in _SUFFIX})
    out, start_day = [], dt.date(2014, 1, 1)
    for i in range(n):
        if out and rng.random() < 0.02:                    # a re-announcement: same brand and product
            prev = rng.choice(out)
            r = json.loads(json.dumps(prev))
            r["RecallNumber"] = f"S{i:05d}"
            r["RecallID"] = 100000 + i
            out.append(r)
            continue
        brand = rng.choice(brands)
        kind, desc, hazards = rng.choice(_KINDS)
        hz = rng.choice(hazards)
        day = start_day + dt.timedelta(days=rng.randrange(0, 4700))
        sold_from = day - dt.timedelta(days=rng.randrange(200, 1200))
        model = f"{brand[:2].upper()}-{rng.randrange(10, 99)}"
        d = desc.format(b=brand, m=model) + "."
        if rng.random() < 0.05:                            # a long description: exercises record-aware splitting
            d += " " + " ".join(f"Model {brand[:2].upper()}-{rng.randrange(100, 999)} was sold in "
                                f"{rng.choice(['gray', 'white', 'blue', 'pink', 'green'])} with date code "
                                f"{rng.randrange(1000, 9999)} printed on the label." for _ in range(rng.randrange(12, 30)))
        if rng.random() < 0.03:
            d = d.replace(" ", " ", 2)                # non-breaking spaces, as pasted from a web page
        if rng.random() < 0.03:
            d = d.replace("children's", "children’s")  # a curly apostrophe
        mech_key = next(k for k in _MECH if k.lower() in hz.lower()) if any(k.lower() in hz.lower() for k in _MECH) else "Injury"
        mech = _MECH[mech_key].format(p=kind.lower().rstrip("s"))
        units = _units(rng)
        products = [{"Name": kind, "Description": "", "Model": model, "Type": "", "CategoryID": "",
                     "NumberOfUnits": units}]
        if rng.random() < 0.08:                             # a second product on the same notice
            products.append({"Name": kind + " (travel size)", "Description": "", "Model": model + "T", "Type": "",
                             "CategoryID": "", "NumberOfUnits": units if rng.random() < 0.6 else _units(rng)})
        u = rng.random()
        ropts = (["Refund"] if u < 0.40 else ["Replace"] if u < 0.65 else ["Repair"] if u < 0.85 else
                 ["Refund", "Replace"] if u < 0.93 else [rng.choice(["New Instructions", "Label", "Dispose"])]
                 if u < 0.98 else [])
        word = {"Refund": "a full refund", "Replace": "a free replacement", "Repair": "a free repair kit"}
        remedies = ([{"Name": f"Consumers should immediately stop using the recalled {kind.lower()} and contact "
                              f"{brand} for {word.get(ropts[0], 'instructions')}."}] if ropts and rng.random() < 0.7 else [])
        u = rng.random()
        if u < 0.40:
            inj = "None reported."
        elif u < 0.85:
            k = rng.randrange(2, 60)
            inj = f"The firm has received {k} reports of the {kind.lower().rstrip('s')} failing, including {rng.randrange(1, k)} minor injuries."
        elif u < 0.95:
            inj = f"The firm has received one report of the {kind.lower().rstrip('s')} failing. No injuries have been reported."
        else:
            inj = None
        u = rng.random()
        countries = ([] if u < 0.12 else [rng.choice(_COUNTRIES)] if u < 0.88 else rng.sample(_COUNTRIES[11:], 2)
                     if u < 0.97 else ["USA"])
        rec = {
            "RecallID": 100000 + i, "RecallNumber": f"S{i:05d}", "RecallDate": f"{day.isoformat()}T00:00:00",
            "Title": f"{brand} Recalls {kind} Due to {hz}", "Description": d,
            "URL": f"https://example.invalid/recalls/S{i:05d}", "ConsumerContact": f"{brand} toll-free at 800-555-{rng.randrange(1000, 9999)}.",
            "LastPublishDate": f"{day.isoformat()}T00:00:00", "Products": products, "Inconjunctions": [],
            "Images": [{"URL": f"https://example.invalid/img/S{i:05d}.jpg"}],
            "Injuries": [{"Name": inj}] if inj else [], "Manufacturers": [{"Name": brand, "CompanyID": ""}],
            "Retailers": _retailer(rng, sold_from, day, rng.randrange(8, 400)),
            "Importers": [], "Distributors": [], "ManufacturerCountries": [{"Country": c} for c in countries],
            "ProductUPCs": [], "Hazards": [{"Name": mech, "HazardType": "", "HazardTypeID": ""}],
            "Remedies": remedies, "RemedyOptions": [{"Option": o} for o in ropts],
        }
        if rng.random() < 0.02:
            rec["Description"] = rec["Description"].replace(". ", ".\r\n", 1)   # a Windows line end
        if rng.random() < 0.01:
            rec["Title"] = f"{brand} and {rng.choice(brands)} Recall {kind} Due to {hz}"   # a joint recall
        out.append(rec)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="output directory; holds the download and nothing else")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--synthetic", type=int, default=0, help="write N synthetic records instead of fetching")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.synthetic:
        recs = synthetic(a.synthetic, a.seed)
        path = save(recs, a.dir, dict(source="synthetic", seed=a.seed, n_records=len(recs), url=None,
                                      fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")))
        print(f"{len(recs)} synthetic records -> {path}")
    else:
        print(f"fetching {a.url} (one call returns the whole collection; ~1 minute)", flush=True)
        try:
            m = fetch(a.dir, a.url)
        except Exception as e:                              # noqa: BLE001 — report and stop, leave no partial file
            print(f"fetch failed: {type(e).__name__}: {e}", file=sys.stderr)
            sys.exit(1)
        print(f"{m['n_records']} records, {m['bytes'] / 1e6:.1f} MB in {m['seconds']} s -> {a.dir}/recalls.json"
              f"  sha256 {m['sha256'][:16]}…")
