"""M10 Stage 1 gate, part 1: rendering, the ledger, provenance (chapter step 7)."""
import copy

from app import corpus, data
from app.toy import RECORDS, T26_003_TEXT


def test_toy_rendering_matches_the_chapter():
    assert corpus.render(RECORDS[2]) == T26_003_TEXT
    assert [len(corpus.render(r).split()) for r in RECORDS] == [75, 72, 93, 70, 70, 85]   # 465 words in all


def test_toy_ledger_row():
    row = corpus.ledger_row(RECORDS[2])
    assert (row["id"], row["brand"], row["units"], row["units_text"], row["remedy"], row["country"],
            row["retailer"], row["incidents"], row["month"]) == (
        "T26-003", "Larkspur Baby", 41000, "41,000", "refund", "china", "nestwell", 2, "2026-02")
    assert corpus.ledger_row(RECORDS[1])["incidents"] is None        # 'None reported.' gives no count of reports


def test_units_parser():
    assert corpus.parse_units("About 41,000 (in addition, about 2,300 were sold in Canada)") == (41000, "41,000")
    assert corpus.parse_units("About 1.2 million") == (1_200_000, None)
    assert corpus.parse_units("1,250") == (1250, "1,250")
    assert corpus.parse_units("") == (None, None)


def test_other_parsers():
    assert corpus.parse_incidents("The firm has received one report of a fire.") == 1
    assert corpus.parse_incidents("The firm has received 11 reports of the tray releasing, including 3 reports") == 11
    assert corpus.parse_incidents("None reported.") is None
    assert corpus.parse_retailer("Sold exclusively at Target stores nationwide from May 2024") == "target"
    assert corpus.parse_retailer("Online at Amazon.com from January 2025 through April 2026 for about $10.") == "amazon"
    assert corpus.parse_retailer("Halvorsen Home stores nationwide from 2023") == "halvorsen home"
    assert corpus.parse_retailer("Walmart, Target and other stores nationwide from 2024") is None
    assert corpus.parse_retailer("Sold at The Corner Depot stores from 2020") == "corner depot"
    assert corpus.parse_title("A and B Recall Toy Sets Due to Choking Hazard")["brand"] == "A and B"
    assert corpus.hazard_words("Tip-Over and Entrapment Hazards") == ["entrapment", "tip-over"]
    t = corpus.parse_title("Acme Recalls Hoodies Due to Strangulation Hazard; Sold Exclusively at Amazon")
    assert (t["brand"], t["product"], t["hazard"]) == ("Acme", "Hoodies", "Strangulation Hazard")
    assert corpus.parse_title("Children's Hoodies Recalled Due to Strangulation Hazard")["brand"] is None
    assert corpus.parse_incidents("CPSC and the firm are aware of 39 incidents of the seat detaching") == 39


def test_fields_without_one_value_are_none():
    r = copy.deepcopy(RECORDS[2])
    r["RemedyOptions"] = [{"Option": "Refund"}, {"Option": "Replace"}]
    r["ManufacturerCountries"] = [{"Country": "China"}, {"Country": "Vietnam"}]
    r["Products"].append(dict(r["Products"][0], NumberOfUnits="About 500"))
    row = corpus.ledger_row(r)
    assert row["remedy"] is None and row["country"] is None and row["units"] is None
    r["ManufacturerCountries"] = [{"Country": "USA"}]
    assert corpus.ledger_row(r)["country"] == "united states"


def test_clean_and_render_quirks():
    assert corpus.clean("a b\r\nc  d &amp; e ") == "a b c d & e"
    r = copy.deepcopy(RECORDS[0])
    r["Description"] = "Line one.\r\nLine two."
    r["Injuries"] = []
    text = corpus.render(r)
    assert "Product: Line one. Line two." in text and "Incidents:" not in text
    assert all(":" in line for line in text.split("\n")[2:])         # every field line is one labelled line


def test_build_drops_malformed_and_keeps_latest_duplicate():
    recs = data.synthetic(50, 5)
    dup = copy.deepcopy(recs[3])
    dup["LastPublishDate"] = "2099-01-01T00:00:00"
    dup["Title"] = dup["Title"] + " (revised)"
    rows, led, counts = corpus.build(recs + [dup, {"Title": "broken"}], dict(source="synthetic"))
    assert counts["malformed"] == 1 and counts["duplicate_ids"] == 1 and counts["n_corpus"] == 50
    assert led[dup["RecallNumber"]]["title"].endswith("(revised)")
    assert all(r["provenance"]["trusted"] for r in rows)
    _, _, _ = corpus.build(recs, dict(source="unknown"))
    rows2, _, _ = corpus.build(recs, dict(source="saferproducts-incident-reports"))
    assert not any(r["provenance"]["trusted"] for r in rows2)       # only named sources are trusted (step 41)
