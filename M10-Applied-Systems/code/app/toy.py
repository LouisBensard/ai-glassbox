"""app/toy.py — the chapter's running example as data (chapter "The running example").

The six toy records are invented and public. They are written here in the
CPSC service's own schema, so every function that runs on real records runs on
them unchanged, and the tests can check each function against the chapter's
numbers: rendering (step 7), chunking (step 8), the index (step 9), BM25
(step 15) and the item generator (step 26).
"""
from __future__ import annotations


def _rec(num, date, title, desc, hazard, remedy, units, injuries, retailer, country):
    return {
        "RecallID": None, "RecallNumber": num, "RecallDate": f"{date}T00:00:00",
        "Title": title, "Description": desc, "URL": "", "ConsumerContact": "",
        "LastPublishDate": f"{date}T00:00:00",
        "Products": [{"Name": title.split(" Recalls ")[1].split(" Due to ")[0], "Description": "",
                      "Model": "", "Type": "", "CategoryID": "", "NumberOfUnits": units}],
        "Inconjunctions": [], "Images": [],
        "Injuries": [{"Name": injuries}],
        "Manufacturers": [], "Retailers": [{"Name": retailer, "CompanyID": ""}],
        "Importers": [], "Distributors": [],
        "ManufacturerCountries": [{"Country": country}], "ProductUPCs": [],
        "Hazards": [{"Name": hazard, "HazardType": "", "HazardTypeID": ""}],
        "Remedies": [], "RemedyOptions": [{"Option": remedy}],
    }


RECORDS = [
    _rec("T26-001", "2025-11-06", "Corvane Recalls Electric Kettles Due to Fire and Burn Hazards",
         "Corvane 1.7-litre electric kettles, model CK-17.",
         "The base of the kettle can overheat, posing fire and burn hazards.", "Refund", "About 18,500",
         "The firm has received 12 reports of the base overheating, including 2 minor burns.",
         "Halvorsen Home stores nationwide and online from March 2024 through September 2025 for about $35.",
         "China"),
    _rec("T26-002", "2026-01-15", "Brightmoor Recalls Children's Bicycle Helmets Due to Risk of Head Injury",
         "Brightmoor Junior children's bicycle helmets in sizes S and M.",
         "The helmets fail to comply with the federal impact standard for bicycle helmets, posing a risk of head injury.",
         "Replace", "About 7,200", "None reported.",
         "Trailhead Sports stores from May 2025 through December 2025 for about $30.", "Vietnam"),
    _rec("T26-003", "2026-02-12", "Larkspur Baby Recalls Cradle-Glide Rocking Sleepers Due to Suffocation Hazard",
         "Larkspur Baby Cradle-Glide infant rocking sleepers with an inclined seat.",
         "Infants can roll onto their side or stomach in the inclined seat, posing a suffocation hazard.",
         "Refund", "About 41,000 (in addition, about 2,300 were sold in Canada)",
         "The firm has received 2 reports of infants rolling to the side. No injuries have been reported.",
         "Nestwell stores nationwide and online from January 2024 through January 2026 for about $90.", "China"),
    _rec("T26-004", "2025-12-03", "Tessaly Recalls Ceramic Space Heaters Due to Fire Hazard",
         "Tessaly 1500-watt ceramic space heaters.",
         "The thermostat can fail, causing the heater to overheat, posing a fire hazard.", "Repair", "About 64,000",
         "The firm has received 9 reports of fires, including minor property damage.",
         "Halvorsen Home stores nationwide from September 2023 through October 2025 for about $45.", "China"),
    _rec("T26-005", "2026-03-19", "Pinewood Recalls Classic Porch Rocking Chairs Due to Fall Hazard",
         "Pinewood Classic porch rocking chairs.",
         "The rocker runners can crack, causing the chair to tip over, posing a fall hazard.", "Repair",
         "About 5,600", "The firm has received 4 reports of falls, including bruises.",
         "Garden Row stores from April 2025 through February 2026 for about $160.", "Indonesia"),
    _rec("T26-006", "2025-09-24", "Larkspur Baby Recalls Perch High Chairs Due to Fall Hazard",
         "Larkspur Baby Perch high chairs with a removable tray.",
         "The tray latch can release, allowing a child to fall from the chair, posing a fall hazard.", "Replace",
         "About 26,000",
         "The firm has received 11 reports of the tray releasing, including 3 reports of bumps and bruises.",
         "Nestwell stores nationwide and online from June 2024 through August 2025 for about $120.", "China"),
]

# The rendering the chapter prints for T26-003 (step 7), character for character.
T26_003_TEXT = """T26-003 | 12 Feb 2026
Larkspur Baby Recalls Cradle-Glide Rocking Sleepers Due to Suffocation Hazard
Product: Larkspur Baby Cradle-Glide infant rocking sleepers with an inclined seat.
Hazard: Infants can roll onto their side or stomach in the inclined seat, posing a suffocation hazard.
Remedy: Refund.
Units: About 41,000 (in addition, about 2,300 were sold in Canada).
Incidents: The firm has received 2 reports of infants rolling to the side. No injuries have been reported.
Sold at: Nestwell stores nationwide and online from January 2024 through January 2026 for about $90.
Manufactured in: China."""

Q = "How many Larkspur baby rockers were pulled from sale in the United States?"      # truth T26-003, 41,000
Q2 = "Roughly how many Larkspur baby seats with trays were affected?"                  # truth T26-006, 26,000
Q_COUNT = "How many of these recalls were for products made in China?"                 # truth 4 (step 28)
