"""Build week02_data.xlsx. Run from the week02 folder: python _build/make_data.py"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

URL = "https://sites.google.com/view/agoyal145"


def rates_sheet(first, path="_build/raw/goyal_monthly.csv"):
    """Long-term government yield and Treasury bill rate in percent per year."""
    raw = pd.read_csv(path)
    raw = raw[raw["yyyymm"] >= first]
    month = pd.to_datetime(raw["yyyymm"].astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    return pd.DataFrame({"month": month.values,
                         "long": (100 * raw["lty"]).round(4).values,
                         "short": (100 * raw["tbl"]).round(4).values})


problem, case = rates_sheet(197001), rates_sheet(195201)
variables = [(s, v, d, u) for s in ("P3_ecm", "Case") for v, d, u in (
    ("month", "End of month", "date"),
    ("long", "Yield on long-term US government bonds", "% per year"),
    ("short", "Treasury bill rate", "% per year"))]
write_workbook("week02_data.xlsx", sheets={"P3_ecm": problem, "Case": case}, readme={
    "title": "Week 2 data: vector error-correction models",
    "source": ("Real data. Amit Goyal, data on equity premium predictors, updated to 2025, monthly file, "
               f"series lty and tbl, {URL}, retrieved 21 December 2026."),
    "notes": ("P3_ecm: January 1970 to December 2025, 672 months, used in Problems 3 and 4; the same series as "
              "sheet P3_adf of Week 1. Case: January 1952 to December 2025, 888 months."),
    "variables": variables})
print(problem.shape, case.shape, "missing:", int(problem.isna().sum().sum() + case.isna().sum().sum()))
