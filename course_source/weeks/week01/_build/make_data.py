"""Build week01_data.xlsx. Run from the week01 folder: python _build/make_data.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

URL = "https://sites.google.com/view/agoyal145"


def case_sheet(path="_build/raw/goyal_annual.csv"):
    """Log index level and log twelve-month dividends, year end."""
    raw = pd.read_csv(path)
    return pd.DataFrame({"year": raw["yyyy"].astype(int),
                         "p": np.log(raw["Index"]), "d": np.log(raw["D12"])})


def rates_sheet(path="_build/raw/goyal_monthly.csv", first=197001):
    """Long-term government yield and Treasury bill rate in percent per year."""
    raw = pd.read_csv(path)
    raw = raw[raw["yyyymm"] >= first]
    month = pd.to_datetime(raw["yyyymm"].astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)
    return pd.DataFrame({"month": month.values,
                         "long": (100 * raw["lty"]).round(4).values,
                         "short": (100 * raw["tbl"]).round(4).values})


rates, case = rates_sheet(), case_sheet()
write_workbook(
    "week01_data.xlsx",
    sheets={"P3_adf": rates, "Case": case},
    readme={
        "title": "Week 1 data: unit roots and cointegration",
        "source": ("Real data. Amit Goyal, data on equity premium predictors, updated to 2025, "
                   f"{URL}, retrieved 21 December 2026. P3_adf uses the series lty and tbl "
                   "(monthly file); Case uses Index and D12 (annual file)."),
        "notes": ("P3_adf: January 1970 to December 2025, 672 months. Case: 1871 to 2025, 155 years; "
                  "the index is the S&P composite and its predecessors, the dividends are the sum "
                  "over twelve months, both in nominal dollars."),
        "variables": [
            ("P3_adf", "month", "End of month", "date"),
            ("P3_adf", "long", "Yield on long-term US government bonds", "% per year"),
            ("P3_adf", "short", "Treasury bill rate", "% per year"),
            ("Case", "year", "Calendar year", "year"),
            ("Case", "p", "Natural log of the index level at year end", "log of index points"),
            ("Case", "d", "Natural log of dividends over the last twelve months", "log of index points"),
        ]})
print(rates.shape, case.shape, "missing:", int(rates.isna().sum().sum() + case.isna().sum().sum()))
