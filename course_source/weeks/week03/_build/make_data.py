"""Build week03_data.xlsx. Run from the week03 folder: python _build/make_data.py"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html"


def excess(names, first, path="_build/raw/french_monthly.csv"):
    """Monthly excess returns in decimals, from the month `first` (yyyymm)."""
    raw = pd.read_csv(path)
    raw = raw[raw["yyyymm"] >= first]
    out = pd.DataFrame({"month": (pd.to_datetime(raw["yyyymm"].astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)).values,
                        "mkt_rf": (raw["mkt_rf"] / 100).round(6).values})
    for name in names:
        out[name] = ((raw[name] - raw["rf"]) / 100).round(6).values
    return out


problem, case = excess(["util", "softw"], 199001), excess(["banks"], 196307)
write_workbook("week03_data.xlsx", sheets={"P3_beta": problem, "Case": case}, readme={
    "title": "Week 3 data: parameter instability and structural breaks",
    "source": (f"Real data. Kenneth R. French Data Library, {URL}, files '49 Industry Portfolios' (value-weighted "
               "monthly returns) and 'Fama/French 3 Factors' (monthly), retrieved 22 December 2026."),
    "notes": ("P3_beta: January 1990 to October 2026, 442 months, used in Problems 3 and 4. Case: July 1963 to "
              "October 2026, 760 months. All returns are in excess of the one-month Treasury bill rate."),
    "variables": [("P3_beta", "month", "End of month", "date"),
                  ("P3_beta", "mkt_rf", "Excess return of the US stock market", "decimal"),
                  ("P3_beta", "util", "Excess return of the utilities industry (Util)", "decimal"),
                  ("P3_beta", "softw", "Excess return of the software industry (Softw)", "decimal"),
                  ("Case", "month", "End of month", "date"),
                  ("Case", "mkt_rf", "Excess return of the US stock market", "decimal"),
                  ("Case", "banks", "Excess return of the banking industry (Banks)", "decimal")]})
print(problem.shape, case.shape, "missing:", int(problem.isna().sum().sum() + case.isna().sum().sum()))
