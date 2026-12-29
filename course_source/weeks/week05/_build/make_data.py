"""Build week05_data.xlsx. Run from the week05 folder: python _build/make_data.py"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html"


def excess(name, first, path="_build/raw/french_monthly.csv"):
    """Monthly excess returns in decimals, from the month `first` (yyyymm)."""
    raw = pd.read_csv(path)
    raw = raw[raw["yyyymm"] >= first]
    return pd.DataFrame({"month": (pd.to_datetime(raw["yyyymm"].astype(str), format="%Y%m") + pd.offsets.MonthEnd(0)).values,
                         "mkt_rf": (raw["mkt_rf"] / 100).round(6).values, name: ((raw[name] - raw["rf"]) / 100).round(6).values})


problem, case = excess("softw", 199001), excess("banks", 196307)
write_workbook("week05_data.xlsx", sheets={"P3_tvp": problem, "Case": case}, readme={
    "title": "Week 5 data: time-varying parameter models, univariate",
    "source": (f"Real data. Kenneth R. French Data Library, {URL}, files '49 Industry Portfolios' (value-weighted "
               "monthly returns) and 'Fama/French 3 Factors' (monthly), retrieved 22 December 2026."),
    "notes": ("P3_tvp: January 1990 to October 2026, 442 months, used in Problems 3, 4 and 5. Case: July 1963 to October 2026, "
              "760 months, the same series as in Week 3. All returns are in excess of the one-month Treasury bill rate."),
    "variables": [("P3_tvp", "month", "End of month", "date"),
                  ("P3_tvp", "mkt_rf", "Excess return of the US stock market", "decimal"),
                  ("P3_tvp", "softw", "Excess return of the software industry (Softw)", "decimal"),
                  ("Case", "month", "End of month", "date"),
                  ("Case", "mkt_rf", "Excess return of the US stock market", "decimal"),
                  ("Case", "banks", "Excess return of the banking industry (Banks)", "decimal")]})
print(problem.shape, case.shape, "missing:", int(problem.isna().sum().sum() + case.isna().sum().sum()))
