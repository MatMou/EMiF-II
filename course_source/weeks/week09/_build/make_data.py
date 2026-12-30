"""Build week09_data.xlsx. Run from the week09 folder: python _build/make_data.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

raw = pd.read_csv("_build/raw/french_daily_tail.csv", index_col="date")
raw.index = pd.to_datetime(raw.index.astype(str))
case = (raw[["mkt"]] / 100).round(6)
var = (raw.loc["2017":, ["banks"]] / 100).round(6)

b = raw.loc["2014-12-01":, "banks"]
weekly = pd.DataFrame({"banks": np.expm1(np.log1p(b / 100).resample("W-FRI").sum()), "vol": np.sqrt(252 * (b ** 2).resample("W-FRI").mean()) / 100})
weekly["vol_lag"] = weekly["vol"].shift(1)
qr = weekly.loc["2015-01-09":"2026-10-30", ["banks", "vol_lag"]].round(6)
sheet = lambda d, n: d.rename_axis(n).reset_index()
write_workbook("week09_data.xlsx", sheets={"P3_var": sheet(var, "date"), "P4_qr": sheet(qr, "week"), "Case": sheet(case, "date")}, readme={
    "title": "Week 9 data: tail risk",
    "source": ("Real data. Kenneth R. French Data Library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html, files "
               "'Fama/French 3 Factors (Daily)' and '49 Industry Portfolios (Daily)' (value-weighted), retrieved 22 December 2026."),
    "notes": ("P3_var: January 2017 to October 2026. P4_qr: weeks ending on Friday, January 2015 to October 2026, computed from daily returns. "
              "Case: January 1988 to October 2026."),
    "variables": [("P3_var", "date", "Trading day", "date"), ("P3_var", "banks", "Return of the US banking industry (Banks)", "decimal"),
                  ("P4_qr", "week", "Friday of the week", "date"), ("P4_qr", "banks", "Weekly return of the US banking industry", "decimal"),
                  ("P4_qr", "vol_lag", "Realised volatility of the previous week: square root of 252 x average squared daily return", "decimal per year"),
                  ("Case", "date", "Trading day", "date"), ("Case", "mkt", "Return of the US stock market", "decimal")]})
print(var.shape, qr.shape, case.shape, "missing:", int(qr.isna().sum().sum()), qr.min().to_dict())
