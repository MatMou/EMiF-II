"""Build week04_data.xlsx. Run from the week04 folder: python _build/make_data.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html"
daily = pd.read_csv("_build/raw/french_daily.csv", index_col="date")
daily.index = pd.to_datetime(daily.index.astype(str))


def realised(r):
    """Annualised realised volatility in percent and number of trading days, by month."""
    g = (r ** 2).groupby(r.index.to_period("M"))
    return np.sqrt(252 * g.mean()), g.size()


rv_u, _ = realised(daily.loc["2000":, "util"])
rv_m, days = realised(daily["mkt"])
month = lambda s: s.index.to_timestamp("M").normalize()
problem = pd.DataFrame({"month": month(rv_u), "lrv_util": np.log(rv_u).round(6).values})
case = pd.DataFrame({"month": month(rv_m), "days": days.values, "rv": rv_m.round(4).values, "lrv": np.log(rv_m).round(6).values})
write_workbook("week04_data.xlsx", sheets={"P3_level": problem, "Case": case}, readme={
    "title": "Week 4 data: state-space models and the Kalman filter",
    "source": (f"Real data. Computed from daily returns of the Kenneth R. French Data Library, {URL}, files "
               "'Fama/French 3 Factors (Daily)' and '49 Industry Portfolios (Daily)' (value-weighted), retrieved 22 December 2026."),
    "notes": ("Realised volatility of a month is sqrt(252 x average squared daily return), in percent per year. P3_level: utilities, "
              "January 2000 to October 2026, 322 months, used in Problems 3 and 4. Case: market, January 1990 to October 2026, 442 months."),
    "variables": [("P3_level", "month", "End of month", "date"),
                  ("P3_level", "lrv_util", "Natural logarithm of the realised volatility of the utilities industry", "log of % per year"),
                  ("Case", "month", "End of month", "date"),
                  ("Case", "days", "Number of trading days in the month", "days"),
                  ("Case", "rv", "Realised volatility of the US stock market", "% per year"),
                  ("Case", "lrv", "Natural logarithm of rv", "log of % per year")]})
print(problem.shape, case.shape, "missing:", int(problem.isna().sum().sum() + case.isna().sum().sum()))
