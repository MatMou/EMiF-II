"""Build week06_data.xlsx. Run from the week06 folder: python _build/make_data.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook
from tvpvar import TRAIN, tvp_var

read = lambda f: (lambda d: d.set_index(pd.to_datetime(d.pop("date").astype(str))))(pd.read_csv(f"_build/raw/{f}.csv"))
y10, mkt = read("treasury_10y_daily")["y10"], read("market_daily")["mkt"]
case = pd.DataFrame({"dy10": (100 * y10.resample("W-FRI").last().ffill().diff()).round(1), "ret": (100 * np.log1p(mkt / 100)).resample("W-FRI").sum().round(4)}).dropna()
case = case.loc["1990-01-12":"2026-10-30"]
Y = case[["dy10", "ret"]].values
weeks = case.index[1 + TRAIN:]

f = tvp_var(Y, 0.99, 0.97)
irf = pd.DataFrame({"week": weeks, "a11": f["A"][:, 0, 0], "a12": f["A"][:, 0, 1], "a21": f["A"][:, 1, 0], "a22": f["A"][:, 1, 1],
                    "s11": f["S"][:, 0, 0], "s12": f["S"][:, 0, 1], "s22": f["S"][:, 1, 1]})
irf = irf.groupby(irf["week"].dt.to_period("Q")).last().reset_index(drop=True)
irf.iloc[:, 1:] = irf.iloc[:, 1:].round(5)
tune = pd.DataFrame({"week": weeks})
for lam in (0.97, 0.99, 1.00):
    for kap in (0.94, 0.97, 0.99):
        tune[f"L{100 * lam:.0f}_K{100 * kap:.0f}"] = tvp_var(Y, lam, kap)["ll"].round(5)
case = case.rename_axis("week").reset_index()
write_workbook("week06_data.xlsx", sheets={"P3_irf": irf, "P4_tune": tune, "Case": case}, readme={
    "title": "Week 6 data: time-varying parameter models, multivariate",
    "source": ("Real data. US Treasury, daily par yield curve rates (10 years), https://home.treasury.gov/resource-center/data-chart-center/interest-rates; "
               "Kenneth R. French Data Library, 'Fama/French 3 Factors (Daily)', https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html. "
               "Weekly values computed from daily data; retrieved 22 December 2026."),
    "notes": ("Case: weeks ending on Friday, 12 January 1990 to 30 October 2026. P3_irf and P4_tune are ESTIMATES from the model of the study case, a "
              "TVP-VAR(1) with forgetting factors that starts from OLS on the first 156 weeks. P3_irf: parameters with lambda = 0.99 and kappa = 0.97 in the last "
              "week of each quarter. P4_tune: log predictive likelihood of each week for nine pairs; column L99_K97 means lambda = 0.99, kappa = 0.97."),
    "variables": [("Case", "week", "Friday of the week", "date"),
                  ("Case", "dy10", "Change of the 10-year Treasury par yield during the week", "basis points"),
                  ("Case", "ret", "Log return of the US stock market during the week", "%"),
                  ("P3_irf", "week", "Last week of the quarter", "date"),
                  ("P3_irf", "a11", "Coefficient of the lagged yield change in the yield equation", "bp per bp"),
                  ("P3_irf", "a12", "Coefficient of the lagged return in the yield equation", "bp per %"),
                  ("P3_irf", "a21", "Coefficient of the lagged yield change in the return equation", "% per bp"),
                  ("P3_irf", "a22", "Coefficient of the lagged return in the return equation", "% per %"),
                  ("P3_irf", "s11", "Variance of the error of the yield equation", "bp squared"),
                  ("P3_irf", "s12", "Covariance of the two errors", "bp x %"),
                  ("P3_irf", "s22", "Variance of the error of the return equation", "% squared"),
                  ("P4_tune", "week", "Friday of the week", "date"),
                  *[("P4_tune", c, f"Log predictive likelihood, lambda = {int(c[1:].split('_')[0]) / 100:.2f}, kappa = {int(c[-2:]) / 100:.2f}", "log density") for c in tune.columns[1:]]]})
print(case.shape, irf.shape, tune.shape, "missing:", int(case.isna().sum().sum())); print(tune.drop(columns="week").sum().round(1)); print(irf.iloc[::12, 1:].round(3))
