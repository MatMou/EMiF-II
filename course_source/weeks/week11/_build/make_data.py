"""Build week11_data.xlsx. Run from the week11 folder: python _build/make_data.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from connect import NAMES, gfevd, tvp_var
from excel_tools import write_workbook

LONG = {"Banks": "Banking", "Insur": "Insurance", "RlEst": "Real estate", "Fin": "Trading and investment firms", "Cnstr": "Construction",
        "Oil": "Petroleum and natural gas", "Util": "Utilities", "Softw": "Computer software"}
raw = pd.read_csv("_build/raw/french_daily_8.csv", index_col="date"); raw.index = pd.to_datetime(raw.index.astype(str))
case = np.log(5 * (raw[["mkt", *NAMES]] ** 2).resample("W-FRI").mean()).round(6)
assert case.notna().all().all() and np.isfinite(case.values).all()

DATES = ["2006-12-29", "2007-12-28", "2008-12-26", "2018-12-28", "2020-06-26", "2023-12-29"]
B, S, _ = tvp_var(case[NAMES].values, 0.99, 0.99, 0.1); weeks = case.index[157:]
rows = []
for d in DATES:
    i = weeks.get_loc(pd.Timestamp(d)); th = gfevd([B[i][:, 1:]], S[i], 10)
    rows += [(pd.Timestamp(d), a, b, round(th[r, c], 6)) for r, a in enumerate(NAMES) for c, b in enumerate(NAMES)]
net = pd.DataFrame(rows, columns=["date", "to", "from", "theta"])

g = raw.loc["2007":"2009"]; m, X = g["mkt"], g[NAMES]; t = m <= m.quantile(0.05)
from scipy.optimize import linprog


def slope(y, x, p=0.05):
    Z = np.column_stack([np.ones(len(y)), x])
    return -linprog(-y, A_eq=Z.T, b_eq=(1 - p) * Z.sum(0), bounds=(0, 1), method="highs").eqlin.marginals[1]


w10 = pd.DataFrame({"industry": NAMES, "mes": (-X[t].mean()).round(4).values,
                    "dcovar": [round(-slope(m.values, X[k].values) * (X[k].quantile(0.05) - X[k].median()), 4) for k in NAMES]})
write_workbook("week11_data.xlsx", sheets={"P3_net": net, "Case": case.rename_axis("week").reset_index(), "Week10": w10}, readme={
    "title": "Week 11 data: connectedness and networks",
    "source": ("Computed from real data. Daily returns: Kenneth R. French Data Library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html, "
               "files 'Fama/French 3 Factors (Daily)' and '49 Industry Portfolios (Daily)' (value-weighted), retrieved 22 December 2026."),
    "notes": ("Case: log weekly realised variance, ln(5 x average squared daily return in percent), weeks ending on Friday, January 1990 to October 2026. "
              "P3_net: estimates, not observations. Normalised generalised variance decompositions (horizon ten weeks) of the TVP-VAR of the study case at six dates; "
              "each row of a table sums to one. Week10: MES and Delta CoVaR at 5%, 2007 to 2009, computed as in Week 10 with the market as the system."),
    "variables": [("P3_net", "date", "Friday of the week of the estimate", "date"), ("P3_net", "to", "Receiving industry (row i of the table)", "abbreviation"),
                  ("P3_net", "from", "Transmitting industry (column j of the table)", "abbreviation"), ("P3_net", "theta", "Share of the forecast error variance of 'to' associated with shocks to 'from'", "share"),
                  ("Case", "week", "Friday of the week", "date"), ("Case", "mkt", "US stock market: log realised variance", "log of percent squared"),
                  *[("Case", k, f"{v}: log realised variance", "log of percent squared") for k, v in LONG.items()],
                  ("Week10", "industry", "Industry", "abbreviation"), ("Week10", "mes", "Marginal expected shortfall at 5%, 2007 to 2009", "percent"), ("Week10", "dcovar", "Delta CoVaR at 5%, 2007 to 2009", "percent")]})
print(case.shape, net.shape); print(w10.to_string())
