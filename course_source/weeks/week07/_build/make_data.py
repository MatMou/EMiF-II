"""Build week07_data.xlsx. Run from the week07 folder: python _build/make_data.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bekk import fit, robust_cov
from excel_tools import write_workbook

raw = pd.read_csv("_build/raw/french_daily_industries.csv", index_col="date")
raw.index = pd.to_datetime(raw.index.astype(str))
case = (raw[["banks", "insur", "cnstr", "oil", "mkt"]] / 100).round(6)
cov = (raw.loc["2015":, ["banks", "util"]] / 100).round(6)

names = ("c11", "c21", "c22", "a11", "a12", "a21", "a22", "b11", "b12", "b21", "b22")
rows = []
for other in ("insur", "cnstr", "oil"):
    e = 100 * case.loc["1991":, ["banks", other]].values; e = e - e.mean(0)
    p, _ = fit(e); se = np.sqrt(np.diag(robust_cov(p, e)))
    rows += [(f"banks-{other}", n, round(v, 5), round(s, 5)) for n, v, s in zip(names, p, se)]
news = pd.DataFrame(rows, columns=["pair", "param", "value", "se"])
write_workbook("week07_data.xlsx", sheets={"P3_cov": cov.rename_axis("date").reset_index(), "P4_news": news, "Case": case.rename_axis("date").reset_index()}, readme={
    "title": "Week 7 data: multivariate volatility I, VECH and BEKK",
    "source": ("Real data. Kenneth R. French Data Library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html, files "
               "'49 Industry Portfolios (Daily)' (value-weighted) and 'Fama/French 3 Factors (Daily)', retrieved 22 December 2026."),
    "notes": ("P3_cov: January 2015 to October 2026. Case: January 1990 to October 2026. P4_news contains ESTIMATES, not observations: bivariate BEKK(1,1) models "
              "for daily returns in percent, January 1991 to October 2026, asset 1 = banks, asset 2 = the other industry. C is lower triangular, "
              "H(t) = CC' + A'e(t-1)e(t-1)'A + B'H(t-1)B, robust standard errors."),
    "variables": [("P3_cov", "date", "Trading day", "date"), ("P3_cov", "banks", "Return of the banking industry (Banks)", "decimal"), ("P3_cov", "util", "Return of the utilities industry (Util)", "decimal"),
                  ("P4_news", "pair", "Industry pair", "text"), ("P4_news", "param", "Parameter: elements of C, A and B", "text"), ("P4_news", "value", "Estimate", "estimated"), ("P4_news", "se", "Robust standard error", "estimated"),
                  ("Case", "date", "Trading day", "date"), ("Case", "banks", "Return of the banking industry (Banks)", "decimal"), ("Case", "insur", "Return of the insurance industry (Insur)", "decimal"),
                  ("Case", "cnstr", "Return of the construction industry (Cnstr)", "decimal"), ("Case", "oil", "Return of the oil and gas industry (Oil)", "decimal"), ("Case", "mkt", "Return of the US stock market", "decimal")]})
print(cov.shape, news.shape, case.shape, "missing:", int(case.isna().sum().sum()))
