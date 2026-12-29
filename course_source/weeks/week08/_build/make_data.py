"""Build week08_data.xlsx. Run from the week08 folder: python _build/make_data.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dcc import dbekk_path, dcc_path, fit_dbekk, fit_dcc, fit_garch, garch_path, moments
from excel_tools import write_workbook

read = lambda f: (lambda d: d.set_index(pd.to_datetime(d.pop("date").astype(str))))(pd.read_csv(f"_build/raw/{f}.csv"))
mkt, y10 = read("market_daily")["mkt"], read("treasury_10y_daily")["y10"]
days = mkt.index.intersection(y10.index)                       # days on which both markets have a price


def bond_return(y0, y1, d):
    """Return of a 10-year par bond (coupon y0, paid twice a year) after d calendar days, revalued at the yield y1. Yields in % per year."""
    k = np.arange(1, 21)
    price = (y0 / 200 / (1 + y1 / 200) ** k).sum() + (1 + y1 / 200) ** -20
    return price - 1 + y0 / 100 * d / 365


y = y10.loc[days].values; gap = np.diff(days.values).astype("timedelta64[D]").astype(float)
case = pd.DataFrame({"mkt": np.expm1(np.log1p(mkt / 100).cumsum().loc[days].diff()), "bond": [np.nan] + [bond_return(*v) for v in zip(y[:-1], y[1:], gap)]}, index=days).dropna().round(6)
D = 100 * case

# standardised residuals from GARCH(1,1) models for the whole sample
e = (D - D.mean()).values
z = np.column_stack([e[:, i] / np.sqrt(garch_path(*fit_garch(e[:, i]), e[:, i], e[:, i].var())) for i in (0, 1)])
P3 = pd.DataFrame(z.round(5), days[1:], columns=["z_s", "z_b"]).loc["2019":]

# covariance forecasts from January 2008 with parameters estimated up to December 2007
n = (D.index <= "2007-12-31").sum(); mu = D.iloc[:n].mean(); e = (D - mu).values
G = [fit_garch(e[:n, i]) for i in (0, 1)]; h = np.column_stack([garch_path(*G[i], e[:, i], e[:n, i].var()) for i in (0, 1)]); z = e / np.sqrt(h)
r_ccc = np.corrcoef(z[:n].T)[0, 1]; p, _ = fit_dcc(z[:n]); r_dcc = dcc_path(*p, 0.0, z, *moments(z[:n])); pb, h0 = fit_dbekk(e[:n]); B = dbekk_path(pb, e, h0)
s = np.sqrt(h[:, 0] * h[:, 1])
P4 = pd.DataFrame({"mkt": case["mkt"].values, "bond": case["bond"].values, "ss_garch": h[:, 0] / 1e4, "bb_garch": h[:, 1] / 1e4, "sb_ccc": r_ccc * s / 1e4, "sb_dcc": r_dcc * s / 1e4,
                   "ss_bekk": B[:, 0] / 1e4, "bb_bekk": B[:, 2] / 1e4, "sb_bekk": B[:, 1] / 1e4}, index=case.index).iloc[n:]
P4 = pd.concat([P4.iloc[:, :2], (P4.iloc[:, 2:] * 1e4).round(6)], axis=1)
sheet = lambda d: d.rename_axis("date").reset_index()
write_workbook("week08_data.xlsx", sheets={"P3_dcc": sheet(P3), "P4_hedge": sheet(P4), "Case": sheet(case)}, readme={
    "title": "Week 8 data: multivariate volatility II, CCC and DCC",
    "source": ("Real data. Market return: Kenneth R. French Data Library, 'Fama/French 3 Factors (Daily)', https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html. "
               "Bond return: computed from the 10-year daily par yield of the US Treasury, https://home.treasury.gov/resource-center/data-chart-center/interest-rates. Retrieved 22 December 2026."),
    "notes": ("Case: 3 January 1990 to 30 October 2026, days on which both markets have a price. The bond return is that of a 10-year bond bought at par on the previous day and revalued at the new "
              "yield, plus accrued interest. P3_dcc and P4_hedge contain ESTIMATES. P3_dcc: returns divided by GARCH(1,1) volatilities estimated on the whole sample. P4_hedge: "
              "covariance forecasts for each day from data up to the previous day, parameters estimated up to December 2007."),
    "variables": [("Case", "date", "Trading day", "date"), ("Case", "mkt", "Return of the US stock market", "decimal"), ("Case", "bond", "Return of a 10-year Treasury par bond", "decimal"),
                  ("P3_dcc", "date", "Trading day, from January 2019", "date"), ("P3_dcc", "z_s", "Standardised residual of stocks", "unit variance"), ("P3_dcc", "z_b", "Standardised residual of bonds", "unit variance"),
                  ("P4_hedge", "date", "Trading day, from January 2008", "date"), ("P4_hedge", "mkt", "Return of the US stock market", "decimal"), ("P4_hedge", "bond", "Return of a 10-year Treasury par bond", "decimal"),
                  ("P4_hedge", "ss_garch", "Variance of stocks, GARCH(1,1) (used by CCC and DCC)", "% squared"), ("P4_hedge", "bb_garch", "Variance of bonds, GARCH(1,1) (used by CCC and DCC)", "% squared"),
                  ("P4_hedge", "sb_ccc", "Covariance, CCC", "% squared"), ("P4_hedge", "sb_dcc", "Covariance, DCC", "% squared"),
                  ("P4_hedge", "ss_bekk", "Variance of stocks, diagonal BEKK", "% squared"), ("P4_hedge", "bb_bekk", "Variance of bonds, diagonal BEKK", "% squared"), ("P4_hedge", "sb_bekk", "Covariance, diagonal BEKK", "% squared")]})
print(P3.shape, P4.shape, case.shape, "missing:", int(P4.isna().sum().sum()), "| CCC", r_ccc.round(3), "DCC", p.round(4), "BEKK", pb.round(3))
