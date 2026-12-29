# %% [markdown]
# # Do stock prices and dividends share a trend?
#
# **Empirical Methods in Finance II. Week 1: Unit Roots and Cointegration**
#
# This notebook accompanies Chapter 5 of the lecture notes and produces every number, table and figure in it.
#
# An investment committee uses the dividend yield as a valuation anchor: when prices are high relative to dividends, it expects them to fall back. This is reasonable only if log prices $p_t$ and log dividends $d_t$ share a common trend, so that their difference $p_t-d_t$ is stationary. We test this for the US stock market from 1871 to 2025.
#
# The steps follow the notes: unit-root tests (Chapter 2), a comparison with unrelated random walks (Chapter 3), and tests of cointegration (Chapter 4).

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels
from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
from statsmodels.tsa.stattools import adfuller, coint, kpss

SEED = 20270102
print("numpy", np.__version__, "| pandas", pd.__version__, "| statsmodels", statsmodels.__version__)

NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A93A0"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})
numbers = {}   # every number quoted in the notes is stored here


def store(values):
    """Add results to `numbers`; a name may be used only once."""
    assert not set(values) & set(numbers), set(values) & set(numbers)
    numbers.update(values)

# %% [markdown]
# ## 1. Data (notes, Section 5.2)
#
# The sheet `Case` contains the log of the US stock index at the end of each year and the log of the dividends paid over the year. The data are real (Amit Goyal's file, updated to 2025) and in nominal dollars.

# %%
data = pd.read_excel("week01_data.xlsx", sheet_name="Case").set_index("year")
data["pd"] = data["p"] - data["d"]          # log price-dividend ratio
print(data.shape)
display(data.head(3)); display(data.describe().round(2))

# %% [markdown]
# The log price-dividend ratio is minus the log dividend yield. We draw it next to the two series.

# %%
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6))
ax[0].plot(data["p"], color=NAVY, lw=1.2, label="Log index $p_t$")
ax[0].plot(data["d"], color=AMBER, lw=1.2, label="Log dividends $d_t$")
ax[0].set_ylabel("Log points"); ax[0].legend(fontsize=7.5)
ax[1].plot(np.exp(data["pd"]), color=NAVY, lw=1.1)
ax[1].axhline(np.exp(data.loc[:1990, "pd"].mean()), color=AMBER, ls="--", lw=1.0, label="Mean 1871–1990")
ax[1].legend(fontsize=7.5, loc="upper left")
ax[1].set_ylabel("Price–dividend ratio")
for a in ax:
    a.set_xlabel("Year")
fig.tight_layout(); fig.savefig("figures/case_series.pdf"); plt.show()

ratio = np.exp(data["pd"])
store({
    "CaseT": f"{len(data)}", "CaseTEarly": f"{len(data.loc[:1990])}",
    "CasePdEarly": f"{np.exp(data.loc[:1990, 'pd'].mean()):.1f}",
    "CasePdLate": f"{np.exp(data.loc[1991:, 'pd'].mean()):.1f}",
    "CasePdLast": f"{ratio.iloc[-1]:.1f}", "CasePdMin": f"{ratio.min():.1f}", "CasePdMinYear": f"{ratio.idxmin()}",
    "CasePdMax": f"{ratio.max():.1f}", "CasePdMaxYear": f"{ratio.idxmax()}",
    "CasePdEarlyMax": f"{ratio.loc[:1990].max():.1f}", "CasePdEarlyMaxYear": f"{ratio.loc[:1990].idxmax()}",
    "CaseYieldLast": f"{100 / ratio.iloc[-1]:.1f}",
    "CaseGrowthP": f"{100 * data['p'].diff().mean():.1f}", "CaseGrowthD": f"{100 * data['d'].diff().mean():.1f}",
})

# %% [markdown]
# ## 2. Unit-root tests (notes, Section 5.3)
#
# The function `adf` estimates the augmented Dickey-Fuller regression of Chapter 2,
# $$\Delta y_t = c + \mu t + \vartheta y_{t-1} + \sum_{j=1}^{p}\zeta_j \Delta y_{t-j} + u_t ,$$
# and returns the $t$ statistic of $\hat\vartheta$. The trend is included for series that grow. The number of lags $p$ minimises the Akaike criterion over $p=0,\dots,8$, computed on a common sample. The function `kpss_stat` computes the KPSS statistic, whose null hypothesis is stationarity, with four Newey-West lags.

# %%
def ols(y, X):
    """OLS coefficients, standard errors and residual sum of squares."""
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    rss = e @ e
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * rss / (len(y) - X.shape[1]))
    return b, se, rss


def adf_design(y, p, trend, start=None):
    """Regressors of the ADF regression: lagged level first, then lags, constant, trend."""
    y = np.asarray(y, float)
    dy = np.diff(y)
    start = p if start is None else start
    rows = np.arange(start, len(dy))
    X = [y[rows]] + [dy[rows - j] for j in range(1, p + 1)]
    if trend in ("c", "ct"):
        X.append(np.ones(len(rows)))
    if trend == "ct":
        X.append(rows.astype(float))
    return dy[rows], np.column_stack(X)


def adf(y, trend="c", p=None, max_lag=8):
    """ADF test (notes, Chapter 2). Returns t statistic, p-value, lags, theta."""
    if p is None:
        aic = []
        for q in range(max_lag + 1):
            dy, X = adf_design(y, q, trend, start=max_lag)
            aic.append(len(dy) * np.log(ols(dy, X)[2] / len(dy)) + 2 * X.shape[1])
        p = int(np.argmin(aic))
    dy, X = adf_design(y, p, trend)
    b, se, _ = ols(dy, X)
    t = b[0] / se[0]
    return {"t": t, "pval": mackinnonp(t, regression=trend, N=1), "lags": p, "theta": b[0], "n": len(dy)}


def kpss_stat(y, trend="c", L=4):
    """KPSS statistic (notes, Chapter 2) with a Newey-West long-run variance."""
    y = np.asarray(y, float)
    T = len(y)
    Z = np.column_stack([np.ones(T)] + ([np.arange(T)] if trend == "ct" else []))
    e = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    lrv = e @ e / T + 2 * sum((1 - k / (L + 1)) * (e[k:] @ e[:-k]) / T for k in range(1, L + 1))
    return (np.cumsum(e) ** 2).sum() / (T ** 2 * lrv)


# Check our functions against statsmodels
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ref = adfuller(data["p"], regression="ct", maxlag=8, autolag="AIC")
    ref_k = kpss(data["pd"], regression="c", nlags=4)[0]
mine = adf(data["p"], "ct")
assert np.isclose(ref[0], mine["t"]) and ref[2] == mine["lags"] and np.isclose(ref_k, kpss_stat(data["pd"]))
print("ADF and KPSS functions agree with statsmodels")

# %% [markdown]
# We apply both tests to the levels, the changes and the log price-dividend ratio, for the full sample and for the years up to 1990.

# %%
def pfmt(p):
    """Format a p-value with three decimals."""
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


KPSS_CRIT = {"c": 0.463, "ct": 0.146}   # 5% critical values, Kwiatkowski et al. (1992)
data["dp"], data["dd"] = data["p"].diff(), data["d"].diff()
series = [("p", "$p_t$", "ct", "Price"), ("d", "$d_t$", "ct", "Div"), ("dp", r"$\Delta p_t$", "c", "DifPrice"),
          ("dd", r"$\Delta d_t$", "c", "DifDiv"), ("pd", "$p_t-d_t$", "c", "Ratio")]
samples = [("Full", 1871, 2025), ("Early", 1871, 1990)]

lines, results = [], {}
for key, label, trend, code in series:
    cells = [label, "Trend" if trend == "ct" else "Constant"]
    for name, first, last in samples:
        y = data.loc[first:last, key].dropna()
        a, k = adf(y, trend), kpss_stat(y, trend)
        results[code, name] = (a, k)
        crit = mackinnoncrit(1, trend, a["n"])[1]
        cells += [f"${a['t']:.2f}${'*' if a['t'] < crit else ''}", f"{a['lags']}", pfmt(a["pval"]),
                  f"{k:.2f}{'*' if k > KPSS_CRIT[trend] else ''}"]
        store({f"AdfT{code}{name}": f"{a['t']:.2f}", f"AdfPval{code}{name}": pfmt(a["pval"]),
                    f"AdfLags{code}{name}": f"{a['lags']}", f"Kpss{code}{name}": f"{k:.2f}"})
    lines.append(" & ".join(cells) + r" \\")
    print(cells)

with open("tables/case_unitroot.tex", "w") as f:
    f.write(r"""\begin{tabular}{@{}llcccccccc@{}}
\toprule
 & & \multicolumn{4}{c}{1871--2025} & \multicolumn{4}{c}{1871--1990} \\
\cmidrule(lr){3-6}\cmidrule(l){7-10}
Series & Terms & ADF & Lags & $p$-value & KPSS & ADF & Lags & $p$-value & KPSS \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# %% [markdown]
# The result for the ratio could depend on the lag length and on the year in which the sample ends. We therefore vary both. The half-life of a deviation follows from an AR(1) for the ratio, $h=\ln 0.5/\ln\hat\phi$.

# %%
for name, first, last in samples:
    y = data.loc[first:last, "pd"]
    one = adf(y, "c", p=1)
    phi = 1 + adf(y, "c", p=0)["theta"]
    store({f"AdfOne{name}": f"{one['t']:.2f}", f"AdfOneP{name}": f"{one['pval']:.3f}",
                f"Phi{name}": f"{phi:.2f}", f"Half{name}": f"{np.log(0.5) / np.log(phi):.1f}"})
    print(name, "one lag:", round(one["t"], 2), round(one["pval"], 3), "phi:", round(phi, 3))

ends = range(1930, 2026)
path = pd.DataFrame({"one": [adf(data.loc[:e, "pd"], "c", p=1)["pval"] for e in ends],
                     "aic": [adf(data.loc[:e, "pd"], "c")["pval"] for e in ends]}, index=ends)
fig, ax = plt.subplots(figsize=(5.4, 2.5))
ax.plot(path["one"], color=NAVY, lw=1.3, label="One lag")
ax.plot(path["aic"], color=AMBER, lw=1.1, label="Lags chosen by AIC")
ax.axhline(0.05, color=GREY, ls="--", lw=0.9, label="5% level")
ax.set_xlabel("Last year of the sample (first year: 1871)"); ax.set_ylabel("$p$-value of the ADF test"); ax.legend(fontsize=7.5)
fig.tight_layout(); fig.savefig("figures/case_expanding.pdf"); plt.show()
last_one = max(e for e in ends if path.loc[:e, "one"].max() < 0.05)
last_aic = max(e for e in ends if path.loc[:e, "aic"].iloc[-1] < 0.05)
store({"LastRejectOne": f"{last_one}", "LastRejectAic": f"{last_aic}"})
store({"MinPAfter": f"{path.loc[last_one + 1:, 'one'].min():.3f}"})
assert path.loc[last_one + 1:, "one"].min() > 0.05   # no rejection after this year
print("last end year with p < 5%: one lag", last_one, "| AIC", last_aic)
print(path.loc[[1950, 1970, 1980, 1990, 1995, 1996, 1998, 2000, 2010, 2025]].round(3))

# %% [markdown]
# ## 3. Could the relation be spurious? (notes, Section 5.4)
#
# A regression of $p_t$ on $d_t$ has a very high $R^2$, but Chapter 3 shows that unrelated trending series can produce one as well. We measure how often. We simulate 20,000 pairs of **independent** random walks with the drifts and volatilities of $\Delta p_t$ and $\Delta d_t$ and the same length as the data, and run the same regression on each pair. These data are simulated.

# %%
def level_regression(y, x):
    """OLS of y on a constant and x, by column: slope, t, R2, DW and residuals."""
    xc, yc = x - x.mean(0), y - y.mean(0)
    b = (xc * yc).sum(0) / (xc ** 2).sum(0)
    e = yc - b * xc
    rss = (e ** 2).sum(0)
    t = b / np.sqrt(rss / (len(y) - 2) / (xc ** 2).sum(0))
    return b, t, 1 - rss / (yc ** 2).sum(0), (np.diff(e, axis=0) ** 2).sum(0) / rss, e


def eg_tstat(e, p=1):
    """t statistic of theta in de = theta*e(-1) + lags, no constant (notes, Chapter 4)."""
    dy, X = adf_design(e, p, "n")
    b, se, _ = ols(dy, X)
    return b[0] / se[0]


rng = np.random.default_rng(SEED)
n_sim, T = 20000, len(data)
mu, sd = data[["dp", "dd"]].mean(), data[["dp", "dd"]].std()
walk_p = np.cumsum(mu["dp"] + sd["dp"] * rng.standard_normal((T, n_sim)), axis=0)
walk_d = np.cumsum(mu["dd"] + sd["dd"] * rng.standard_normal((T, n_sim)), axis=0)
b_s, t_s, r2_s, dw_s, e_s = level_regression(walk_p, walk_d)
eg_s = np.array([eg_tstat(e_s[:, i]) for i in range(n_sim)])

b, t, r2, dw, e = level_regression(data["p"].values, data["d"].values)
a_hat = data["p"].mean() - b * data["d"].mean()
eg = eg_tstat(e)
print(f"data: b={b:.3f}  t={t:.1f}  R2={r2:.3f}  DW={dw:.2f}  EG={eg:.2f}")
print(f"simulated: median R2={np.median(r2_s):.2f}, share above data={np.mean(r2_s > r2):.4f}, median |t|={np.median(abs(t_s)):.1f}")
print(f"5% quantile of simulated EG statistic={np.quantile(eg_s, .05):.2f}, share below data={np.mean(eg_s < eg):.4f}")
store({"SimN": "20{,}000", "SimRsqMedian": f"{np.median(r2_s):.2f}", "SimRsqHigh": f"{100 * np.mean(r2_s > 0.9):.0f}",
            "SimRsqAbove": f"{100 * np.mean(r2_s > r2):.1f}", "SimTMedian": f"{np.median(abs(t_s)):.0f}",
            "SimEgCrit": f"{np.quantile(eg_s, .05):.2f}", "SimEgBelow": f"{100 * np.mean(eg_s < eg):.1f}"})

# %% [markdown]
# ## 4. Cointegration (notes, Section 5.5)
#
# The Engle-Granger procedure estimates $p_t=\hat a+\hat b\,d_t+\hat e_t$ and tests the residuals for a unit root. We run it for both samples, with one lag and with the lag chosen by AIC, and for both choices of the dependent variable. We compare it with the test that imposes $b=1$, which is the test of the log price-dividend ratio in Section 2.

# %%
def engle_granger(y, x, p=1):
    """Engle-Granger test; p=None selects the lag by AIC (maximum 8)."""
    slope, _, r2_, dw_, res = level_regression(np.asarray(y, float), np.asarray(x, float))
    if p is None:
        aic = []
        for q in range(9):
            dy, X = adf_design(res, q, "n", start=8)
            aic.append(len(dy) * np.log(ols(dy, X)[2] / len(dy)) + 2 * X.shape[1])
        p = int(np.argmin(aic))
    stat = eg_tstat(res, p)
    return {"b": slope, "R2": r2_, "DW": dw_, "t": stat, "lags": p, "pval": mackinnonp(stat, regression="c", N=2)}


assert np.isclose(engle_granger(data["p"], data["d"])["t"], coint(data["p"], data["d"], maxlag=1, autolag=None)[0])
rows = []
for name, first, last in samples:
    s = data.loc[first:last]
    for label, y, x, code in (("$p_t$ on $d_t$", "p", "d", "PonD"), ("$d_t$ on $p_t$", "d", "p", "DonP")):
        one, aic = engle_granger(s[y], s[x], 1), engle_granger(s[y], s[x], None)
        rows.append(f"{first}--{last} & {label} & {one['b']:.2f} & {one['R2']:.2f} & {one['DW']:.2f} & "
                    f"${one['t']:.2f}$ & {pfmt(one['pval'])} & ${aic['t']:.2f}$ & {aic['lags']} & {pfmt(aic['pval'])} \\\\")
        store({f"Eg{code}{name}B": f"{one['b']:.2f}", f"Eg{code}{name}T": f"{one['t']:.2f}",
                    f"Eg{code}{name}P": pfmt(one['pval']), f"Eg{code}{name}AicT": f"{aic['t']:.2f}",
                    f"Eg{code}{name}AicP": pfmt(aic['pval']), f"Eg{code}{name}R": f"{one['R2']:.2f}",
                    f"Eg{code}{name}DW": f"{one['DW']:.2f}"})
        print(rows[-1])
with open("tables/case_eg.tex", "w") as f:
    f.write(r"""\begin{tabular}{@{}llcccccccc@{}}
\toprule
 & & & & & \multicolumn{2}{c}{One lag} & \multicolumn{3}{c}{Lags by AIC} \\
\cmidrule(lr){6-7}\cmidrule(l){8-10}
Sample & Regression & Slope & $R^2$ & $DW$ & $t$ & $p$-value & $t$ & Lags & $p$-value \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# %% [markdown]
# The estimated elasticity is above one in the full sample. We compare the residual of the estimated relation with the log price-dividend ratio, which is the residual when the elasticity is one.

# %%
fig, ax = plt.subplots(figsize=(5.4, 2.5))
ax.plot(data["pd"] - data["pd"].mean(), color=NAVY, lw=1.2, label=r"Imposed: $p_t-d_t$ minus its mean")
ax.plot(data.index, e, color=AMBER, lw=1.2, label=rf"Estimated: $p_t-\hat a-{b:.2f}\,d_t$")
ax.axhline(0, color=GREY, lw=0.8); ax.axvline(1990, color=GREY, lw=0.8, ls="--")
ax.set_xlabel("Year"); ax.set_ylabel("Deviation (log points)"); ax.legend(fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig("figures/case_residuals.pdf"); plt.show()

dev_one, dev_est = (data["pd"] - data["pd"].mean()).iloc[-1], e[-1]
store({"DevOne": f"{100 * (np.exp(dev_one) - 1):.0f}", "DevEst": f"{100 * (np.exp(dev_est) - 1):.0f}",
            "ElasticityImplied": f"{b * 100 * mu['dd']:.1f}", "RsqData": f"{r2:.2f}", "TData": f"{t:.0f}"})
print("2025 price above the long-run level: imposed", numbers["DevOne"], "% | estimated", numbers["DevEst"], "%")

# %% [markdown]
# ## 5. Numbers for the notes

# %%
def write_macros(values, path="numbers.tex"):
    """Write a dict {MacroName: formatted string} as LaTeX macros."""
    with open(path, "w") as f:
        for name, value in values.items():
            f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")


write_macros(numbers)
print(len(numbers), "macros written")
for k, v in numbers.items():
    print(f"{k:22s} {v}")

# %% [markdown]
# ## 6. Discussion
#
# 1. The sample was split at 1990 after looking at the data. How does this affect the $p$-value of the second subsample, and how does the figure with the expanding sample help?
# 2. Firms increasingly return cash through share repurchases. How would this change the relation between prices and dividends, and which variable would you use instead of $d_t$?
# 3. The estimated relation and the imposed one disagree about how expensive the market was in 2025. Which of the two would you defend in front of the committee?
#
# **Extension.** Change `first` in the list `samples` from 1871 to 1926 and rerun the notebook. Which conclusions survive?
