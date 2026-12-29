# %% [markdown]
# # When do bonds hedge stocks?
#
# **Empirical Methods in Finance II. Week 8: Multivariate Volatility II: CCC and DCC**
#
# This notebook accompanies Chapter 5 of the lecture notes and produces every number, table and figure in it.
#
# A pension fund holds 60% stocks and 40% bonds because it assumes that bonds rise when stocks fall. We estimate the correlation of daily US stock and Treasury bond returns since 1990 and ask in which periods the assumption was correct, and whether the fund could have noticed a change in time.
#
# The steps follow the notes: CCC (Chapter 1), DCC (Chapter 2), estimation, asymmetry and tests (Chapter 3), and the comparison of models (Chapter 4).
#
# The recursions are compiled with `numba` (`pip install numba` if it is missing).

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numba
import numpy as np
import pandas as pd
import statsmodels.api as sm
from numba import njit
from scipy.optimize import minimize
from scipy.stats import chi2

print("numpy", np.__version__, "| pandas", pd.__version__, "| numba", numba.__version__)

NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A93A0"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})
numbers = {}   # every number quoted in the notes is stored here


def store(values):
    """Add results to `numbers`; a name may be used only once."""
    assert not set(values) & set(numbers), set(values) & set(numbers)
    numbers.update(values)


def write(path, text):
    with open(path, "w") as f:
        f.write(text)

# %% [markdown]
# ## 1. Data (notes, Section 5.2)
#
# The sheet `Case` contains daily returns of the US stock market and of a 10-year Treasury bond since January 1990 (real data, Kenneth R. French Data Library and US Treasury). The bond return is that of a bond bought at par on the previous day and revalued at the new yield. We work in percent.

# %%
data = 100 * pd.read_excel("week08_data.xlsx", sheet_name="Case", parse_dates=["date"]).set_index("date")
T = len(data)
print(data.shape, data.index[0].date(), data.index[-1].date()); display(data.describe().round(3))
year_ret = data.groupby(data.index.year).apply(lambda d: 100 * np.expm1(np.log1p(d / 100).sum()))
print("correlation, whole sample", data.corr().iloc[0, 1].round(3)); print(year_ret.loc[[2008, 2020, 2022]].round(1))
store({"CaseT": f"{T:,}", "VolS": f"{data['mkt'].std() * np.sqrt(252):.0f}", "VolB": f"{data['bond'].std() * np.sqrt(252):.1f}", "CorrAll": f"{data.corr().iloc[0, 1]:.2f}",
       **{f"{n}{k}": f"{year_ret.loc[y, c]:.0f}" for n, y in (("EightRet", 2008), ("TwoTwoRet", 2022)) for k, c in (("S", "mkt"), ("B", "bond"))}})

# %% [markdown]
# ## 2. Volatilities and the CCC model (notes, Section 5.3)
#
# Step 1 estimates a GARCH(1,1) model for each series (EMiF I, Week 8). The CCC model uses the sample correlation of the standardised residuals.

# %%
@njit
def garch_path(w, a, b, e, h0):
    h = np.empty(len(e)); h[0] = h0
    for t in range(1, len(e)):
        h[t] = w + a * e[t - 1] ** 2 + b * h[t - 1]
    return h


def garch_terms(p, e, h0):
    """Log-likelihood terms of a GARCH(1,1). p = (omega, alpha, beta)."""
    if min(p) < 0 or p[1] + p[2] >= 1:
        return np.full(len(e), -1e6)
    h = garch_path(*p, e, h0)
    return -0.5 * (np.log(2 * np.pi) + np.log(h) + e ** 2 / h)


def fit_garch(e):
    v = e.var()
    return minimize(lambda p: -garch_terms(p, e, v).mean(), [0.02 * v, 0.06, 0.92], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 5000, "maxfev": 5000}).x


e = (data - data.mean()).values
G = [fit_garch(e[:, i]) for i in (0, 1)]
h = np.column_stack([garch_path(*G[i], e[:, i], e[:, i].var()) for i in (0, 1)])
z = e / np.sqrt(h)
rho_ccc = np.corrcoef(z.T)[0, 1]
print("GARCH stocks", G[0].round(4), "bonds", G[1].round(4), "| constant correlation of the standardised residuals", rho_ccc.round(3), "| kurtosis of z", (pd.DataFrame(z).kurt() + 3).round(1).tolist())
store({"RhoCcc": f"{rho_ccc:.2f}", "PersS": f"{G[0][1:].sum():.3f}", "PersB": f"{G[1][1:].sum():.3f}"})

# %% [markdown]
# ## 3. DCC and asymmetric DCC (notes, Sections 5.4 and 5.5)

# %%
@njit
def dcc_path(a, b, g, z, q11, q12, q22, n11, n12, n22):
    """Conditional correlation. g = 0 gives the DCC model, a = b = g = 0 the CCC model."""
    T = z.shape[0]; rho = np.empty(T)
    c = 1 - a - b
    k11, k12, k22 = c * q11 - g * n11, c * q12 - g * n12, c * q22 - g * n22
    s11, s12, s22 = q11, q12, q22
    for t in range(T):
        if t > 0:
            x, y = z[t - 1, 0], z[t - 1, 1]
            m, n = min(x, 0.0), min(y, 0.0)
            s11 = k11 + a * x * x + g * m * m + b * s11
            s12 = k12 + a * x * y + g * m * n + b * s12
            s22 = k22 + a * y * y + g * n * n + b * s22
        rho[t] = s12 / np.sqrt(s11 * s22) if s11 > 0 and s22 > 0 else 2.0
    return rho


def moments(z):
    """Sample second moments of z and of min(z, 0)."""
    n = np.minimum(z, 0); T = len(z); Q, N = z.T @ z / T, n.T @ n / T
    return Q[0, 0], Q[0, 1], Q[1, 1], N[0, 0], N[0, 1], N[1, 1]


def corr_terms(p, z, mom=None):
    """Correlation part of the log-likelihood. p = (a, b) or (a, b, g)."""
    a, b = p[:2]; g = p[2] if len(p) > 2 else 0.0
    m = mom or moments(z)
    k = [(1 - a - b) * m[i] - g * m[i + 3] for i in range(3)]                      # constant of the recursion
    if min(a, b, g) < 0 or a + b >= 1 or k[0] <= 0 or k[2] <= 0 or k[0] * k[2] <= k[1] ** 2:
        return np.full(len(z), -1e6)
    r = dcc_path(a, b, g, z, *m)
    if np.abs(r).max() >= 1:
        return np.full(len(z), -1e6)
    x, y = z.T
    return -0.5 * (np.log(1 - r * r) + (x * x - 2 * r * x * y + y * y) / (1 - r * r) - x * x - y * y)


def fit_dcc(z, asymmetric=False):
    """Second step of the estimation, from three starting points."""
    best = None
    for s in ((0.03, 0.95), (0.02, 0.80), (0.05, 0.90)):
        r = minimize(lambda p: -corr_terms(p, z).mean(), [*s, 0.01] if asymmetric else s, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-12, "maxiter": 4000, "maxfev": 4000})
        best = r if best is None or r.fun < best.fun else best
    return best.x, -best.fun * len(z)


def two_step_se(G, p, e, step=1e-5):
    """Standard errors that account for the estimated volatilities: the scores of both steps are stacked."""
    th = np.concatenate([*G, p]); k = len(th); v0 = e.var(0)
    def scores(t):
        def terms(t):
            zz = np.column_stack([e[:, i] / np.sqrt(garch_path(*t[3 * i:3 * i + 3], e[:, i], v0[i])) for i in (0, 1)])
            return garch_terms(t[:3], e[:, 0], v0[0]), garch_terms(t[3:6], e[:, 1], v0[1]), corr_terms(t[6:], zz)
        out = np.empty((len(e), k))
        for j in range(k):
            d = np.zeros(k); d[j] = step * max(abs(th[j]), 0.01); part = 0 if j < 3 else 1 if j < 6 else 2
            out[:, j] = (terms(t + d)[part] - terms(t - d)[part]) / (2 * d[j])
        return out
    S = scores(th); J = np.empty((k, k))
    for j in range(k):
        d = np.zeros(k); d[j] = 1e-3 * max(abs(th[j]), 0.01)
        J[:, j] = (scores(th + d).sum(0) - scores(th - d).sum(0)) / (2 * d[j])
    Ji = np.linalg.inv(J)
    return np.sqrt(np.diag(Ji @ (S.T @ S) @ Ji.T))[6:]


l_ccc = corr_terms((0, 0), z).sum()
p_dcc, l_dcc = fit_dcc(z); p_a, l_a = fit_dcc(z, True)
se_dcc, se_a = two_step_se(G, p_dcc, e), two_step_se(G, p_a, e)
rho = pd.Series(dcc_path(*p_dcc, 0.0, z, *moments(z)), data.index); rho_a = pd.Series(dcc_path(*p_a, z, *moments(z)), data.index)
print("CCC", l_ccc.round(1), "| DCC", p_dcc.round(4), se_dcc.round(4), l_dcc.round(1), "| asymmetric", p_a.round(4), se_a.round(4), l_a.round(1))
print("half-life of a deviation:", round(np.log(0.5) / np.log(p_dcc.sum())), "days | correlation of the two paths", np.corrcoef(rho, rho_a)[0, 1].round(4))
f = lambda v, s: f"{v:.3f} ({s:.3f})"
write("tables/case_dcc.tex", "\\begin{tabular}{@{}lccc@{}}\n\\toprule\n & CCC & DCC & Asymmetric DCC \\\\\n\\midrule\n"
      + f"$a$ & -- & {f(p_dcc[0], se_dcc[0])} & {f(p_a[0], se_a[0])} \\\\\n$b$ & -- & {f(p_dcc[1], se_dcc[1])} & {f(p_a[1], se_a[1])} \\\\\n$g$ & -- & -- & {f(p_a[2], se_a[2])} \\\\\n"
      + f"Correlation part of $\\ell$ & {l_ccc:.1f} & {l_dcc:.1f} & {l_a:.1f} \\\\\n$LR$ against the model to the left & -- & {2 * (l_dcc - l_ccc):,.1f} & {2 * (l_a - l_dcc):.1f} \\\\\n\\bottomrule\n\\end{{tabular}}\n")
ym = rho.groupby(rho.index.year).mean(); print(ym.round(2).to_dict())
store({"DccA": f"{p_dcc[0]:.3f}", "DccB": f"{p_dcc[1]:.3f}", "DccSum": f"{p_dcc.sum():.3f}", "DccHalf": f"{np.log(0.5) / np.log(p_dcc.sum()):.0f}", "LrDcc": f"{2 * (l_dcc - l_ccc):,.0f}", "AsyG": f"{p_a[2]:.3f}", "AsySe": f"{se_a[2]:.3f}", "LrAsy": f"{2 * (l_a - l_dcc):.1f}",
       "PathCorr": f"{np.corrcoef(rho, rho_a)[0, 1]:.3f}", **{f"Y{n}": f"{ym[y]:.2f}" for n, y in (("NineSix", 1996), ("OneTwo", 2012), ("TwoZero", 2020), ("TwoOne", 2021), ("TwoTwo", 2022), ("TwoFour", 2024), ("TwoFive", 2025), ("TwoSix", 2026))},
       "ShareNear": f"{100 * (np.abs(rho - rho_ccc) < 0.1).mean():.0f}", "RhoMax": f"{rho.max():.2f}", "RhoMaxDate": rho.idxmax().strftime("%B %Y"), "RhoMin": f"{rho.min():.2f}", "RhoMinDate": rho.idxmin().strftime("%B %Y")})

fig, ax = plt.subplots(figsize=(5.9, 2.7))
ax.plot(rho, color=NAVY, lw=0.8, label="DCC"); ax.axhline(rho_ccc, color=AMBER, lw=1.2, ls="--", label="CCC"); ax.axhline(0, color="black", lw=0.5); ax.set_ylabel("Correlation"); ax.legend(fontsize=7, loc="upper right", ncol=2); ax.set_ylim(-0.9, 1)
fig.tight_layout(); fig.savefig("figures/case_rho.pdf"); plt.show()

# %% [markdown]
# A regression test of constant correlation in the spirit of Engle and Sheppard (2001): under the CCC model, the product of the two residuals, made orthogonal, cannot be predicted from its own past. We use five lags and robust standard errors.

# %%
u = (z[:, 1] - rho_ccc * z[:, 0]) / np.sqrt(1 - rho_ccc ** 2); prod = z[:, 0] * u
LAGS = 5
X = sm.add_constant(np.column_stack([prod[LAGS - k:len(prod) - k] for k in range(1, LAGS + 1)]))
reg = sm.OLS(prod[LAGS:], X).fit(cov_type="HC0"); w = reg.wald_test(np.eye(LAGS + 1), scalar=True, use_f=False)
print("statistic", float(w.statistic).__round__(1), "p", float(w.pvalue), "| 5% critical value", chi2.ppf(0.95, LAGS + 1).round(1))
rd = np.asarray(rho); ud = (z[:, 1] - rd * z[:, 0]) / np.sqrt(1 - rd ** 2); pd2 = z[:, 0] * ud
X = sm.add_constant(np.column_stack([pd2[LAGS - k:len(pd2) - k] for k in range(1, LAGS + 1)])); w2 = sm.OLS(pd2[LAGS:], X).fit(cov_type="HC0").wald_test(np.eye(LAGS + 1), scalar=True, use_f=False)
print("the same test for the DCC residuals:", float(w2.statistic).__round__(1), float(w2.pvalue).__round__(3))
store({"EsCcc": f"{float(w.statistic):.1f}", "EsDcc": f"{float(w2.statistic):.1f}", "EsDccP": f"{float(w2.pvalue):.2f}", "EsCrit": f"{chi2.ppf(0.95, LAGS + 1):.1f}"})

# %% [markdown]
# ## 4. Did bonds help on bad days? (notes, Section 5.6)
#
# For three periods we compute the average bond return on the 5% of days with the largest losses of stocks, and the volatility of the 60/40 portfolio compared with that of 60% stocks and 40% cash. The periods were chosen after looking at the figure.

# %%
rows = []
for a, b in (("1990", "1997"), ("1998", "2020"), ("2021", "2026")):
    d = data.loc[a:b]; bad = d[d["mkt"] <= d["mkt"].quantile(0.05)]; p64 = 0.6 * d["mkt"] + 0.4 * d["bond"]
    t = bad["bond"].mean() / (bad["bond"].std(ddof=1) / np.sqrt(len(bad)))
    rows.append(f"{a}--{b} & ${d.corr().iloc[0, 1]:.2f}$ & ${bad['mkt'].mean():.2f}$ & ${bad['bond'].mean():.2f}$ (${t:.1f}$) & {p64.std() * np.sqrt(252):.1f} & {0.6 * d['mkt'].std() * np.sqrt(252):.1f} \\\\")
print("\n".join(rows))
write("tables/case_periods.tex", "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & & \\multicolumn{2}{c}{Worst 5\\% of days for stocks} & \\multicolumn{2}{c}{Volatility (\\% p.a.)} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nPeriod & Correlation & Stocks (\\%) & Bonds (\\%), $t$ & 60/40 & 60\\% stocks, 40\\% cash \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# %% [markdown]
# The share of bonds in the risk of the 60/40 portfolio follows from the risk contributions of Week 7. A negative share means that bonds reduce the risk of the portfolio.

# %%
s12a = np.sqrt(h[:, 0] * h[:, 1]); cov_t = rho.values * s12a; var_p = 0.36 * h[:, 0] + 0.16 * h[:, 1] + 0.48 * cov_t
share_b = pd.Series(100 * 0.4 * (0.4 * h[:, 1] + 0.6 * cov_t) / var_p, data.index); sy = share_b.groupby(share_b.index.year).mean()
print("share of bonds in portfolio risk, yearly average:", sy.round(0).to_dict())
fig, ax = plt.subplots(figsize=(5.9, 2.2))
ax.plot(share_b.rolling(20).mean(), color=NAVY, lw=0.9); ax.axhline(0, color="black", lw=0.5); ax.set_ylabel("% of portfolio risk")
fig.tight_layout(); fig.savefig("figures/case_share.pdf"); plt.show()
store({"ShB" + n: f"{sy[y]:.0f}" for n, y in (("NineSix", 1996), ("OneTwo", 2012), ("TwoTwo", 2022), ("TwoSix", 2026))})

# %% [markdown]
# ## 5. Could the fund have known? (notes, Section 5.7)
#
# From here on, all parameters are estimated with data up to December 2007, so that every forecast since 2008 could have been made at the time.

# %%
@njit
def dbekk_path(p, e, h0):
    """Diagonal BEKK (Week 7). p = (c11, c21, c22, a1, a2, b1, b2). Returns h11, h12, h22."""
    T = len(e); H = np.empty((T, 3)); H[0] = h0
    k = np.array([p[0] ** 2, p[0] * p[1], p[1] ** 2 + p[2] ** 2]); A = np.array([p[3] ** 2, p[3] * p[4], p[4] ** 2]); B = np.array([p[5] ** 2, p[5] * p[6], p[6] ** 2])
    for t in range(1, T):
        x, y = e[t - 1, 0], e[t - 1, 1]
        H[t, 0] = k[0] + A[0] * x * x + B[0] * H[t - 1, 0]
        H[t, 1] = k[1] + A[1] * x * y + B[1] * H[t - 1, 1]
        H[t, 2] = k[2] + A[2] * y * y + B[2] * H[t - 1, 2]
    return H


def joint_terms(H, e):
    """Bivariate normal log density of each day."""
    d = H[:, 0] * H[:, 2] - H[:, 1] ** 2; x, y = e.T
    if d.min() <= 0:
        return np.full(len(e), -1e6)
    return -np.log(2 * np.pi) - 0.5 * (np.log(d) + (H[:, 2] * x * x - 2 * H[:, 1] * x * y + H[:, 0] * y * y) / d)


def fit_dbekk(e):
    S = np.cov(e.T); h0 = np.array([S[0, 0], S[0, 1], S[1, 1]]); L = 0.1 * np.linalg.cholesky(S)
    def f(p):
        if p[3] ** 2 + p[5] ** 2 >= 1 or p[4] ** 2 + p[6] ** 2 >= 1:              # not stationary
            return 1e6
        return -joint_terms(dbekk_path(p, e, h0), e).mean()
    x = np.array([L[0, 0], L[1, 0], L[1, 1], 0.25, 0.2, 0.96, 0.97])
    for _ in range(3):                                                             # restarts of the simplex
        x = minimize(f, x, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 6000, "maxfev": 6000, "adaptive": True}).x
    return np.abs(x) * np.array([1, np.sign(x[0] * x[1]), 1, 1, 1, 1, 1]), h0


n = int((data.index <= "2007-12-31").sum()); eo = (data - data.iloc[:n].mean()).values
Go = [fit_garch(eo[:n, i]) for i in (0, 1)]; ho = np.column_stack([garch_path(*Go[i], eo[:, i], eo[:n, i].var()) for i in (0, 1)]); zo = eo / np.sqrt(ho); s12 = np.sqrt(ho[:, 0] * ho[:, 1])
r0 = np.corrcoef(zo[:n].T)[0, 1]; po, _ = fit_dcc(zo[:n]); pao, _ = fit_dcc(zo[:n], True); ro = dcc_path(*po, 0.0, zo, *moments(zo[:n])); rao = dcc_path(*pao, zo, *moments(zo[:n]))
pb, h0 = fit_dbekk(eo[:n]); HB = dbekk_path(pb, eo, h0)
ew = np.empty((T, 3)); ew[0] = np.cov(eo[:n].T)[[0, 0, 1], [0, 1, 1]]
for t in range(1, T):
    ew[t] = 0.94 * ew[t - 1] + 0.06 * np.array([eo[t - 1, 0] ** 2, eo[t - 1, 0] * eo[t - 1, 1], eo[t - 1, 1] ** 2])
stack = lambda r: np.column_stack([ho[:, 0], r * s12, ho[:, 1]])
models = {"CCC": stack(r0), "DCC": stack(ro), "Asymmetric DCC": stack(rao), "Diagonal BEKK": HB, "EWMA, $\\lambda=0.94$": ew}
print("up to 2007: CCC", r0.round(3), "DCC", po.round(4), "asymmetric", pao.round(4), "BEKK a^2", (pb[3:5] ** 2).round(3), "b^2", (pb[5:] ** 2).round(3))

ro_s = pd.Series(ro, data.index); y22 = data.loc["2022"]; cum = 100 * np.expm1(np.log1p(y22 / 100).cumsum())
m3 = ro_s.rolling(20).mean().loc["2022"]; first = m3.index[(m3 > 0) & (m3[::-1].cummin()[::-1] > 0)]
first = first[0] if len(first) else None
print("average DCC correlation in 2021:", ro_s.loc["2021"].mean().round(2), "| on 3 January 2022:", ro_s.loc["2022"].iloc[0].round(2), "| 20-day average stays positive until the end of 2022 from", first)
print("losses up to that day:", cum.loc[first].round(1).to_dict(), "| full year:", cum.iloc[-1].round(1).to_dict())
fig, axs = plt.subplots(2, 1, figsize=(5.9, 3.8), sharex=True)
d = slice("2021-01", "2023-12"); w_ = np.log1p(data.loc[d] / 100).cumsum(); w_ = 100 * np.exp(w_)
axs[0].plot(w_["mkt"], color=NAVY, lw=1.1, label="Stocks"); axs[0].plot(w_["bond"], color=AMBER, lw=1.1, label="Bonds"); axs[0].set_ylabel("Value, start = 100"); axs[0].legend(fontsize=7)
axs[1].plot(ro_s.loc[d], color=GREY, lw=1.0, label="DCC, parameters up to 2007"); axs[1].axhline(r0, color=AMBER, ls="--", lw=1, label="CCC, data up to 2007"); axs[1].axhline(0, color="black", lw=0.5); axs[1].axvline(first, color=NAVY, lw=0.8, ls=":"); axs[1].set_ylabel("Correlation"); axs[1].set_ylim(-0.55, 0.95); axs[1].legend(fontsize=7, loc="upper left", ncol=2)
axs[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); axs[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.tight_layout(); fig.savefig("figures/case_2022.pdf"); plt.show()
store({"RealDate": first.strftime("%B %Y"), "LossS": f"{-cum.loc[first, 'mkt']:.0f}", "LossB": f"{-cum.loc[first, 'bond']:.0f}", "JanRho": f"{ro_s.loc['2022'].iloc[0]:.2f}", "RhoSeven": f"{r0:.2f}", "FullS": f"{-cum.iloc[-1]['mkt']:.0f}", "FullB": f"{-cum.iloc[-1]['bond']:.0f}"})

# %% [markdown]
# ## 6. Comparison of the models since 2008 (notes, Section 5.8)
#
# Three criteria: the log density of both returns, QLIKE for the variance of the 60/40 portfolio, and the realised volatility of the minimum-variance portfolio. The $t$ statistics compare each model with CCC (Newey-West standard errors, 20 lags); positive values favour the model.

# %%
R, eo_ = data.values[n:], eo[n:]
res = {}
for k, H in models.items():
    H = H[n:]; hp = 0.36 * H[:, 0] + 0.16 * H[:, 2] + 0.48 * H[:, 1]; ep = eo_ @ np.array([0.6, 0.4])
    wt = (H[:, 2] - H[:, 1]) / (H[:, 0] + H[:, 2] - 2 * H[:, 1]); mv = wt * eo_[:, 0] + (1 - wt) * eo_[:, 1]
    res[k] = dict(ll=joint_terms(H, eo_), ql=np.log(hp) + ep ** 2 / hp, mv=mv, w=wt, vol=np.sqrt(252 * np.mean(mv ** 2)))


def hac(d):
    return sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 20}).tvalues[0]


rows = []
for k, r in res.items():
    b = res["CCC"]; c = k == "CCC"
    ts = [hac(r["ll"] - b["ll"]), hac(b["ql"] - r["ql"]), hac(b["mv"] ** 2 - r["mv"] ** 2)] if not c else [None] * 3
    q = lambda v: "--" if v is None else f"${v:.1f}$"
    rows.append(f"{k} & {r['ll'].sum() - b['ll'].sum():,.0f} & {q(ts[0])} & ${r['ql'].mean():.3f}$ & {q(ts[1])} & {r['vol']:.2f} & {q(ts[2])} \\\\")
    key = {"CCC": "Ccc", "DCC": "Dcc", "Asymmetric DCC": "Asy", "Diagonal BEKK": "Bekk"}.get(k, "Ewma")
    store({f"Mv{key}": f"{r['vol']:.2f}", f"Ll{key}": f"{r['ll'].sum() - b['ll'].sum():,.0f}", **({} if c else {f"Tm{key}": f"{ts[2]:.1f}", f"Tq{key}": f"{ts[1]:.1f}"})})
print("\n".join(rows))
write("tables/case_models.tex", "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{Log density} & \\multicolumn{2}{c}{QLIKE, 60/40} & \\multicolumn{2}{c}{Minimum variance} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nModel & Gain & $t$ & Mean & $t$ & Volatility & $t$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
cutoff = int((data.index[n:] <= "2020-12-31").sum()); dmv = res["CCC"]["mv"] ** 2 - res["DCC"]["mv"] ** 2
part = {nm: (np.sqrt(252 * np.mean(res["CCC"]["mv"][i] ** 2)), np.sqrt(252 * np.mean(res["DCC"]["mv"][i] ** 2)), hac(dmv[i])) for nm, i in (("Early", slice(0, cutoff)), ("Late", slice(cutoff, None)))}
print("CCC and DCC, 2008-2020 and since 2021:", {k: np.round(v, 2).tolist() for k, v in part.items()})
store({f"{a}{k}": f"{v[i]:.2f}" if i < 2 else f"{v[i]:.1f}" for k, v in part.items() for i, a in enumerate(("PartC", "PartD", "PartT"))})
fixed = np.cov(eo[:n].T); wf = (fixed[1, 1] - fixed[0, 1]) / (fixed[0, 0] + fixed[1, 1] - 2 * fixed[0, 1]); vf = np.sqrt(252 * np.mean((eo_ @ np.array([wf, 1 - wf])) ** 2)); vb = np.sqrt(252 * np.mean(eo_[:, 1] ** 2))
turn = {k: 252 * np.abs(np.diff(r["w"])).mean() for k, r in res.items()}
print("fixed weight", wf.round(2), "volatility", vf.round(2), "| only bonds", vb.round(2), "| turnover per year", {k: round(v, 1) for k, v in turn.items()}, "| mean stock weight", {k: r["w"].mean().round(2) for k, r in res.items()})
store({"MvFixed": f"{vf:.2f}", "MvBond": f"{vb:.2f}", "TurnCcc": f"{100 * turn['CCC']:,.0f}", "TurnDcc": f"{100 * turn['DCC']:,.0f}", "NumOut": f"{T - n:,}", "MvCut": f"{100 * (1 - res['DCC']['vol'] / res['CCC']['vol']):.1f}"})

# %% [markdown]
# ## 7. Numbers for the notes

# %%
assert all(k.isalpha() for k in numbers)
write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items()))
print(len(numbers), "macros written")
for k, v in numbers.items():
    print(f"{k:14s} {v}")

# %% [markdown]
# ## 8. Discussion
#
# 1. How long did DCC take to signal the change in 2022, and what could have shortened this time?
# 2. Would the fund have acted on the signal? Consider that the correlation had also been positive for some weeks in 2021.
# 3. Bonds protect against some shocks and not against others. Which information besides past returns would help to forecast the correlation?
#
# **Extension.** Add a third asset, for example gold or a commodity index, and estimate a DCC model for three assets. Does the same pair $(a,b)$ describe all correlations?
