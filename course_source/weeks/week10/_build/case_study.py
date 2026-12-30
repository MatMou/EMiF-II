# %% [markdown]
# # Which financial industries carry systemic risk?
#
# **Empirical Methods in Finance II. Week 10: Systemic Risk I, Market-Based Measures**
#
# This notebook accompanies Chapter 5 of the lecture notes and produces every number, table and figure in it.
#
# A supervisor receives a monthly ranking of systemic risk and asks whether to act on it. We estimate MES and $\Delta$CoVaR for 49 US industries, among them four financial ones, compare the rankings with those by beta and correlation, and test whether they identify the industries that suffer in the next crisis.
#
# The steps follow the notes: system and stress days (Chapter 1), MES (Chapter 2), $\Delta$CoVaR (Chapter 4). SRISK (Chapter 3) needs balance sheet data and is not estimated.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import linprog, minimize
from scipy.stats import spearmanr

print("numpy", np.__version__, "| pandas", pd.__version__)

NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A93A0", "#A23B2A"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})
SEED, P = 20271002, 0.05
numbers = {}   # every number quoted in the notes is stored here


def store(values):
    """Add results to `numbers`; a name may be used only once."""
    assert not set(values) & set(numbers), set(values) & set(numbers)
    numbers.update(values)


def write(path, text):
    with open(path, "w") as f:
        f.write(text)

# %% [markdown]
# ## 1. Data and stress days (notes, Section 5.2)
#
# The sheet `Case` contains daily returns of the US stock market (the system) and of 49 industries since January 1990 (real data, Kenneth R. French Data Library). We work in percent. A stress day is a day on which the market return is among the lowest 5% of the period considered.

# %%
data = 100 * pd.read_excel("week10_data.xlsx", sheet_name="Case", parse_dates=["date"]).set_index("date")
mkt, ind = data["mkt"], data.drop(columns="mkt"); K = ind.shape[1]
FIN = {"Banks": "Banking", "Insur": "Insurance", "RlEst": "Real estate", "Fin": "Trading firms"}
PERIODS = {"1990--2006": ("1990", "2006"), "2007--2009": ("2007", "2009"), "2010--2019": ("2010", "2019"), "2020": ("2020", "2020"), "2021--2026": ("2021", "2026")}
tail = mkt <= mkt.quantile(P)
print(len(data), "days,", K, "industries,", data.index[0].date(), data.index[-1].date(), "| stress days", tail.sum(), "| ES of the market", (-mkt[tail].mean()).round(2), "VaR", (-mkt.quantile(P)).round(2))
store({"NumDays": f"{len(data):,}", "NumTail": f"{tail.sum()}", "EsAll": f"{-mkt[tail].mean():.2f}"})

# %% [markdown]
# ## 2. Static measures by period (notes, Sections 5.3 and 5.4)
#
# For each industry and period we compute MES at 5%, beta, correlation, volatility and $\Delta$CoVaR. The slope of $\Delta$CoVaR comes from a quantile regression of the *market* return on the *industry* return at 5%.

# %%
def quantile_regression(y, x, p):
    """Exact quantile regression with a constant and one regressor, by linear programming (dual form)."""
    X = np.column_stack([np.ones(len(y)), x])
    return -linprog(-y, A_eq=X.T, b_eq=(1 - p) * X.sum(0), bounds=(0, 1), method="highs").eqlin.marginals


def measures(m, X, p=P, covar=True):
    """MES, beta, correlation, volatility and Delta CoVaR. m: system (T), X: institutions (T x K)."""
    t = m <= np.quantile(m, p); c = X - X.mean(0); d = m - m.mean()
    out = {"MES": -X[t].mean(0), "beta": c.T @ d / (d @ d), "vol": X.std(0, ddof=1)}
    out["corr"] = out["beta"] * m.std(ddof=1) / out["vol"]
    if covar:
        slope = np.array([quantile_regression(m, x, p)[1] for x in X.T])
        out["slope"], out["dCoVaR"] = slope, -slope * (np.quantile(X, p, axis=0) - np.median(X, axis=0))
    return pd.DataFrame(out), -m[t].mean()


rank = lambda s: s.rank(ascending=False).astype(int)
res, rows, cors = {}, [], []
for n, (a, b) in PERIODS.items():
    o, es = measures(mkt.loc[a:b].values, ind.loc[a:b].values); o.index = ind.columns; res[n] = (o, es)
    c = dict(mb=o.MES.corr(o.beta), dc=o.dCoVaR.corr(o["corr"]), md=spearmanr(o.MES, o.dCoVaR)[0], gap=(o.MES / (o.beta * es) - 1).abs().mean())
    cors.append(f"{n} & {es:.2f} & {c['mb']:.2f} & {100 * c['gap']:.0f}\\% & {c['dc']:.2f} & ${c['md']:.2f}$ \\\\")
    print(n, "ES", round(es, 2), {k: round(v, 3) for k, v in c.items()}); r = o.apply(rank)
    print(pd.concat([o.loc[list(FIN)].round(2), r.loc[list(FIN), ["MES", "beta", "corr", "dCoVaR"]].add_prefix("rank ")], axis=1).to_string())
    print("   highest MES", o.MES.nlargest(3).round(2).to_dict(), "| highest dCoVaR", o.dCoVaR.nlargest(3).round(2).to_dict())
for k, l in FIN.items():
    rows.append(l + " & " + " & ".join(f"{res[n][0].MES[k]:.2f} ({rank(res[n][0].MES)[k]})" for n in PERIODS) + r" \\")
rows.append("\\addlinespace")
for k, l in FIN.items():
    rows.append(l + " & " + " & ".join(f"{res[n][0].dCoVaR[k]:.2f} ({rank(res[n][0].dCoVaR)[k]})" for n in PERIODS) + r" \\")
head = " & ".join(PERIODS)
write("tables/case_ranks.tex", f"\\begin{{tabular}}{{@{{}}lccccc@{{}}}}\n\\toprule\n & {head} \\\\\n\\midrule\n\\multicolumn{{6}}{{@{{}}l}}{{$\\mathit{{MES}}_{{5\\%}}$ in percent (rank)}} \\\\\n" + "\n".join(rows[:4]) + "\n\\addlinespace\n\\multicolumn{6}{@{}l}{$\\Delta\\mathit{CoVaR}_{5\\%}$ in percent (rank)} \\\\\n" + "\n".join(rows[5:]) + "\n\\bottomrule\n\\end{tabular}\n")
write("tables/case_cors.tex", "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\nPeriod & $\\mathit{ES}$ of market & $\\mathit{MES}$, beta & Mean gap & $\\Delta\\mathit{CoVaR}$, $\\rho$ & Ranks $\\mathit{MES}$, $\\Delta\\mathit{CoVaR}$ \\\\\n\\midrule\n" + "\n".join(cors) + "\n\\bottomrule\n\\end{tabular}\n")
g, b4 = res["2007--2009"][0], res["1990--2006"][0]
store({"MesBanksGfc": f"{g.MES.Banks:.2f}", "BetaBanksGfc": f"{g.beta.Banks:.2f}", "RkMesB": f"{rank(b4.MES).Banks}", "RkMesG": f"{rank(g.MES).Banks}", "RkBetaG": f"{rank(g.beta).Banks}", "RkBetaB": f"{rank(b4.beta).Banks}", "RkCovG": f"{rank(g.dCoVaR).Banks}", "RkCovB": f"{rank(b4.dCoVaR).Banks}", "RkVolG": f"{rank(g.vol).Banks}",
       "RkCorG": f"{rank(g['corr']).Banks}", "CorBanksB": f"{b4['corr'].Banks:.2f}", "CorBanksG": f"{g['corr'].Banks:.2f}", "SlopeB": f"{b4.slope.Banks:.2f}", "SlopeG": f"{g.slope.Banks:.2f}", "BetaBanksB": f"{b4.beta.Banks:.2f}", "VolBanksG": f"{g.vol.Banks:.2f}",
       "TopMesG": ", ".join(g.MES.nlargest(3).index), "TopCovG": ", ".join(g.dCoVaR.nlargest(3).index)})

fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.7)); es = res["2007--2009"][1]
for ax, x, y, xl, yl in ((axs[0], g.beta, g.MES, "Beta", "$MES_{5\\%}$ (%)"), (axs[1], g.MES, g.dCoVaR, "$MES_{5\\%}$ (%)", "$\\Delta CoVaR_{5\\%}$ (%)")):
    ax.plot(x, y, "o", color=GREY, ms=3); ax.set_xlabel(xl); ax.set_ylabel(yl)
    for k in FIN:
        ax.plot(x[k], y[k], "o", color=NAVY, ms=4.5)
    for k, dx, dy in (("Banks", 4, -9), ("Insur", 4, -8) if ax is axs[0] else ("Insur", -9, 5), ("RlEst", -24, 4) if ax is axs[0] else ("RlEst", 4, -8), ("Fin", 4, 4)):
        ax.annotate(k, (x[k], y[k]), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=NAVY)
l = np.array([g.beta.min(), g.beta.max()]); axs[0].plot(l, l * es, color=AMBER, lw=1, label="beta $\\times$ ES of market"); axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig("figures/case_scatter.pdf"); plt.show()

# %% [markdown]
# ## 3. How precise are the rankings? (notes, Section 5.5)
#
# We draw blocks of 20 days from 2007 to 2009 (500 samples) and repeat the estimation. The interval contains the ranks between the 5% and 95% quantiles.

# %%
def block_draw(rng, T, L):
    """Indices of a moving block bootstrap sample."""
    return (rng.integers(0, T - L + 1, int(np.ceil(T / L)))[:, None] + np.arange(L)).ravel()[:T]


rng = np.random.default_rng(SEED); mg, xg = mkt.loc["2007":"2009"].values, ind.loc["2007":"2009"].values; B = 500
draw = {"MES": np.empty((B, K)), "dCoVaR": np.empty((B, K)), "gap": np.empty((B, K))}
for i in range(B):
    j = block_draw(rng, len(mg), 20); o, e = measures(mg[j], xg[j])
    draw["MES"][i], draw["dCoVaR"][i], draw["gap"][i] = o.MES, o.dCoVaR, o.MES / (o.beta * e) - 1
rows = []
for k, l in FIN.items():
    c = ind.columns.get_loc(k); cells = []
    for v in ("MES", "dCoVaR"):
        R = (-draw[v]).argsort(1).argsort(1)[:, c] + 1; lo, hi = np.quantile(R, [0.05, 0.95]); cells.append(f"{rank(g[v])[k]} & {lo:.0f}--{hi:.0f}")
        store({f"Lo{v[0].upper()}{k}": f"{lo:.0f}", f"Hi{v[0].upper()}{k}": f"{hi:.0f}"})
    lo, hi = 100 * np.quantile(draw["gap"][:, c], [0.05, 0.95]); gap = 100 * (g.MES[k] / (g.beta[k] * es) - 1)
    rows.append(f"{l} & " + " & ".join(cells) + f" & ${gap:.1f}$\\% & ${lo:.1f}$ to ${hi:.1f}$\\% \\\\")
print("\n".join(rows))
lo, hi = np.quantile(draw["gap"], [0.05, 0.95], axis=0); print("industries with a 90% interval of the gap that excludes zero:", int(((lo > 0) | (hi < 0)).sum()), "of", K); store({"GapSig": f"{int(((lo > 0) | (hi < 0)).sum())}"})
write("tables/case_boot.tex", "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{$\\mathit{MES}$} & \\multicolumn{2}{c}{$\\Delta\\mathit{CoVaR}$} & \\multicolumn{2}{c}{$\\mathit{MES}/(\\hat\\beta\\,\\mathit{ES})-1$} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nIndustry & Rank & Interval & Rank & Interval & Estimate & Interval \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# %% [markdown]
# ## 4. Dynamic MES (notes, Section 5.6)
#
# We estimate a GARCH(1,1) model for the market and each financial industry and a DCC model for each pair (Week 8). With the correlation $\rho_t$ and $\zeta_t=(z_{it}-\rho_tz_{st})/\sqrt{1-\rho_t^2}$, the measure is $MES_{it}=\sigma_{it}[\rho_t\kappa_s+\sqrt{1-\rho_t^2}\,\kappa_\zeta]$, where $\kappa_s$ and $\kappa_\zeta$ are minus the averages of $z_s$ and $\zeta$ on days with $z_s$ below its 5% quantile. The parameters are estimated with the whole sample, so the series describes the past and is not a forecast in real time.

# %%
@njit
def garch_path(w, a, b, e, h0):
    h = np.empty(len(e)); h[0] = h0
    for t in range(1, len(e)):
        h[t] = w + a * e[t - 1] ** 2 + b * h[t - 1]
    return h


def fit_garch(e):
    v = e.var()
    def f(p):
        if min(p) < 0 or p[1] + p[2] >= 1:
            return 1e6
        h = garch_path(*p, e, v); return 0.5 * np.mean(np.log(h) + e ** 2 / h)
    p = minimize(f, [0.02 * v, 0.06, 0.92], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 5000, "maxfev": 5000}).x
    return p, np.sqrt(garch_path(*p, e, v))


@njit
def dcc_path(a, b, z1, z2, q11, q12, q22):
    s11, s12, s22, c = q11, q12, q22, 1 - a - b; rho = np.empty(len(z1))
    for t in range(len(z1)):
        if t > 0:
            x, y = z1[t - 1], z2[t - 1]
            s11, s12, s22 = c * q11 + a * x * x + b * s11, c * q12 + a * x * y + b * s12, c * q22 + a * y * y + b * s22
        rho[t] = s12 / np.sqrt(s11 * s22)
    return rho


def fit_dcc(z1, z2):
    q = (np.mean(z1 ** 2), np.mean(z1 * z2), np.mean(z2 ** 2))
    def f(p):
        if min(p) < 0 or sum(p) >= 1:
            return 1e6
        r = dcc_path(*p, z1, z2, *q); return 0.5 * np.mean(np.log(1 - r * r) + (z1 ** 2 - 2 * r * z1 * z2 + z2 ** 2) / (1 - r * r))
    p = min((minimize(f, s, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-12}) for s in ((0.03, 0.95), (0.05, 0.90))), key=lambda o: o.fun).x
    return p, dcc_path(*p, z1, z2, *q)


em = (mkt - mkt.mean()).values; pm, sm_ = fit_garch(em); zm = em / sm_; T5 = zm <= np.quantile(zm, P); ks = -zm[T5].mean(); dyn, bes, kz = {}, {}, {}
for k in FIN:
    e = (ind[k] - ind[k].mean()).values; p, s = fit_garch(e); z = e / s; pd_, rho = fit_dcc(z, zm); zeta = (z - rho * zm) / np.sqrt(1 - rho ** 2); kz[k] = -zeta[T5].mean()
    dyn[k] = s * (rho * ks + np.sqrt(1 - rho ** 2) * kz[k]); bes[k] = s * rho * ks
    print(f"{k:6s} GARCH a={p[1]:.3f} b={p[2]:.3f} | DCC a={pd_[0]:.3f} b={pd_[1]:.3f} | rho {rho.min():.2f} to {rho.max():.2f} | kappa_s {ks:.2f} kappa_zeta {kz[k]:.3f} (t {-zeta[T5].mean() / (zeta[T5].std(ddof=1) / np.sqrt(T5.sum())):.1f}) | share of beta x ES {np.mean(bes[k] / dyn[k]):.3f}")
dyn = pd.DataFrame(dyn, data.index); ess = pd.Series(ks * sm_, data.index)
Y = dyn.groupby(dyn.index.year).mean(); print(Y.loc[[2005, 2006, 2007, 2008, 2009, 2019, 2020, 2022, 2023, 2026]].round(2).to_string()); print("peaks", {k: (dyn[k].idxmax().date(), dyn[k].max().round(1)) for k in FIN})
m1 = dyn["Banks"].loc["2006-07":"2007-06"].mean(); a07, s08 = dyn["Banks"].loc["2007-06"].mean(), dyn["Banks"].loc["2008-10"].mean(); rel = dyn["Banks"] / ess
print("Banks: mean MES July 2006 to June 2007", m1.round(2), "| June 2007", a07.round(2), "| October 2008", s08.round(2), "| whole-sample mean", dyn["Banks"].mean().round(2), "| ratio to ES of market, yearly", rel.groupby(rel.index.year).mean().loc[[2005, 2006, 2007, 2008, 2009, 2020, 2023]].round(2).to_dict())
store({"DynPre": f"{m1:.2f}", "DynMean": f"{dyn['Banks'].mean():.2f}", "DynOct": f"{s08:.1f}", "DynMax": f"{dyn['Banks'].max():.1f}", "DynMaxD": f"{dyn['Banks'].idxmax():%B %Y}", "KapS": f"{ks:.2f}", "KapZ": f"{kz['Banks']:.2f}", "RelSix": f"{rel.loc['2006'].mean():.2f}", "RelNine": f"{rel.loc['2009'].mean():.2f}", "PctPre": f"{100 * (dyn['Banks'] < m1).mean():.0f}"})
roll = dyn.rolling(20).mean(); fig, ax = plt.subplots(figsize=(5.9, 2.6))
for k, c, w in (("Banks", NAVY, 1.3), ("Insur", AMBER, 1.0), ("Fin", GREY, 1.0)):
    ax.plot(roll[k], color=c, lw=w, label=FIN[k])
ax.plot(ess.rolling(20).mean(), color="black", lw=0.7, ls="--", label="ES of the market"); ax.set_ylabel("Dynamic $MES_{5\\%}$ (%)"); ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig("figures/case_dynamic.pdf"); plt.show()

# %% [markdown]
# ## 5. Do the measures identify the losers of the next crisis? (notes, Section 5.7)
#
# For four large falls of the market we estimate every measure with the 504 days up to the peak and compare the ranking with the losses between peak and trough. Peaks and troughs are the highest and lowest values of the cumulated market return.

# %%
idx = (1 + mkt / 100).cumprod(); rows, C = [], []
for n, (a, b, c, d) in {"Dot-com crash": ("2000-01", "2000-12", "2002-01", "2003-06"), "Financial crisis": ("2007-01", "2007-12", "2008-06", "2009-12"), "Pandemic": ("2020-01", "2020-03", "2020-03", "2020-04"), "Inflation shock": ("2021-10", "2022-03", "2022-06", "2022-12")}.items():
    pk, tr = idx.loc[a:b].idxmax(), idx.loc[c:d].idxmin(); pre = data.loc[:pk].iloc[-504:]
    o, _ = measures(pre["mkt"].values, pre.drop(columns="mkt").values); o.index = ind.columns
    w = data[(data.index > pk) & (data.index <= tr)]; loss = 100 * (1 - (1 + w / 100).prod()); L = loss.drop("mkt")
    cr = {k: spearmanr(o[k], L)[0] for k in ("MES", "beta", "vol", "dCoVaR")}; C.append(cr)
    rows.append(f"{n} & {pk:%b %Y}--{tr:%b %Y} & {loss['mkt']:.0f}\\% & " + " & ".join(f"${v:.2f}$" for v in cr.values()) + f" & {rank(o.MES).Banks} & {rank(L).Banks} \\\\")
    print(n, pk.date(), tr.date(), "market loss", round(loss["mkt"], 1), {k: round(v, 2) for k, v in cr.items()}, "| rank by MES before", rank(o.MES)[list(FIN)].to_dict(), "| rank by loss", rank(L)[list(FIN)].to_dict(), "| largest losses", L.nlargest(3).round(0).to_dict())
    if n == "Financial crisis":
        store({"PreRkB": f"{rank(o.MES).Banks}", "PreRkI": f"{rank(o.MES).Insur}", "PreRkC": f"{rank(o.dCoVaR).Banks}", "LossRkB": f"{rank(L).Banks}", "LossRkI": f"{rank(L).Insur}", "LossB": f"{L.Banks:.0f}", "LossI": f"{L.Insur:.0f}", "LossM": f"{loss['mkt']:.0f}"})
avg = pd.DataFrame(C).mean(); rows.append("\\midrule\nMean & & & " + " & ".join(f"${v:.2f}$" for v in avg) + r" & & \\"); print("mean", avg.round(2).to_dict())
store({"CrMes": f"{avg.MES:.2f}", "CrBeta": f"{avg.beta:.2f}", "CrVol": f"{avg.vol:.2f}", "CrCov": f"{avg.dCoVaR:.2f}"})
write("tables/case_predict.tex", "\\begin{tabular}{@{}llccccccc@{}}\n\\toprule\n & & Loss of & \\multicolumn{4}{c}{Rank correlation of losses with} & \\multicolumn{2}{c}{Rank of banks} \\\\\n\\cmidrule(lr){4-7}\\cmidrule(l){8-9}\nCrisis & Peak--trough & market & $\\mathit{MES}$ & Beta & Volatility & $\\Delta\\mathit{CoVaR}$ & $\\mathit{MES}$ & Loss \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# %% [markdown]
# ## 6. Is the association mechanical? (notes, Section 5.8)
#
# Each industry is part of the market. As a check, the system is replaced by the equally weighted average of the other 48 industries.

# %%
xs = ind.loc["2007":"2009"]; alt = {}
for k in xs:
    o, _ = measures(xs.drop(columns=k).mean(axis=1).values, xs[[k]].values); alt[k] = o.iloc[0]
alt = pd.DataFrame(alt).T
print("rank correlation with the baseline: MES", spearmanr(alt.MES, g.MES)[0].round(2), "dCoVaR", spearmanr(alt.dCoVaR, g.dCoVaR)[0].round(2), "| ranks of banks: MES", rank(alt.MES).Banks, "dCoVaR", rank(alt.dCoVaR).Banks)
store({"AltMes": f"{spearmanr(alt.MES, g.MES)[0]:.2f}", "AltCov": f"{spearmanr(alt.dCoVaR, g.dCoVaR)[0]:.2f}", "AltRkM": f"{rank(alt.MES).Banks}", "AltRkC": f"{rank(alt.dCoVaR).Banks}"})

# %% [markdown]
# ## 7. Numbers for the notes

# %%
assert all(k.isalpha() for k in numbers), [k for k in numbers if not k.isalpha()]
write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items()))
print(len(numbers), "macros written")
for k, v in numbers.items():
    print(f"{k:14s} {v}")

# %% [markdown]
# ## 8. Discussion
#
# 1. Which information could distinguish the exposure of an industry from its contribution?
# 2. Would SRISK have ranked banks differently before 2007, and why?
# 3. Should a supervisor act on a ranking that rises only when the crisis has begun?
#
# **Extension.** Repeat the analysis with weekly returns, or estimate $\Delta$CoVaR with the return of the previous week as an additional variable.
