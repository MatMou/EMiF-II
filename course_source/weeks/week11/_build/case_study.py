# %% [markdown]
# # How does connectedness change in a crisis?
#
# **Empirical Methods in Finance II. Week 11: Systemic Risk II, Connectedness and Networks**
#
# This notebook accompanies Chapter 5 of the lecture notes and produces every number, table and figure in it.
#
# A financial stability report needs one indicator of system-wide tension and an explanation of its movements. We measure how strongly the volatilities of eight US industries are connected, how the network changed in crises, and what the indicator can and cannot show.
#
# The steps follow the notes: variance decomposition (Chapter 1), connectedness measures (Chapter 2), TVP-VAR and rolling windows (Chapter 3), networks and common shocks (Chapter 4).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

print("numpy", np.__version__, "| pandas", pd.__version__)

SEED, H = 20271102, 10
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A93A0", "#A23B2A"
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
# The sheet `Case` contains the log weekly realised variance of the US stock market and of eight industries since January 1990, computed from daily returns (real data, Kenneth R. French Data Library).

# %%
data = pd.read_excel("week11_data.xlsx", sheet_name="Case", parse_dates=["week"]).set_index("week").asfreq("W-FRI"); assert data.notna().all().all()
NAMES = ["Banks", "Insur", "RlEst", "Fin", "Cnstr", "Oil", "Util", "Softw"]; LONG = dict(zip(NAMES, ["Banking", "Insurance", "Real estate", "Trading firms", "Construction", "Oil and gas", "Utilities", "Software"]))
Y, m, K = data[NAMES].values, data["mkt"], 8
print(data.shape, data.index[0].date(), data.index[-1].date(), "| first autocorrelation", np.round([data[k].autocorr() for k in NAMES], 2)); display(data.corr().round(2))
store({"NumW": f"{len(Y):,}", "CorLo": f"{data[NAMES].corr().values[np.triu_indices(8, 1)].min():.2f}", "CorHi": f"{data[NAMES].corr().values[np.triu_indices(8, 1)].max():.2f}"})

# %% [markdown]
# ## 2. Constant VAR and spillover table (notes, Section 5.3)

# %%
def gfevd(A, S, H=10):
    """Normalised generalised variance decomposition. A: list of K x K lag matrices, S: covariance, H: horizon."""
    K = len(S); Phi = [np.eye(K)]
    for h in range(1, H):
        Phi.append(sum(Phi[h - j - 1] @ A[j] for j in range(min(h, len(A)))))
    num = sum((F @ S) ** 2 for F in Phi) / np.diag(S)
    den = sum(np.einsum("ij,jk,ik->i", F, S, F) for F in Phi)
    th = num / den[:, None]
    return th / th.sum(1, keepdims=True)


def indices(th):
    """Total index, FROM, TO and NET in percent."""
    off = 100 * (th - np.diag(np.diag(th)))
    return off.sum() / len(th), off.sum(1), off.sum(0), off.sum(0) - off.sum(1)


def ols_var(Y, p=1):
    """VAR(p) with a constant. Returns the lag matrices, the covariance matrix of the errors, the residuals and the constant."""
    T, K = Y.shape
    X = np.column_stack([np.ones(T - p)] + [Y[p - j - 1:T - j - 1] for j in range(p)]); Z = Y[p:]
    B = np.linalg.lstsq(X, Z, rcond=None)[0]; U = Z - X @ B
    return [B[1 + j * K:1 + (j + 1) * K].T for j in range(p)], U.T @ U / (len(Z) - X.shape[1]), U, B[0]


def simulate(A, c, U, T, y0, rng):
    """Series from a constant VAR(1) with errors drawn from the rows of U."""
    e = U[rng.integers(0, len(U), T)]; y = np.empty((T, len(c))); y[0] = y0
    for t in range(1, T):
        y[t] = c + A @ y[t - 1] + e[t]
    return y


A0, S0, U0, c0 = ols_var(Y); th0 = gfevd(A0, S0, H); tci0, fr, to, net0 = indices(th0)
print("total index", tci0.round(1), "| largest eigenvalue", np.abs(np.linalg.eigvals(A0[0])).max().round(3))
display(pd.DataFrame(100 * th0, NAMES, NAMES).round(1).assign(FROM=fr.round(1)))
for p in (1, 2, 3, 4):
    a = ols_var(Y, p); u = a[2][4 - p:]; bic = np.log(np.linalg.det(u.T @ u / len(u))) + p * 64 * np.log(len(u)) / len(u)
    print("lags", p, "BIC", bic.round(3), "| index for H = 1, 5, 10, 20:", [round(indices(gfevd(a[0], a[1], h))[0], 1) for h in (1, 5, 10, 20)])
    if p in (2, 4):
        store({f"TciLag{'Two' if p == 2 else 'Four'}": f"{indices(gfevd(a[0], a[1], H))[0]:.0f}"})
rng = np.random.default_rng(SEED); boot = np.array([np.r_[(lambda q: np.r_[q[0], q[3]])(indices(gfevd(*ols_var(simulate(A0[0], c0, U0, len(Y), Y[0], rng))[:2], H)))] for _ in range(1000)])
lo, hi = np.quantile(boot, [0.025, 0.975], axis=0); print("95% bootstrap interval of the index", lo[0].round(1), hi[0].round(1)); print("NET", dict(zip(NAMES, zip(net0.round(1), lo[1:].round(1), hi[1:].round(1)))))
rows = [LONG[k] + " & " + " & ".join(f"{100 * th0[i, j]:.0f}" for j in range(K)) + f" & {fr[i]:.0f} \\\\" for i, k in enumerate(NAMES)]
rows += ["\\midrule\nTO & " + " & ".join(f"{v:.0f}" for v in to) + f" & {tci0:.1f} \\\\", "NET & " + " & ".join(f"${v:.0f}$" for v in net0) + " & \\\\", "95\\% interval & " + " & ".join(f"{{\\scriptsize $[{a:.0f},{b:.0f}]$}}" for a, b in zip(lo[1:], hi[1:])) + " & \\\\"]
write("tables/case_table.tex", "\\begin{tabular}{@{}l" + "c" * 9 + "@{}}\n\\toprule\nTo \\textbackslash\\ From & " + " & ".join(NAMES) + " & FROM \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
store({"TciC": f"{tci0:.0f}", "TciLo": f"{lo[0]:.0f}", "TciHi": f"{hi[0]:.0f}", "TciOne": f"{indices(gfevd(A0, S0, 1))[0]:.0f}", **{f"Net{k}": f"{v:.0f}" for k, v in zip(NAMES, net0)}})

# %% [markdown]
# ## 3. TVP-VAR (notes, Section 5.4)
#
# The coefficients start at zero with the prior of Week 6. The first 156 weeks are not used for conclusions. The factors $\lambda$ and $\kappa$ are selected with the log predictive likelihood.

# %%
def tvp_var(Y, lam=0.99, kap=0.97, gam=0.1, train=156):
    """TVP-VAR(1) with forgetting factors, equation by equation, with the prior of Week 6. Returns coefficients, covariances and log predictive likelihoods."""
    T, K = Y.shape; Y0 = Y[:train]; s2 = Y0.var(0)
    E = np.column_stack([Y0[1:, i] - np.polyval(np.polyfit(Y0[:-1, i], Y0[1:, i], 1), Y0[:-1, i]) for i in range(K)]); S = E.T @ E / (train - 3)
    B = np.column_stack([Y0.mean(0), np.zeros((K, K))])
    P = np.stack([np.diag(np.r_[100 * s2[i], gam * s2[i] / s2]) for i in range(K)])
    X = np.column_stack([np.ones(T - 1), Y[:-1]]); Z = Y[1:]; n = T - 1
    Bs, Ss, ll = np.empty((n, K, K + 1)), np.empty((n, K, K)), np.empty(n)
    for t in range(n):
        x = X[t]; Pp = P / lam; v = Z[t] - B @ x
        Px = Pp @ x; q = Px @ x; f = q + np.diag(S)                       # one gain per equation
        V = S + np.diag(q); ll[t] = -0.5 * (K * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + v @ np.linalg.solve(V, v))
        G = Px / f[:, None]; B = B + G * v[:, None]; P = Pp - G[:, :, None] * G[:, None, :] * f[:, None, None]
        S = kap * S + (1 - kap) * np.outer(v, v)
        Bs[t], Ss[t] = B, S
    return Bs[train:], Ss[train:], ll[train:]


weeks = data.index[157:]; table = lambda B, S: np.array([gfevd([b[:, 1:]], s, H) for b, s in zip(B, S)])
lams, kaps = (0.98, 0.99, 1.0), (0.94, 0.97, 0.99); fit = {(l, k): tvp_var(Y, l, k) for l in lams for k in kaps}
score = pd.DataFrame({k: [fit[l, k][2].sum() for l in lams] for k in kaps}, index=lams); best = max(fit, key=lambda c: fit[c][2].sum()); display((score - score.max().max()).round(0)); print("selected:", best)
TH = {c: table(*fit[c][:2]) for c in (best, (0.99, 0.97))}; TCI = {c: pd.Series([indices(x)[0] for x in v], weeks) for c, v in TH.items()}
tci, th = TCI[best], TH[best]; fast = TCI[(0.99, 0.97)]; net = pd.DataFrame([indices(x)[3] for x in th], weeks, NAMES)
print("largest eigenvalue of A_t:", np.abs(np.linalg.eigvals(fit[best][0][:, :, 1:])).max().round(3), "| max", tci.idxmax().date(), tci.max().round(1), "| min", tci.idxmin().date(), tci.min().round(1))
roll = pd.Series([indices(gfevd(*ols_var(Y[i - 200:i])[:2], H))[0] for i in range(200, len(Y) + 1)], data.index[199:])
yr = pd.DataFrame({"selected": tci, "fast": fast, "rolling": roll}).groupby(lambda d: d.year).mean(); display(yr.round(0).T)
write("tables/case_tuning.tex", "\\begin{tabular}{@{}cccc@{}}\n\\toprule\n$\\lambda$ & $\\kappa=0.94$ & $\\kappa=0.97$ & $\\kappa=0.99$ \\\\\n\\midrule\n" + "\n".join(f"{l:.2f} & " + " & ".join(f"${score.loc[l, k] - score.max().max():.0f}$" for k in kaps) + r" \\" for l in lams) + "\n\\bottomrule\n\\end{tabular}\n")

# %% [markdown]
# How much would the index move if nothing changed? We simulate 200 samples from the constant VAR, with errors drawn from its residuals, and apply the same TVP-VAR to them.

# %%
sims = []
for _ in range(200):
    B, S, _l = tvp_var(simulate(A0[0], c0, U0, len(Y), Y[0], rng), *best); sims.append([indices(x)[0] for x in table(B[::8], S[::8])])
sims = np.array(sims); band = np.quantile(sims, [0.025, 0.975]); rg = np.quantile(sims.max(1) - sims.min(1), [0.5, 0.95]); obs = tci.iloc[::8]
print("constant model: 95% of values between", band.round(1), "| range within a sample, median and 95% quantile", rg.round(1), "| range in the data", round(obs.max() - obs.min(), 1), "| share of weeks outside the band", ((tci < band[0]) | (tci > band[1])).mean().round(2))
q = lambda s, a, b=None: s.loc[a:b or a].mean()
store({"BestLam": f"{best[0]}", "BestKap": f"{best[1]}", "MaxT": f"{tci.max():.0f}", "MaxD": f"{tci.idxmax():%B %Y}", "MinT": f"{tci.min():.0f}", "MinD": f"{tci.idxmin():%B %Y}", "BandLo": f"{band[0]:.0f}", "BandHi": f"{band[1]:.0f}", "RgMed": f"{rg[0]:.0f}", "RgHi": f"{rg[1]:.0f}", "RgObs": f"{tci.max() - tci.min():.0f}", "Outside": f"{100 * ((tci < band[0]) | (tci > band[1])).mean():.0f}",
       **{f"T{n}": f"{q(tci, y):.0f}" for n, y in (("Six", "2006"), ("Seven", "2007"), ("Eight", "2008"), ("Nine", "2009"), ("Eighteen", "2018"), ("Twenty", "2020"), ("TwoThree", "2023"), ("TwoSix", "2026"))}, "Last": f"{tci.iloc[-1]:.0f}",
       "FJunSeven": f"{q(fast, '2007-06'):.0f}", "FDecSeven": f"{q(fast, '2007-12'):.0f}", "FDecEight": f"{q(fast, '2008-12'):.0f}", "SJunSeven": f"{q(tci, '2007-06'):.0f}", "SDecSeven": f"{q(tci, '2007-12'):.0f}", "SAugEight": f"{q(tci, '2008-08'):.0f}", "SDecEight": f"{q(tci, '2008-12'):.0f}",
       "FebTwenty": f"{tci.loc[:'2020-02-14'].iloc[-1]:.0f}", "AprTwenty": f"{q(tci, '2020-04'):.0f}", "RollCor": f"{tci.corr(roll):.2f}", "FastCor": f"{tci.corr(fast):.2f}"})
fig, ax = plt.subplots(figsize=(5.9, 2.8)); ax.axhspan(*band, color=GREY, alpha=0.25, lw=0); ax.plot(tci, color=NAVY, lw=1.3, label=f"TVP-VAR, $\\kappa={best[1]}$"); ax.plot(fast, color=GREY, lw=0.7, label="TVP-VAR, $\\kappa=0.97$"); ax.plot(roll.loc[weeks[0]:], color=AMBER, lw=0.9, label="Rolling VAR, 200 weeks")
ax.set_ylabel("Total connectedness index"); ax.legend(fontsize=7, ncol=3, loc="lower center"); ax.set_ylim(20, 90); fig.tight_layout(); fig.savefig("figures/case_index.pdf"); plt.show()

# %% [markdown]
# ## 4. Who transmits? (notes, Section 5.5)

# %%
ny = net.groupby(weeks.year).mean(); display(ny.loc[[1997, 2000, 2006, 2007, 2008, 2009, 2012, 2018, 2020, 2023, 2026]].round(0))
fin4 = net[["Banks", "Insur", "RlEst", "Fin"]].sum(axis=1); print("financial industries together, yearly", fin4.groupby(weeks.year).mean().round(0).to_dict()); print("share of weeks with positive NET", (net > 0).mean().round(2).to_dict())
fig, axs = plt.subplots(2, 4, figsize=(6.6, 3.0), sharex=True, sharey=True)
for ax, k in zip(axs.ravel(), NAMES):
    ax.fill_between(weeks, net[k], 0, where=net[k] > 0, color=NAVY, lw=0); ax.fill_between(weeks, net[k], 0, where=net[k] <= 0, color=AMBER, lw=0); ax.set_title(LONG[k], fontsize=8); ax.axhline(0, color="black", lw=0.4); ax.tick_params(labelsize=7); ax.set_xticks(pd.to_datetime(["2000", "2010", "2020"])); ax.set_xticklabels(["2000", "2010", "2020"])
axs[0, 0].set_ylabel("NET", fontsize=8); axs[1, 0].set_ylabel("NET", fontsize=8); fig.tight_layout(); fig.savefig("figures/case_net.pdf"); plt.show()

YEARS = (2006, 2008, 2020, 2023); ang = np.pi / 2 - 2 * np.pi * np.arange(K) / K; pos = np.column_stack([np.cos(ang), np.sin(ang)])
fig, axs = plt.subplots(1, 4, figsize=(6.9, 2.1))
for ax, y in zip(axs, YEARS):
    M = th[weeks.year == y].mean(0); t, _f, T_, N = indices(M); F = 100 * (M.T - M)                     # F[i, j] > 0: net flow from i to j
    pairs = sorted(((F[i, j], i, j) for i in range(K) for j in range(K) if F[i, j] > 0), reverse=True)[:10]
    for v, i, j in pairs:
        ax.annotate("", xy=pos[j] * 0.88, xytext=pos[i] * 0.88, arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.25 * v, mutation_scale=6))
    ax.scatter(*pos.T, s=1.1 * T_, color=[NAVY if n > 0 else AMBER for n in N], zorder=3)
    for k, p_ in zip(NAMES, pos):
        ax.text(*(1.36 * p_), k, ha="center", va="center", fontsize=6)
    ax.set_title(f"{y}: index {t:.0f}", fontsize=8); ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.5, 1.5); ax.axis("off"); ax.set_aspect("equal")
    print(y, "largest net flows", [(NAMES[i], NAMES[j], round(v, 1)) for v, i, j in pairs[:4]], "| NET", dict(zip(NAMES, N.round(0))))
fig.tight_layout(pad=0.3); fig.savefig("figures/case_network.pdf"); plt.show()
w10 = pd.read_excel("week11_data.xlsx", sheet_name="Week10").set_index("industry"); g = net.loc["2007":"2009"].mean(); r = lambda s: s.rank(ascending=False).astype(int)
cmp = pd.DataFrame({"MES": w10.mes, "dCoVaR": w10.dcovar, "NET": g[w10.index]}); display(cmp.round(2), cmp.apply(r)); sp = cmp.corr("spearman"); print(sp.round(2))
write("tables/case_compare.tex", "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{$\\mathit{MES}_{5\\%}$} & \\multicolumn{2}{c}{$\\Delta\\mathit{CoVaR}_{5\\%}$} & \\multicolumn{2}{c}{$\\mathit{NET}$} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nIndustry & Value & Rank & Value & Rank & Value & Rank \\\\\n\\midrule\n" + "\n".join(f"{LONG[k]} & {cmp.MES[k]:.2f} & {r(cmp.MES)[k]} & {cmp.dCoVaR[k]:.2f} & {r(cmp.dCoVaR)[k]} & ${cmp.NET[k]:.0f}$ & {r(cmp.NET)[k]} \\\\" for k in NAMES) + "\n\\bottomrule\n\\end{tabular}\n")
store({"NetBanksEight": f"{ny.loc[2008, 'Banks']:.0f}", "NetFinEight": f"{ny.loc[2008, 'Fin']:.0f}", "NetInsEight": f"{ny.loc[2008, 'Insur']:.0f}", "NetREEight": f"{ny.loc[2008, 'RlEst']:.0f}", "NetBanksSix": f"{ny.loc[2006, 'Banks']:.0f}", "NetFinSix": f"{ny.loc[2006, 'Fin']:.0f}", "FinFourMin": f"{fin4.min():.0f}", "PosBanks": f"{100 * (net.Banks > 0).mean():.0f}", "PosFin": f"{100 * (net.Fin > 0).mean():.0f}", "PosRE": f"{100 * (net.RlEst > 0).mean():.0f}",
       "SpMes": f"{sp.loc['NET', 'MES']:.2f}", "SpCov": f"{sp.loc['NET', 'dCoVaR']:.2f}"})

# %% [markdown]
# ## 5. Common shocks (notes, Section 5.6)
#
# We remove the common part of the volatilities by regressing each series on the log realised variance of the market, and repeat the analysis with the residuals.

# %%
E = np.column_stack([y - np.polyval(np.polyfit(m, y, 1), m) for y in Y.T]); print("R-squared of the regressions on market volatility", np.round(1 - E.var(0) / Y.var(0), 2))
AE, SE, _u, _c = ols_var(E); tce = indices(gfevd(AE, SE, H))[0]; be = tvp_var(E, *best); xt = table(*be[:2]); own = pd.Series([indices(x)[0] for x in xt], weeks); nete = pd.DataFrame([indices(x)[3] for x in xt], weeks, NAMES)
oy = own.groupby(weeks.year).mean(); print("constant VAR without the common part:", tce.round(1)); display(pd.DataFrame({"all": tci.groupby(weeks.year).mean(), "without common part": oy}).T.round(0)); print("NET without common part 2008", nete.loc["2008"].mean().round(0).to_dict())
fix = np.array([indices(gfevd(A0, S, H))[0] for S in fit[best][1]]); fixA = np.array([indices(gfevd([b[:, 1:]], S0, H))[0] for b in fit[best][0]])
print("only covariances change: correlation with the index", np.corrcoef(fix, tci)[0, 1].round(2), "std", fix.std().round(1), "| only coefficients change:", np.corrcoef(fixA, tci)[0, 1].round(2), "std", fixA.std().round(1), "| std of the index", tci.std().round(1))
store({"RsqLo": f"{100 * (1 - E.var(0) / Y.var(0)).min():.0f}", "RsqHi": f"{100 * (1 - E.var(0) / Y.var(0)).max():.0f}", "OwnC": f"{tce:.0f}", **{f"Own{n}": f"{oy[y]:.0f}" for n, y in (("Six", 2006), ("Seven", 2007), ("Eight", 2008), ("Nine", 2009), ("Eighteen", 2018), ("Twenty", 2020), ("TwoOne", 2021))},
       "CorSig": f"{np.corrcoef(fix, tci)[0, 1]:.2f}", "CorCoef": f"{np.corrcoef(fixA, tci)[0, 1]:.2f}", "SdSig": f"{fix.std():.1f}", "SdCoef": f"{fixA.std():.1f}", "SdTci": f"{tci.std():.1f}", "CorOwn": f"{own.corr(tci):.2f}"})
fig, ax = plt.subplots(figsize=(5.9, 2.4)); ax.plot(tci, color=NAVY, lw=1.2, label="Eight volatilities"); ax.plot(own, color=AMBER, lw=1.2, label="Without the common part"); ax.set_ylim(0, 90); ax.set_ylabel("Total index"); ax.legend(fontsize=7, loc="lower right", ncol=2); fig.tight_layout(); fig.savefig("figures/case_common.pdf"); plt.show()

# %% [markdown]
# ## 6. Does the index warn? (notes, Section 5.7)
#
# We regress the average log variance of the market over the next 13 and 26 weeks on the current index, without and with the average log variance of the last 4 and 26 weeks. The standard errors are Newey-West with as many lags as the horizon plus 13.

# %%
rows = []
for h in (13, 26):
    fut = m.rolling(h).mean().shift(-h); D = pd.DataFrame({"f": fut, "tci": (tci - tci.mean()) / tci.std(), "v4": m.rolling(4).mean(), "v26": m.rolling(26).mean()}).dropna()
    out = []
    for cols in (["tci"], ["v4", "v26"], ["tci", "v4", "v26"]):
        o = sm.OLS(D.f, sm.add_constant(D[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": h + 13}); out.append(o)
    a, b, c = out; rows.append(f"{h} & ${a.params['tci']:.2f}$ & (${a.tvalues['tci']:.1f}$) & {a.rsquared:.2f} & {b.rsquared:.2f} & ${c.params['tci']:.2f}$ & (${c.tvalues['tci']:.1f}$) & {c.rsquared:.2f} \\\\"); print(rows[-1])
    store({f"R{'A' if h == 13 else 'B'}{n}": v for n, v in (("alone", f"{a.rsquared:.2f}"), ("vol", f"{b.rsquared:.2f}"), ("both", f"{c.rsquared:.2f}"), ("t", f"{c.tvalues['tci']:.1f}"), ("tone", f"{a.tvalues['tci']:.1f}"))})
write("tables/case_warn.tex", "\\begin{tabular}{@{}cccccccc@{}}\n\\toprule\nHorizon & \\multicolumn{3}{c}{Index only} & Volatility only & \\multicolumn{3}{c}{Both} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\\cmidrule(l){6-8}\n(weeks) & Coefficient & ($t$) & $R^2$ & $R^2$ & Coefficient & ($t$) & $R^2$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("rank of the index at 9 October 2007 (peak of the market) among all earlier weeks:", (tci.loc[:"2007-10-05"] < tci.loc["2007-10-05"]).mean().round(2), tci.loc["2007-10-05"].round(1), "| at 14 February 2020:", (tci.loc[:"2020-02-14"] < tci.loc["2020-02-14"]).mean().round(2))
store({"PeakSeven": f"{100 * (tci.loc[:'2007-10-05'] < tci.loc['2007-10-05']).mean():.0f}", "PeakTwenty": f"{100 * (tci.loc[:'2020-02-14'] < tci.loc['2020-02-14']).mean():.0f}"})

# %% [markdown]
# ## 7. Check of the problem set data and numbers for the notes

# %%
p3 = pd.read_excel("week11_data.xlsx", sheet_name="P3_net")
for d, x in p3.groupby("date"):
    assert np.allclose(x.theta.values.reshape(K, K), TH[(0.99, 0.99)][weeks.get_loc(d)] if (0.99, 0.99) in TH else table(*[z[[weeks.get_loc(d)]] for z in fit[(0.99, 0.99)][:2]])[0], atol=2e-6)
assert all(k.isalpha() for k in numbers), [k for k in numbers if not k.isalpha()]
write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items()))
print(len(numbers), "macros written")
for k, v in numbers.items():
    print(f"{k:14s} {v}")

# %% [markdown]
# ## 8. Discussion
#
# 1. Would the index have warned a supervisor in 2007?
# 2. Which information would you add to separate contagion from common exposure?
# 3. The index depends on the choice of the eight industries. How would you choose the members of the system?
#
# **Extension.** Repeat the analysis with returns instead of volatilities, or add the bond market as a ninth variable.
