# %% [markdown]
# # Is the beta of banks stable?
#
# **Empirical Methods in Finance II. Week 3: Parameter Instability and Structural Breaks**
#
# This notebook accompanies Chapter 5 of the lecture notes and produces every number, table and figure in it.
#
# A regulator needs the cost of equity of US banks and uses the CAPM. The market beta must be estimated, and the result depends on the years included in the sample. We test whether the beta of the banking industry has been stable since 1963.
#
# The steps follow the notes: rolling estimates (Chapter 1), a Chow test at a date set in advance (Chapter 2), a test with an unknown date (Chapter 3) and the number of breaks (Chapter 4).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from scipy.stats import chi2, f as f_dist

SEED = 20270302
print("numpy", np.__version__, "| pandas", pd.__version__, "| statsmodels", statsmodels.__version__)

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
# The sheet `Case` contains monthly returns of the US banking industry and of the market, both in excess of the Treasury bill rate. The data are real (Kenneth R. French Data Library).

# %%
data = pd.read_excel("week03_data.xlsx", sheet_name="Case", parse_dates=["month"]).set_index("month")
print(data.shape); display(data.head(3)); display((100 * data).describe().round(2))
y, x = 100 * data["banks"].values, 100 * data["mkt_rf"].values      # percent per month
X = np.column_stack([np.ones(len(x)), x])
T, K = X.shape
month = lambda t: data.index[t - 1].strftime("%B %Y")               # name of observation t = 1,...,T

# %% [markdown]
# ## 2. Constant and rolling beta (notes, Section 5.3)

# %%
def ols(y, X):
    """OLS coefficients, residuals and the White (HC0) covariance matrix."""
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    return b, e, XtXi @ (X.T * e ** 2) @ X @ XtXi


b_all, e_all, V_all = ols(y, X)
assert np.allclose(b_all, sm.OLS(y, X).fit().params)
print("full sample: alpha", b_all[0].round(3), "beta", b_all[1].round(3), "robust s.e.", np.sqrt(V_all[1, 1]).round(3))

W = 60
roll = []
for t in range(W, T + 1):
    b, _, V = ols(y[t - W:t], X[t - W:t])
    roll.append((b[1], np.sqrt(V[1, 1])))
roll = pd.DataFrame(roll, columns=["beta", "se"], index=data.index[W - 1:])

fig, ax = plt.subplots(figsize=(5.8, 2.6))
ax.fill_between(roll.index, roll["beta"] - 1.96 * roll["se"], roll["beta"] + 1.96 * roll["se"], color=NAVY, alpha=0.18, lw=0)
ax.plot(roll["beta"], color=NAVY, lw=1.3, label="60-month window")
ax.axhline(b_all[1], color=AMBER, ls="--", lw=1.1, label="Full sample")
ax.set_ylabel("Beta of banks"); ax.set_xlabel("Last month of the window"); ax.legend(fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig("figures/case_rolling.pdf"); plt.show()

outside = ((roll["beta"] - 1.96 * roll["se"] > b_all[1]) | (roll["beta"] + 1.96 * roll["se"] < b_all[1])).mean()
store({"CaseT": f"{T}", "BetaAll": f"{b_all[1]:.2f}", "BetaAllSe": f"{np.sqrt(V_all[1, 1]):.2f}",
       "AlphaAll": f"{b_all[0]:.2f}", "RsqAll": f"{1 - e_all.var() / y.var():.2f}",
       "RollMin": f"{roll['beta'].min():.2f}", "RollMinDate": roll["beta"].idxmin().strftime("%B %Y"),
       "RollMax": f"{roll['beta'].max():.2f}", "RollMaxDate": roll["beta"].idxmax().strftime("%B %Y"),
       "RollLast": f"{roll['beta'].iloc[-1]:.2f}", "RollSe": f"{roll['se'].median():.2f}",
       "RollOutside": f"{100 * outside:.0f}"})
print(roll["beta"].describe().round(2)); print("share of windows whose interval excludes the full-sample beta:", round(outside, 2))

# %% [markdown]
# ## 3. A break at a known date (notes, Section 5.4)
#
# We set the break date before looking at the results: the failure of Lehman Brothers in September 2008. The first regime ends in August 2008. The Chow statistic assumes the same error variance in both regimes; the Wald statistic with White covariance matrices does not.

# %%
def split_stats(y, X, t):
    """Chow F and robust Wald statistics for a break after observation t (all coefficients)."""
    b1, e1, V1 = ols(y[:t], X[:t]); b2, e2, V2 = ols(y[t:], X[t:])
    e0 = ols(y, X)[1]
    rss = e1 @ e1 + e2 @ e2
    k = X.shape[1]
    F = ((e0 @ e0 - rss) / k) / (rss / (len(y) - 2 * k))
    d = b2 - b1
    return {"F": F, "W": d @ np.linalg.solve(V1 + V2, d), "b1": b1, "b2": b2,
            "tb": d[1] / np.sqrt(V1[1, 1] + V2[1, 1]), "s1": np.sqrt(e1 @ e1 / (t - k)), "s2": np.sqrt(e2 @ e2 / (len(y) - t - k))}


lehman = int((data.index <= "2008-08-31").sum())
c = split_stats(y, X, lehman)
pF, pW = f_dist.sf(c["F"], K, T - 2 * K), chi2.sf(c["W"], K)
print(f"Chow F={c['F']:.2f} (p={pF:.3f}) | robust W={c['W']:.2f} (p={pW:.3f}) | beta {c['b1'][1]:.2f} -> {c['b2'][1]:.2f}, robust t={c['tb']:.2f}")
store({"ChowF": f"{c['F']:.2f}", "ChowP": f"{pF:.3f}", "ChowW": f"{c['W']:.2f}", "ChowWp": f"{pW:.3f}",
       "ChowBa": f"{c['b1'][1]:.2f}", "ChowBb": f"{c['b2'][1]:.2f}", "ChowT": f"{c['tb']:.2f}",
       "ChowSa": f"{c['s1']:.1f}", "ChowSb": f"{c['s2']:.1f}"})

# %% [markdown]
# ## 4. A break at an unknown date (notes, Section 5.5)
#
# The statistics are computed for every admissible date, leaving out 15% of the sample at each end.

# %%
CRIT = 11.72                                              # 5% critical value of K x sup F for K=2, trimming 15%


def curve(y, X, trim=0.15):
    n = len(y)
    dates = np.arange(int(np.ceil(trim * n)), int(np.floor((1 - trim) * n)) + 1)
    s = [split_stats(y, X, t) for t in dates]
    return dates, X.shape[1] * np.array([v["F"] for v in s]), np.array([v["W"] for v in s])


dates, KF, Wr = curve(y, X)
fig, ax = plt.subplots(figsize=(5.8, 2.6))
ax.plot(data.index[dates - 1], KF, color=AMBER, lw=1.2, label=r"$K\times F(T_b)$, equal variances")
ax.plot(data.index[dates - 1], Wr, color=NAVY, lw=1.3, label="Robust Wald statistic")
ax.axhline(CRIT, color="black", ls="--", lw=0.9, label="5% critical value, unknown date")
ax.axhline(5.99, color=GREY, ls=":", lw=1.1, label="5% critical value, known date")
ax.set_ylim(0, 19); ax.set_xlabel("Last month of the first regime"); ax.set_ylabel("Statistic"); ax.legend(fontsize=7, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig("figures/case_curve.pdf"); plt.show()
print("sup KF", KF.max().round(1), month(dates[KF.argmax()]), "| sup W", Wr.max().round(1), month(dates[Wr.argmax()]))
store({"SupF": f"{KF.max():.1f}", "SupFdate": month(dates[KF.argmax()]), "SupW": f"{Wr.max():.1f}", "SupWdate": month(dates[Wr.argmax()])})

# %% [markdown]
# ## 5. Several breaks (notes, Section 5.6)
#
# The function `partition` finds the best break dates for each number of breaks by the dynamic programme of Chapter 4. The matrix `S[i, j]` holds the residual sum of squares of the observations $i+1,\dots,j$. Each regime must contain at least 15% of the sample.

# %%
def segment_rss(y, X, h):
    """RSS of every segment (i, j] with at least h observations; infinity otherwise."""
    n, k = X.shape
    Z = np.column_stack([X, y])
    M = np.concatenate([np.zeros((1, k + 1, k + 1)), np.cumsum(Z[:, :, None] * Z[:, None, :], axis=0)])
    S = np.full((n + 1, n + 1), np.inf)
    for i in range(n - h + 1):
        m = M[i + h:] - M[i]
        S[i, i + h:] = m[:, k, k] - (m[:, k, :k] * np.linalg.solve(m[:, :k, :k], m[:, :k, k][..., None])[..., 0]).sum(1)
    return S


def partition(S, max_breaks=4):
    """Minimum RSS and break dates for 0,...,max_breaks breaks."""
    n = len(S) - 1
    cost, back, out = S[0].copy(), [], [(S[0, n], [])]
    for m in range(1, max_breaks + 1):
        total = cost[:, None] + S                          # last regime starts after observation i
        arg = total.argmin(0)
        cost = total[arg, np.arange(n + 1)]; back.append(arg)
        d, j = [], n
        for a in back[::-1]:
            j = a[j]; d.append(int(j))
        out.append((cost[n], d[::-1]))
    return out


def bic(rss, m, n, k=2):
    return np.log(rss / n) + ((m + 1) * k + m) * np.log(n) / n


def describe(frame):
    """Best partitions of a sample with BIC and regime betas."""
    yy, xx = 100 * frame["banks"].values, 100 * frame["mkt_rf"].values
    ZZ = np.column_stack([np.ones(len(xx)), xx]); n = len(yy)
    rows = []
    for m, (rss, d) in enumerate(partition(segment_rss(yy, ZZ, int(0.15 * n)))):
        edges = [0] + d + [n]
        rows.append({"m": m, "rss": rss, "bic": bic(rss, m, n), "dates": [frame.index[t - 1].strftime("%b %Y") for t in d],
                     "betas": [ols(yy[a:b], ZZ[a:b])[0][1] for a, b in zip(edges, edges[1:])], "cuts": d})
    return rows


full, late = describe(data), describe(data.loc["1990":])
for name, res in (("1963-2026", full), ("1990-2026", late)):
    print(name)
    for r in res:
        print("  ", r["m"], round(r["rss"]), round(r["bic"], 4), r["dates"], np.round(r["betas"], 2))
lines = []
for name, res in ((f"Panel A: July 1963 to October 2026 ($T={T}$)", full), (f"Panel B: January 1990 to October 2026 ($T={len(data.loc['1990':])}$)", late)):
    best = min(range(4), key=lambda i: res[i]["bic"])
    lines.append(r"\multicolumn{5}{@{}l}{" + name + r"} \\")
    for r in res[:4]:
        lines.append(f"{r['m']} & {r['rss']:.0f} & {r['bic']:.4f}{'*' if r['m'] == best else chr(92) + 'phantom{*}'} & {'; '.join(r['dates']) or '--'} & "
                     + "; ".join(f"{b:.2f}" for b in r["betas"]) + r" \\")
write("tables/case_breaks.tex", r"""\begin{tabular}{@{}ccrll@{}}
\toprule
Breaks & RSS & BIC & Last month of each regime but the final one & Beta by regime \\
\midrule
""" + "\n".join(lines[:5]) + "\n\\addlinespace\n" + "\n".join(lines[5:]) + "\n\\bottomrule\n\\end{tabular}\n")
store({"BicBestFull": f"{min(full, key=lambda r: r['bic'])['m']}", "BicBestLate": f"{min(late, key=lambda r: r['bic'])['m']}",
       "TwoA": f"{full[2]['betas'][0]:.2f}", "TwoB": f"{full[2]['betas'][1]:.2f}", "TwoC": f"{full[2]['betas'][2]:.2f}",
       "BicGap": f"{full[2]['bic'] - full[0]['bic']:.4f}",
       "LateA": f"{late[2]['betas'][0]:.2f}", "LateB": f"{late[2]['betas'][1]:.2f}", "LateC": f"{late[2]['betas'][2]:.2f}"})

# %% [markdown]
# The date of a break is itself an estimate. Its 95% interval (Chapter 3) has the half-width $11.03\,\hat\sigma^2/\big(\hat\delta'\hat Q\hat\delta\big)$, with $\hat Q$ the average of $x_tx_t'$ in the two neighbouring regimes. It assumes constant variances and is therefore only a rough guide here.

# %%
def date_halfwidth(y, X, start, cut, end):
    """Half-width in months of the 95% interval for one break date between two neighbouring regimes."""
    b1, e1, _ = ols(y[start:cut], X[start:cut]); b2, e2, _ = ols(y[cut:end], X[cut:end])
    s2 = (e1 @ e1 + e2 @ e2) / (end - start - 2 * X.shape[1])
    return int(11.03 * s2 / np.mean((X[start:end] @ (b2 - b1)) ** 2)) + 1


cuts = [0] + full[2]["cuts"] + [T]
hw = [date_halfwidth(y, X, cuts[i], cuts[i + 1], cuts[i + 2]) for i in (0, 1)]
for h, c0 in zip(hw, cuts[1:3]):
    print(month(c0), "+/-", h, "months:", month(c0 - h), "to", month(c0 + h))
store({"HalfOne": f"{hw[0]}", "HalfTwo": f"{hw[1]}", "HalfOneA": month(cuts[1] - hw[0]), "HalfOneB": month(cuts[1] + hw[0])})

# %% [markdown]
# ## 6. Bootstrap tests (notes, Section 5.6)
#
# The critical values of Chapter 3 assume constant error variance or rely on a robust covariance matrix. As a check, and to test two breaks against none, we use the fixed-regressor bootstrap of Hansen (2000). The regressors stay as they are; the dependent variable is replaced by residuals multiplied by independent standard normal draws. These samples contain no break, but they keep the changing volatility of the data. The $p$-value is the share of samples whose statistic exceeds the one in the data.

# %%
def moment_inverse(X, h):
    """Inverse moment matrices of all segments (i, j]; reused in every bootstrap sample."""
    n, k = X.shape
    M = np.concatenate([np.zeros((1, k, k)), np.cumsum(X[:, :, None] * X[:, None, :], axis=0)])
    D = M[None, :, :, :] - M[:, None, :, :]
    ok = np.subtract.outer(np.arange(n + 1), np.arange(n + 1)).T >= h
    inv = np.zeros_like(D); inv[ok] = np.linalg.inv(D[ok])
    return inv, ok


def explained(y, X, inv, ok):
    """Explained sum of squares of all segments; -infinity where not admissible."""
    C = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X * y[:, None], axis=0)])
    a, b = (C[None, :, i] - C[:, None, i] for i in (0, 1))
    return np.where(ok, inv[..., 0, 0] * a * a + 2 * inv[..., 0, 1] * a * b + inv[..., 1, 1] * b * b, -np.inf)


def sup_stats(y, X, inv, ok):
    """F statistics for the best single break and the best pair of breaks, against no break."""
    n, k = X.shape
    E, tss = explained(y, X, inv, ok), y @ y
    rss0, one = tss - E[0, n], E[0] + E[:, n]
    two = (E[0][:, None] + E).max(0) + E[:, n]
    r1, r2 = tss - one.max(), tss - two.max()
    return ((rss0 - r1) / k) / (r1 / (n - 2 * k)), ((rss0 - r2) / (2 * k)) / (r2 / (n - 3 * k))


def bootstrap(frame, cuts, n_rep=999, seed=SEED):
    """Fixed-regressor bootstrap p-values of both statistics; residuals from the model with `cuts`."""
    yy, xx = 100 * frame["banks"].values, 100 * frame["mkt_rf"].values
    ZZ = np.column_stack([np.ones(len(xx)), xx]); n = len(yy)
    inv, ok = moment_inverse(ZZ, int(0.15 * n))
    edges = [0] + cuts + [n]
    e = np.concatenate([ols(yy[a:b], ZZ[a:b])[1] for a, b in zip(edges, edges[1:])])
    rng = np.random.default_rng(seed)
    stat = np.array(sup_stats(yy, ZZ, inv, ok))
    sim = np.array([sup_stats(e * rng.standard_normal(n), ZZ, inv, ok) for _ in range(n_rep)])
    return stat, (1 + (sim >= stat).sum(0)) / (n_rep + 1), np.quantile(sim, 0.95, axis=0)


for code, frame, res in (("Full", data, full), ("Late", data.loc["1990":], late)):
    stat, p, q = bootstrap(frame, res[2]["cuts"])
    print(code, "F(1), F(2):", stat.round(2), "p-values", p.round(3), "5% values", q.round(2))
    store({f"BootFone{code}": f"{stat[0]:.2f}", f"BootFtwo{code}": f"{stat[1]:.2f}",
           f"BootPone{code}": f"{p[0]:.3f}", f"BootPtwo{code}": f"{p[1]:.3f}"})
assert np.isclose(2 * sup_stats(y, X, *moment_inverse(X, int(0.15 * T)))[0], KF.max(), rtol=0.01)

# %% [markdown]
# ## 7. What it means for the cost of equity (notes, Section 5.7)
#
# With an assumed equity premium of 5% per year, the cost of equity in excess of the risk-free rate is $5\%\times\hat\beta$.

# %%
fig, ax = plt.subplots(figsize=(5.8, 2.6))
ax.plot(roll["beta"], color=GREY, lw=1.0, label="60-month window")
for res, first, color, label in ((full, "1963-07-31", NAVY, "Two breaks, 1963–2026"), (late, "1990-01-31", AMBER, "Two breaks, 1990–2026")):
    idx = data.loc[first:].index
    edges = [0] + res[2]["cuts"] + [len(idx)]
    path = np.concatenate([np.full(b - a, v) for a, b, v in zip(edges, edges[1:], res[2]["betas"])])
    ax.step(idx, path, color=color, lw=1.5, label=label)
ax.axhline(b_all[1], color="black", ls="--", lw=0.8, label="Full sample")
ax.set_ylabel("Beta of banks"); ax.set_xlabel("Year"); ax.legend(fontsize=7, loc="upper left", ncol=2); ax.set_ylim(0.4, 2.0)
fig.tight_layout(); fig.savefig("figures/case_regimes.pdf"); plt.show()
store({"CoeAll": f"{5 * b_all[1]:.1f}", "CoeMin": f"{5 * roll['beta'].min():.1f}", "CoeMax": f"{5 * roll['beta'].max():.1f}",
       "CoeLast": f"{5 * roll['beta'].iloc[-1]:.1f}", "CoeLate": f"{5 * late[2]['betas'][2]:.1f}"})

# %% [markdown]
# ## 8. Numbers for the notes

# %%
assert all(k.isalpha() for k in numbers)
write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items()))
print(len(numbers), "macros written")
for k, v in numbers.items():
    print(f"{k:14s} {v}")

# %% [markdown]
# ## 9. Discussion
#
# 1. Did the risk of the banks' business change, or their leverage? Which data would allow you to separate the two?
# 2. The conclusion depends on whether the sample starts in 1963 or in 1990. Is it legitimate to choose the start after seeing the rolling betas?
# 3. Which beta should enter a cost of equity that is used today?
#
# **Extension.** Repeat the analysis for a window of 36 and of 120 months. Which features of the rolling beta survive?
