# %% [markdown]
# # Do long and short interest rates move together?
#
# **Empirical Methods in Finance II. Week 2: Vector Error-Correction Models**
#
# This notebook accompanies Chapter 5 of the lecture notes and produces every number, table and figure in it.
#
# A bank borrows short and lends long, so its margin depends on the spread between long and short rates. It asks whether an unusually narrow spread can be expected to widen, how fast, and which of the two rates will move. We estimate a vector error-correction model (VECM) on US data from 1952 to 2025.
#
# The steps follow the notes: the Johansen test (Chapter 3), the VECM and its adjustment coefficients (Chapters 1 and 2), and impulse responses and forecasts (Chapter 4).

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels
from scipy.stats import chi2
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

SEED = 20270202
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
# The sheet `Case` contains the yield on long-term US government bonds and the Treasury bill rate, in percent per year, at the end of each month. The data are real (Amit Goyal's file, updated to 2025).

# %%
data = pd.read_excel("week02_data.xlsx", sheet_name="Case", parse_dates=["month"]).set_index("month")
data["spread"] = data["long"] - data["short"]
print(data.shape); display(data.head(3)); display(data.describe().round(2))

fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
ax[0].plot(data["long"], color=NAVY, lw=1.0, label="Long"); ax[0].plot(data["short"], color=AMBER, lw=1.0, label="Short")
ax[0].set_ylabel("% per year"); ax[0].legend(fontsize=7.5)
ax[1].plot(data["spread"], color=NAVY, lw=0.9); ax[1].axhline(data["spread"].mean(), color=GREY, ls="--", lw=0.9)
ax[1].set_ylabel("Spread (percentage points)")
for a in ax:
    a.set_xlabel("Year"); a.set_xticks(pd.to_datetime(["1960", "1980", "2000", "2020"]), ["1960", "1980", "2000", "2020"])
fig.tight_layout(); fig.savefig("figures/case_rates.pdf"); plt.show()

last = data.iloc[-1]
store({"CaseT": f"{len(data)}", "SpreadMean": f"{data['spread'].mean():.2f}", "SpreadSd": f"{data['spread'].std():.2f}",
       "SpreadMin": f"{data['spread'].min():.1f}", "SpreadMinDate": data["spread"].idxmin().strftime("%B %Y"),
       "SpreadMax": f"{data['spread'].max():.1f}", "SpreadMaxDate": data["spread"].idxmax().strftime("%B %Y"),
       "LongLast": f"{last['long']:.2f}", "ShortLast": f"{last['short']:.2f}", "SpreadLast": f"{last['spread']:.2f}"})

# %% [markdown]
# ## 2. The Johansen test (notes, Section 5.3)
#
# The function `johansen` follows Chapter 3: it removes the lagged changes from $\Delta\mathbf y_t$ and $\mathbf y_{t-1}$ by regression, and computes the squared canonical correlations between the two sets of residuals. Interest rates have no linear trend, so the constant is placed **inside** the long-run relation. The alternative, a constant outside the relation, is reported as a check and compared with `statsmodels`.

# %%
CRIT = {"restricted": {1: (9.16, 9.16), 2: (20.26, 15.89)}, "unrestricted": {1: (3.84, 3.84), 2: (15.49, 14.26)}}


def design(y, lags, case):
    """Changes, lagged levels (with a constant if restricted) and short-run regressors."""
    y = np.asarray(y, float)
    dy = np.diff(y, axis=0)
    rows = np.arange(lags, len(dy))
    level = y[rows]
    short = [dy[rows - j] for j in range(1, lags + 1)]
    if case == "restricted":
        level = np.column_stack([level, np.ones(len(rows))])
    else:
        short.append(np.ones((len(rows), 1)))
    return dy[rows], level, np.column_stack(short) if short else np.empty((len(rows), 0))


def residuals(a, z):
    return a - z @ np.linalg.lstsq(z, a, rcond=None)[0] if z.shape[1] else a


def johansen(y, lags, case="restricted"):
    """Squared canonical correlations, trace and maximum statistics, first vector (first element 1)."""
    dy, level, short = design(y, lags, case)
    r0, r1 = residuals(dy, short), residuals(level, short)
    n, k = dy.shape
    s00, s01, s11 = r0.T @ r0 / n, r0.T @ r1 / n, r1.T @ r1 / n
    val, vec = np.linalg.eig(np.linalg.solve(s11, s01.T) @ np.linalg.solve(s00, s01))
    order = np.argsort(val.real)[::-1]
    r2, vec = val.real[order][:k], vec.real[:, order]
    stat = -n * np.log(1 - r2)
    return {"r2": r2, "trace": np.cumsum(stat[::-1])[::-1], "max": stat, "b": vec[:, 0] / vec[0, 0], "n": n}


rates = data[["long", "short"]]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    check, ref = johansen(rates, 2, "unrestricted"), coint_johansen(rates.values, 0, 2)
assert np.allclose(check["trace"], ref.trace_stat, rtol=1e-6)
print("trace statistics agree with statsmodels")

# %% [markdown]
# The number of lagged changes matters. We compute the Bayesian and the Akaike criterion for the VAR in levels on a common sample, with at most 18 lags, and report the test for several choices.

# %%
def var_criteria(y, max_p=18):
    """BIC and AIC of a VAR(p) in levels with a constant, common sample."""
    y = np.asarray(y, float)
    n, k = len(y) - max_p, y.shape[1]
    out = {}
    for p in range(1, max_p + 1):
        z = np.column_stack([y[max_p - j:len(y) - j] for j in range(1, p + 1)] + [np.ones(n)])
        e = residuals(y[max_p:], z)
        ld = np.linalg.slogdet(e.T @ e / n)[1]
        out[p] = (ld + np.log(n) * k * z.shape[1] / n, ld + 2 * k * z.shape[1] / n)
    t = pd.DataFrame(out, index=["BIC", "AIC"]).T
    return t["BIC"].idxmin(), t["AIC"].idxmin()


bic, aic = var_criteria(rates)
print("VAR order: BIC", bic, "| AIC", aic)
LAGS = 2                                  # lagged changes in the main specification
rows = []
for lags in (1, 2, 6, 12):
    r, u = johansen(rates, lags), johansen(rates, lags, "unrestricted")
    star = lambda s, c: f"{s:.1f}" + ("*" if s > c else "")
    rows.append(f"{lags} & {r['r2'][0]:.3f} & {r['r2'][1]:.3f} & " + " & ".join(
        star(r[s][j], CRIT["restricted"][2 - j][i]) for i, s in enumerate(("trace", "max")) for j in (0, 1))
        + " & " + " & ".join(star(u["trace"][j], CRIT["unrestricted"][2 - j][0]) for j in (0, 1)) + r" \\")
    print(rows[-1], " vector", r["b"].round(3))
write("tables/case_johansen.tex", r"""\begin{tabular}{@{}ccccccccc@{}}
\toprule
 & & & \multicolumn{4}{c}{Constant inside the relation} & \multicolumn{2}{c}{Constant outside} \\
\cmidrule(lr){4-7}\cmidrule(l){8-9}
Lagged & & & \multicolumn{2}{c}{Trace} & \multicolumn{2}{c}{Maximum} & \multicolumn{2}{c}{Trace} \\
changes & $\hat r_1^2$ & $\hat r_2^2$ & $m=0$ & $m=1$ & $m=0$ & $m=1$ & $m=0$ & $m=1$ \\
\midrule
""" + "\n".join(rows) + "\n\\midrule\n5\\% value & & & 20.26 & 9.16 & 15.89 & 9.16 & 15.49 & 3.84 \\\\\n\\bottomrule\n\\end{tabular}\n")
main = johansen(rates, LAGS)
store({"BicP": f"{bic}", "AicP": f"{aic}", "TraceZero": f"{main['trace'][0]:.1f}", "TraceOne": f"{main['trace'][1]:.1f}",
       "JohN": f"{main['n']}"})

# %% [markdown]
# ## 3. The VECM (notes, Section 5.4)
#
# With $m=1$ the estimated cointegrating vector is given by the first canonical direction. The other parameters follow by OLS of $\Delta\mathbf y_t$ on $\hat e_{t-1}$ and the lagged changes. We report conventional and heteroskedasticity-robust (White) $t$ statistics, because the volatility of interest rates changed strongly over time.

# %%
def vecm(y, lags, b=None):
    """VECM with one relation and the constant inside it; b=(1,-b,-a) is estimated if not given."""
    dy, level, short = design(y, lags, "restricted")
    b = johansen(y, lags)["b"] if b is None else np.asarray(b, float)
    X = np.column_stack([level @ b, short])
    XtXi = np.linalg.inv(X.T @ X)
    coef = XtXi @ X.T @ dy
    e = dy - X @ coef
    n, q = X.shape
    se = np.sqrt(np.outer(np.diag(XtXi), (e ** 2).sum(0) / (n - q)))
    rob = np.column_stack([np.sqrt(np.diag(XtXi @ (X.T * e[:, i] ** 2) @ X @ XtXi) * n / (n - q)) for i in range(dy.shape[1])])
    k = dy.shape[1]
    return {"b": b, "gamma": coef[0], "Gamma": [coef[1 + k * j:1 + k * (j + 1)].T for j in range(lags)],
            "t": coef / se, "trob": coef / rob, "coef": coef, "Sigma": e.T @ e / n, "resid": e, "n": n,
            "R2": 1 - (e ** 2).sum(0) / ((dy - dy.mean(0)) ** 2).sum(0)}


fit = vecm(rates, LAGS)
sm = VECM(rates.values, k_ar_diff=LAGS, coint_rank=1, deterministic="ci").fit()
assert np.allclose(sm.alpha.ravel(), fit["gamma"], atol=1e-4)
print("VECM agrees with statsmodels")
se_b = sm.stderr_beta.ravel()[1]
print("long-run relation: long =", round(-fit["b"][2], 2), "+", round(-fit["b"][1], 3), "short  (s.e.", round(se_b, 3), ")")
print("gamma", fit["gamma"].round(4), "t", fit["t"][0].round(2), "robust t", fit["trob"][0].round(2), "R2", fit["R2"].round(3))
print("persistence of the deviation 1+b'gamma =", round(1 + fit["b"][:2] @ fit["gamma"], 3))

def lr_slope_one(y, lags):
    """LR test of b=1 (notes, Chapter 4): the levels enter only through the spread and a constant."""
    dy, level, short = design(y, lags, "restricted")
    r0, r1 = residuals(dy, short), residuals(level @ np.array([[1.0, 0], [-1, 0], [0, 1]]), short)
    n = len(dy)
    s00, s01, s11 = r0.T @ r0 / n, r0.T @ r1 / n, r1.T @ r1 / n
    r2 = np.linalg.eigvals(np.linalg.solve(s11, s01.T) @ np.linalg.solve(s00, s01)).real.max()
    return n * np.log((1 - r2) / (1 - johansen(y, lags)["r2"][0]))


lr = lr_slope_one(rates, LAGS)
print("LR test of b=1:", round(lr, 2), "p-value", round(chi2.sf(lr, 1), 3))
store({"LrB": f"{lr:.2f}", "LrBp": f"{chi2.sf(lr, 1):.2f}"})

names = [r"$\hat e_{t-1}$", r"$\Delta\text{long}_{t-1}$", r"$\Delta\text{short}_{t-1}$", r"$\Delta\text{long}_{t-2}$", r"$\Delta\text{short}_{t-2}$"]
write("tables/case_vecm.tex", r"""\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{3}{c}{$\Delta\text{long}_t$} & \multicolumn{3}{c}{$\Delta\text{short}_t$} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Regressor & Coefficient & $t$ & Robust $t$ & Coefficient & $t$ & Robust $t$ \\
\midrule
""" + "\n".join(f"{nm} & " + " & ".join(f"${fit['coef'][i, j]:.3f}$ & ${fit['t'][i, j]:.2f}$ & ${fit['trob'][i, j]:.2f}$" for j in (0, 1)) + r" \\"
                for i, nm in enumerate(names)) + "\n\\midrule\n" + f"$R^2$ & {fit['R2'][0]:.3f} & & & {fit['R2'][1]:.3f} & & \\\\" + "\n\\bottomrule\n\\end{tabular}\n")
rho_u = fit["Sigma"][0, 1] / np.sqrt(fit["Sigma"][0, 0] * fit["Sigma"][1, 1])
store({"BHat": f"{-fit['b'][1]:.2f}", "AHat": f"{-fit['b'][2]:.2f}", "BSe": f"{se_b:.2f}",
       "BTone": f"{(-fit['b'][1] - 1) / se_b:.2f}",
       "GamLong": f"{fit['gamma'][0]:.3f}", "GamShort": f"{fit['gamma'][1]:.3f}",
       "GamLongAbs": f"{abs(fit['gamma'][0]):.3f}",
       "GamLongT": f"{fit['trob'][0, 0]:.2f}", "GamShortT": f"{fit['trob'][0, 1]:.2f}",
       "GamLongTc": f"{fit['t'][0, 0]:.2f}", "GamShortTc": f"{fit['t'][0, 1]:.2f}",
       "RhoDev": f"{1 + fit['b'][:2] @ fit['gamma']:.3f}", "ResidCorr": f"{rho_u:.2f}",
       "RsqLong": f"{100 * fit['R2'][0]:.1f}", "RsqShort": f"{100 * fit['R2'][1]:.1f}"})

# %% [markdown]
# ## 4. Subperiods (notes, Section 5.4)

# %%
rows = []
for first, end, code in (("1952", "2025", "All"), ("1952", "1989", "Early"), ("1990", "2025", "Late")):
    s = rates.loc[first:end]
    j, f = johansen(s, LAGS), vecm(s, LAGS, b=[1, -1, -data.loc[first:end, "spread"].mean()])
    g, tr = f["gamma"], f["trob"][0]
    rho = 1 + g[0] - g[1]
    rows.append(f"{first}--{end} & {len(s)} & {j['trace'][0]:.1f}{'*' if j['trace'][0] > 20.26 else ''} & "
                f"{j['trace'][1]:.1f}{'*' if j['trace'][1] > 9.16 else ''} & ${g[0]:.3f}$ & ${tr[0]:.2f}$ & ${g[1]:.3f}$ & ${tr[1]:.2f}$ & {rho:.3f} \\\\")
    store({f"Sub{code}Trace": f"{j['trace'][0]:.1f}", f"Sub{code}Gl": f"{g[0]:.3f}", f"Sub{code}Gs": f"{g[1]:.3f}",
           f"Sub{code}Tl": f"{tr[0]:.2f}", f"Sub{code}Ts": f"{tr[1]:.2f}", f"Sub{code}Rho": f"{rho:.3f}"})
    print(rows[-1])
write("tables/case_sub.tex", r"""\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & & \multicolumn{2}{c}{Trace test} & \multicolumn{2}{c}{Long rate} & \multicolumn{2}{c}{Short rate} & \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Sample & $T$ & $m=0$ & $m=1$ & $\hat\gamma_1$ & Robust $t$ & $\hat\gamma_2$ & Robust $t$ & $1+\mathbf b'\hat{\boldsymbol\gamma}$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# %% [markdown]
# ## 5. Impulse responses (notes, Section 5.5)
#
# We convert the VECM into a VAR in levels and compute the response matrices $\Phi_h$ by recursion. The experiment raises the short rate by one percentage point and leaves the long rate unchanged, so that the spread falls by one point. The bands come from a wild bootstrap with 1,000 replications: each residual vector is multiplied by $+1$ or $-1$ at random, which preserves the changing volatility and the correlation between the two equations.

# %%
def to_var(f):
    """Matrices A_1,...,A_p of the VAR in levels (notes, Chapter 4)."""
    k, L = len(f["gamma"]), len(f["Gamma"])
    Pi, G = np.outer(f["gamma"], f["b"][:k]), f["Gamma"]
    A = [np.eye(k) + Pi + (G[0] if L else 0)]
    A += [G[j] - G[j - 1] for j in range(1, L)]
    return A + ([-G[-1]] if L else [])


def responses(A, H):
    """Phi_0,...,Phi_H by the recursion of Chapter 4."""
    k = A[0].shape[0]
    Phi = [np.eye(k)]
    for h in range(1, H + 1):
        Phi.append(sum(Phi[h - j] @ A[j - 1] for j in range(1, min(h, len(A)) + 1)))
    return np.array(Phi)


def wild_paths(y, f, n_rep, rng):
    """Simulate n_rep samples from the estimated VECM with sign-flipped residuals."""
    y = np.asarray(y, float)
    A, p = to_var(f), len(to_var(f))
    c = f["gamma"] * f["b"][2]
    sim = np.repeat(y[None, :p].copy(), n_rep, axis=0)
    sim = np.concatenate([sim, np.zeros((n_rep, len(y) - p, 2))], axis=1)
    flips = rng.choice([-1.0, 1.0], size=(n_rep, len(y) - p, 1))
    for t in range(p, len(y)):
        sim[:, t] = c + sum(sim[:, t - j - 1] @ A[j].T for j in range(p)) + flips[:, t - p] * f["resid"][t - p]
    return sim


H = 60
Phi = responses(to_var(fit), H)
point = Phi[:, :, 1]                               # response to a one-point rise in the short rate
point = np.column_stack([point, point[:, 0] - point[:, 1]])
rng = np.random.default_rng(SEED)
boot = []
for s in wild_paths(rates, fit, 1000, rng):
    g = responses(to_var(vecm(s, LAGS)), H)[:, :, 1]
    boot.append(np.column_stack([g, g[:, 0] - g[:, 1]]))
low, high = np.quantile(boot, [0.05, 0.95], axis=0)

fig, ax = plt.subplots(1, 3, figsize=(6.4, 2.3), sharex=True)
for i, (a, title) in enumerate(zip(ax, ("Long rate", "Short rate", "Spread"))):
    a.fill_between(range(H + 1), low[:, i], high[:, i], color=NAVY, alpha=0.18, lw=0)
    a.plot(point[:, i], color=NAVY, lw=1.4); a.axhline(0, color=GREY, lw=0.8)
    a.set_title(title, fontsize=9); a.set_xlabel("Months")
ax[0].set_ylabel("Percentage points")
fig.tight_layout(); fig.savefig("figures/case_irf.pdf"); plt.show()

half = next(h for h in range(H + 1) if abs(point[h:, 2]).max() < 0.5 * abs(point[0, 2]))
perm = responses(to_var(fit), 2000)[-1][:, 1]
print("lowest spread response", point[:, 2].min().round(2), "at", point[:, 2].argmin(), "| half-life", half, "months | permanent", perm.round(2))
print(pd.DataFrame(point, columns=["long", "short", "spread"]).loc[[0, 1, 2, 3, 6, 12, 24, 36, 60]].round(2))
print("bands at 60:", low[60].round(2), high[60].round(2))
store({"IrfHalf": f"{half}", "IrfMin": f"{point[:, 2].min():.2f}", "IrfMinH": f"{point[:, 2].argmin()}",
       "IrfLongYear": f"{point[12, 0]:.2f}", "IrfShortYear": f"{point[12, 1]:.2f}", "IrfSpreadYear": f"{abs(point[12, 2]):.2f}",
       "IrfShortPeak": f"{point[:, 1].max():.2f}", "PermLong": f"{perm[0]:.2f}", "PermShort": f"{perm[1]:.2f}",
       "IrfLongLow": f"{low[60, 0]:.2f}", "IrfLongHigh": f"{high[60, 0]:.2f}",
       "IrfShortLow": f"{low[60, 1]:.2f}", "IrfShortHigh": f"{high[60, 1]:.2f}"})

# %% [markdown]
# ## 6. What happened after narrow spreads? (notes, Section 5.6)
#
# A simple check without a model: we sort months by the spread and record the average change of each rate over the following twelve months. The twelve-month windows overlap, so these averages contain far fewer independent observations than months. The table is descriptive.

# %%
future = pd.DataFrame({"spread0": data["spread"], "dlong": data["long"].shift(-12) - data["long"],
                       "dshort": data["short"].shift(-12) - data["short"]}).dropna()
future["dspread"] = future["dlong"] - future["dshort"]
groups = pd.cut(future["spread0"], [-np.inf, 0, 1.5, 3, np.inf], labels=["Below 0", "0 to 1.5", "1.5 to 3", "Above 3"])
table = future.groupby(groups, observed=True).agg(n=("spread0", "size"), s=("spread0", "mean"), dl=("dlong", "mean"), ds=("dshort", "mean"), dd=("dspread", "mean"))
print(table.round(2))
write("tables/case_after.tex", r"""\begin{tabular}{@{}lccccc@{}}
\toprule
 & & & \multicolumn{3}{c}{Average change over the next 12 months} \\
\cmidrule(l){4-6}
Spread today (pp) & Months & Mean spread & Long & Short & Spread \\
\midrule
""" + "\n".join(f"{g} & {int(r.n)} & ${r.s:.2f}$ & ${r.dl:.2f}$ & ${r.ds:.2f}$ & ${r.dd:.2f}$ \\\\" for g, r in table.iterrows())
      + "\n\\bottomrule\n\\end{tabular}\n")
store({"AfterN": f"{int(table.loc['Below 0', 'n'])}", "AfterLong": f"{table.loc['Below 0', 'dl']:.2f}",
       "AfterShort": f"{abs(table.loc['Below 0', 'ds']):.2f}", "AfterSpread": f"{table.loc['Below 0', 'dd']:.2f}"})

# %% [markdown]
# The model gives a forecast from the last observation, computed with $\hat{\mathbf y}_{T+h}=\hat{\mathbf c}+\sum_j \hat A_j\hat{\mathbf y}_{T+h-j}$.

# %%
A, c = to_var(fit), fit["gamma"] * fit["b"][2]
hist = [rates.values[-j] for j in range(1, len(A) + 1)]
fc = []
for _ in range(24):
    new = c + sum(a @ v for a, v in zip(A, hist))
    fc.append(new); hist = [new] + hist[:-1]
fc = np.array(fc)
print("forecast long, short, spread after 12 and 24 months:", [np.r_[fc[h - 1], fc[h - 1, 0] - fc[h - 1, 1]].round(2) for h in (12, 24)])
store({"FcSpreadOne": f"{fc[11, 0] - fc[11, 1]:.2f}", "FcSpreadTwo": f"{fc[23, 0] - fc[23, 1]:.2f}",
       "FcLongTwo": f"{fc[23, 0]:.2f}", "FcShortTwo": f"{fc[23, 1]:.2f}"})

# %% [markdown]
# ## 7. Numbers for the notes

# %%
assert all(k.isalpha() for k in numbers)
write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items()))
print(len(numbers), "macros written")
for k, v in numbers.items():
    print(f"{k:16s} {v}")

# %% [markdown]
# ## 8. Discussion
#
# 1. An interest rate cannot wander without limit. Is it reasonable to treat it as $I(1)$, and what would be different if it were stationary but very persistent?
# 2. The expectations hypothesis states that the long rate rises when the spread is large. Compare this with the sign of $\hat\gamma_1$.
# 3. Would you trust the model's forecast of the spread for a decision that the bank must take today? Use the results for 1990 to 2025.
#
# **Extension.** Repeat the analysis without the years 1979 to 1982, in which short rates were unusually volatile. Which conclusions depend on them?
