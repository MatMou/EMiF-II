# %% [markdown]
# # How did the beta of banks evolve through crises?
#
# **Empirical Methods in Finance II. Week 5: Time-Varying Parameter Models I: Univariate**
#
# This notebook accompanies Chapter 5 of the lecture notes and produces every number, table and figure in it.
#
# In Week 3, a regulator found that the market beta of US banks was not constant, but that no model with breaks described it well. We now let beta change every month and use the Kalman filter of Week 4 to follow it.
#
# The steps follow the notes: the model (Chapter 1), the filter (Chapter 2), maximum likelihood and the test of constancy (Chapter 3), forgetting factors and the comparison of methods (Chapter 4).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from scipy.optimize import minimize

print("numpy", np.__version__, "| pandas", pd.__version__, "| statsmodels", statsmodels.__version__)

SEED = 20270502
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
# The sheet `Case` contains monthly excess returns of the US banking industry and of the market since July 1963 (real data, Kenneth R. French Data Library). We work in percent.

# %%
data = pd.read_excel("week05_data.xlsx", sheet_name="Case", parse_dates=["month"]).set_index("month")
y, x = 100 * data["banks"].values, 100 * data["mkt_rf"].values
X = np.column_stack([np.ones(len(x)), x])
T = len(y)
print(data.shape, data.index[0].date(), data.index[-1].date()); display((100 * data).describe().round(2))
store({"CaseT": f"{T}"})

# %% [markdown]
# ## 2. The filter for a regression (notes, Chapter 2)
#
# The state is $\boldsymbol\beta_t=(\alpha_t,\beta_t)'$ and the regressors play the role of $Z_t$. The function accepts either a covariance matrix $Q$ or a forgetting factor $\lambda$. The first two observations determine the starting values and are left out of the likelihood.

# %%
def tvp_filter(y, X, R, Q=None, lam=None):
    """Kalman filter for y_t = x_t' b_t + e_t. R may be a number or one variance per period."""
    n, k = X.shape
    R = np.broadcast_to(R, n)
    b, P = np.zeros(k), 1e6 * np.eye(k)
    out = {"b": np.empty((n, k)), "P": np.empty((n, k, k)), "Pp": np.empty((n, k, k)), "v": np.empty(n), "F": np.empty(n)}
    for t in range(n):
        Pp = P / lam if lam else P + Q
        Px = Pp @ X[t]
        F = X[t] @ Px + R[t]
        v = y[t] - X[t] @ b
        b, P = b + Px * v / F, Pp - np.outer(Px, Px) / F
        out["b"][t], out["P"][t], out["Pp"][t], out["v"][t], out["F"][t] = b, P, Pp, v, F
    v, F = out["v"][k:], out["F"][k:]
    out["loglik"] = -0.5 * np.sum(np.log(2 * np.pi * F) + v ** 2 / F)
    return out


def smoother(f):
    """Fixed-interval smoother for random-walk coefficients."""
    s, S = f["b"].copy(), f["P"].copy()
    for t in range(len(s) - 2, -1, -1):
        J = f["P"][t] @ np.linalg.inv(f["Pp"][t + 1])
        s[t] += J @ (s[t + 1] - f["b"][t])
        S[t] += J @ (S[t + 1] - f["Pp"][t + 1]) @ J.T
    return s, S


# With Q = 0 the last filtered estimate must equal OLS
ols = sm.OLS(y, X).fit()
rls = tvp_filter(y, X, 1.0, Q=np.zeros((2, 2)))
assert np.allclose(rls["b"][-1], ols.params, atol=1e-5)
print("OLS", ols.params.round(3), "= last recursive estimate", rls["b"][-1].round(3))

# %% [markdown]
# ## 3. Maximum likelihood (notes, Section 5.3)
#
# We estimate three models: constant coefficients, a random-walk beta with constant alpha, and random walks for both. The search uses logarithms of the variances.

# %%
def fit(y, X, start, both=False, h=None):
    """Maximum likelihood. Parameters: log variances of the error, of beta and (if both) of alpha. h: relative error variances."""
    scale = 1.0 if h is None else h
    def neg(p):
        return -tvp_filter(y, X, np.exp(p[0]) * scale, Q=np.diag([np.exp(p[2]) if both else 0.0, np.exp(p[1])]))["loglik"]
    r = minimize(neg, start, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5})
    return r.x, -r.fun, neg


def hessian(f, p, h=1e-2):
    k = len(p); H = np.empty((k, k)); E = h * np.eye(k)
    for i in range(k):
        for j in range(k):
            H[i, j] = (f(p + E[i] + E[j]) - f(p + E[i] - E[j]) - f(p - E[i] + E[j]) + f(p - E[i] - E[j])) / (4 * h * h)
    return H


def constant_loglik(y, X):
    """Likelihood with Q = 0. The error variance has a closed form."""
    f = tvp_filter(y, X, 1.0, Q=np.zeros((2, 2)))
    v, F = f["v"][2:], f["F"][2:]
    s2 = np.mean(v ** 2 / F)
    return s2, tvp_filter(y, X, s2, Q=np.zeros((2, 2)))["loglik"]


s2_0, ll0 = constant_loglik(y, X)
p1, ll1, neg1 = fit(y, X, [2.4, -5.0])
p2, ll2, _ = fit(y, X, [2.4, -5.0, -4.0], both=True)
cov = np.linalg.inv(hessian(neg1, p1))
sd_e, sd_b = np.exp(p1 / 2); se_e, se_b = np.sqrt(np.diag(cov)) * np.exp(p1 / 2) / 2
LR = 2 * (ll1 - ll0)
print(f"constant: sigma {np.sqrt(s2_0):.3f}, loglik {ll0:.2f}")
print(f"beta varies: sigma {sd_e:.3f} ({se_e:.3f}), sd of beta shock {sd_b:.4f} ({se_b:.4f}), loglik {ll1:.2f}, LR {LR:.1f}")
print(f"both vary: sigma {np.exp(p2[0] / 2):.3f}, beta {np.exp(p2[1] / 2):.4f}, alpha {np.exp(p2[2] / 2):.6f}, loglik {ll2:.2f}")

# %% [markdown]
# ## 4. Is beta constant? A simulated test (notes, Section 5.3)
#
# The hypothesis of a constant beta lies on the boundary of the parameter space, and the volatility of the errors changes over time. We therefore simulate the distribution of $LR$ under constancy, as in Week 3: the regressors are kept, and the errors are the OLS residuals multiplied by independent standard normal draws. The gains of the filter do not depend on $y$, so all samples can be filtered together for each value on a grid.

# %%
def lr_many(Y, X, grid):
    """LR statistic for many samples (columns of Y) with the same regressors; grid of ratios Q_beta / sigma^2."""
    n, m = Y.shape
    ll = []
    for q in grid:
        b, P = np.zeros((2, m)), 1e6 * np.eye(2)
        ss, lf = np.zeros(m), 0.0
        for t in range(n):
            Pp = P + np.diag([0.0, q])
            Px = Pp @ X[t]; F = X[t] @ Px + 1
            v = Y[t] - X[t] @ b
            b = b + np.outer(Px / F, v); P = Pp - np.outer(Px, Px) / F
            if t >= 2:
                ss += v ** 2 / F; lf += np.log(F)
        ll.append(-0.5 * ((n - 2) * np.log(ss / (n - 2)) + lf))
    ll = np.array(ll)
    return 2 * (ll.max(0) - ll[0]), ll.argmax(0) == 0


grid = np.concatenate([[0.0], np.geomspace(1e-6, 3e-2, 30)])
check, _ = lr_many(y[:, None], X, grid)
print("LR on the grid", check.round(2), "against", round(LR, 2))
rng = np.random.default_rng(SEED)
REPS = 1999
wild = ols.fittedvalues[:, None] + ols.resid[:, None] * rng.standard_normal((T, REPS))
homo = ols.fittedvalues[:, None] + np.sqrt(ols.scale) * rng.standard_normal((T, REPS))
sim = {name: lr_many(Y, X, grid) for name, Y in (("wild", wild), ("homo", homo))}
crit = {k: np.quantile(v[0], 0.95) for k, v in sim.items()}
pval = {k: (1 + (v[0] >= LR).sum()) / (REPS + 1) for k, v in sim.items()}
print("5% critical values", {k: round(v, 2) for k, v in crit.items()}, "p-values", pval, "| share of zeros under constancy", sim["wild"][1].mean().round(2))

# %% [markdown]
# ## 5. Changing volatility (notes, Section 5.3)
#
# A constant error variance is a poor description of returns. We estimate a slowly changing variance with an EWMA of the squared prediction errors (decay 0.94), use it as the relative size of $R_t$, and estimate the model again.

# %%
def ewma(v, lam=0.94, start=60):
    """Variance forecast for each period from earlier squared errors."""
    h = np.empty(len(v)); h[0] = np.mean(v[2:start] ** 2)
    e2 = np.where(np.arange(len(v)) < 2, h[0], v ** 2)
    for t in range(1, len(v)):
        h[t] = lam * h[t - 1] + (1 - lam) * e2[t - 1]
    return h


base = tvp_filter(y, X, sd_e ** 2, Q=np.diag([0, sd_b ** 2]))
h = ewma(base["v"]); h = h / np.mean(h)
p3, ll3, neg3 = fit(y, X, [2.4, -5.0], h=h)
s3 = tvp_filter(y, X, 1.0 * h, Q=np.zeros((2, 2))); s23 = np.mean(s3["v"][2:] ** 2 / s3["F"][2:])
ll30 = tvp_filter(y, X, s23 * h, Q=np.zeros((2, 2)))["loglik"]
vol = tvp_filter(y, X, np.exp(p3[0]) * h, Q=np.diag([0, np.exp(p3[1])]))
cov3 = np.linalg.inv(hessian(neg3, p3)); se3 = np.sqrt(np.diag(cov3)) * np.exp(p3 / 2) / 2
yh, Xh = y / np.sqrt(h), X / np.sqrt(h)[:, None]                          # after division by sqrt(h) the variance is constant under the model
gls = sm.OLS(yh, Xh).fit()
sim_h, _ = lr_many(gls.fittedvalues[:, None] + gls.resid[:, None] * rng.standard_normal((T, REPS)), Xh, grid)
LRh = 2 * (ll3 - ll30); crit_h, p_h = np.quantile(sim_h, 0.95), (1 + (sim_h >= LRh).sum()) / (REPS + 1)
print("LR with changing volatility", LRh.round(2), "critical value", crit_h.round(2), "p", p_h)
store({"LrVol": f"{LRh:.1f}", "LrVolCrit": f"{crit_h:.1f}", "LrVolP": f"{p_h:.3f}"})
kurt = lambda f: pd.Series(f["v"][2:] / np.sqrt(f["F"][2:])).kurt() + 3
print(f"changing volatility: sd of beta shock {np.exp(p3[1] / 2):.4f} ({se3[1]:.4f}), loglik {ll3:.1f}, LR {2 * (ll3 - ll30):.1f}")
print("kurtosis of standardised errors", round(kurt(base), 2), "->", round(kurt(vol), 2), "| corr. of the two filtered betas", np.corrcoef(base["b"][60:, 1], vol["b"][60:, 1])[0, 1].round(3))
rows = [("Constant beta", np.sqrt(s2_0), "", 0, "", ll0, None), ("Random-walk beta", sd_e, f" ({se_e:.2f})", sd_b, f" ({se_b:.3f})", ll1, LR),
        ("Random-walk beta, changing volatility", np.exp(p3[0] / 2), f" ({se3[0]:.2f})", np.exp(p3[1] / 2), f" ({se3[1]:.3f})", ll3, 2 * (ll3 - ll30))]
write("tables/case_models.tex", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nModel & $\\hat\\sigma_\\varepsilon$ & $\\hat\\sigma_\\eta$ & Log-likelihood & $LR$ against constant beta \\\\\n\\midrule\n"
      + "\n".join(f"{n} & {a:.2f}{sa} & {b if b == 0 else format(b, ".3f")}{sb} & ${l:.1f}$ & {'--' if r is None else f'{r:.1f}'} \\\\" for n, a, sa, b, sb, l, r in rows) + "\n\\bottomrule\n\\end{tabular}\n")
store({"SigE": f"{sd_e:.2f}", "SigB": f"{sd_b:.3f}", "SigBSe": f"{se_b:.3f}", "SigA": f"{np.exp(p2[2] / 2):.4f}", "LrStat": f"{LR:.1f}", "LrCritWild": f"{crit['wild']:.1f}", "LrCritHomo": f"{crit['homo']:.1f}",
       "LrP": f"{pval['wild']:.4f}" if pval["wild"] < 0.001 else f"{pval['wild']:.3f}", "ZeroWild": f"{100 * sim['wild'][1].mean():.0f}", "SigBVol": f"{np.exp(p3[1] / 2):.3f}", "LlVol": f"{ll3 - ll1:.0f}",
       "KurtBase": f"{kurt(base):.1f}", "KurtVol": f"{kurt(vol):.1f}", "YearSd": f"{sd_b * np.sqrt(12):.2f}", "BootReps": f"{REPS:,}"})

# %% [markdown]
# ## 6. The path of beta (notes, Section 5.4)
#
# We use the model with changing volatility, which describes the data much better. The figure compares it with the two-break model of Week 3.

# %%
sb, SB = smoother(vol)
beta_f, beta_s = pd.Series(vol["b"][:, 1], data.index), pd.Series(sb[:, 1], data.index)
sd_f, sd_s = pd.Series(np.sqrt(vol["P"][:, 1, 1]), data.index), pd.Series(np.sqrt(SB[:, 1, 1]), data.index)
cuts = [0, int((data.index <= "1998-10-31").sum()), int((data.index <= "2008-10-31").sum()), T]     # dates estimated in Week 3
steps = np.concatenate([np.full(b - a, sm.OLS(y[a:b], X[a:b]).fit().params[1]) for a, b in zip(cuts, cuts[1:])])
fig, axs = plt.subplots(2, 1, figsize=(5.9, 4.5), sharex=True, sharey=True)
s = slice("1966", None)
axs[0].fill_between(beta_f.loc[s].index, (beta_f - 1.96 * sd_f).loc[s], (beta_f + 1.96 * sd_f).loc[s], color=AMBER, alpha=0.2, lw=0)
axs[0].plot(beta_f.loc[s], color=AMBER, lw=1.1, label="Filtered beta, 95% interval"); axs[0].axhline(ols.params[1], color=GREY, ls="--", lw=0.8, label="OLS")
axs[1].fill_between(beta_s.loc[s].index, (beta_s - 1.96 * sd_s).loc[s], (beta_s + 1.96 * sd_s).loc[s], color=NAVY, alpha=0.15, lw=0)
axs[1].plot(beta_s.loc[s], color=NAVY, lw=1.4, label="Smoothed beta, 95% interval"); axs[1].plot(data.index, steps, color=GREY, lw=1.1, label="Two breaks (Week 3)")
for ax in axs:
    ax.legend(fontsize=7, loc="upper left", ncol=2); ax.set_ylabel("Beta"); ax.set_ylim(-0.1, 2.4)
fig.tight_layout(); fig.savefig("figures/case_beta.pdf"); plt.show()

table = pd.DataFrame({"filtered": beta_f, "se_f": sd_f, "smoothed": beta_s, "se_s": sd_s})
dates = {"DecNineFive": "1995-12", "JunZeroSeven": "2007-06", "AugZeroEight": "2008-08", "JunZeroNine": "2009-06", "DecOneNine": "2019-12", "JunTwoZero": "2020-06", "FebTwoThree": "2023-02", "JunTwoThree": "2023-06", "Last": "2026-10"}
lines = []
for k, d in dates.items():
    r = table.loc[d].iloc[0]
    lines.append(f"{pd.Timestamp(d + '-01').strftime('%B %Y')} & {r['filtered']:.2f} ({r['se_f']:.2f}) & {r['smoothed']:.2f} ({r['se_s']:.2f}) \\\\")
    store({f"F{k}": f"{r['filtered']:.2f}", f"S{k}": f"{r['smoothed']:.2f}"})
write("tables/case_dates.tex", "\\begin{tabular}{@{}lcc@{}}\n\\toprule\nMonth & Filtered beta & Smoothed beta \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
print("\n".join(lines))
late = beta_s.loc["1966":]
store({"SMin": f"{late.min():.2f}", "SMinDate": late.idxmin().strftime("%B %Y"), "SMax": f"{late.max():.2f}", "SMaxDate": late.idxmax().strftime("%B %Y"), "BetaOls": f"{ols.params[1]:.2f}",
       "SeFilt": f"{sd_f.loc['1966':].median():.2f}", "SeSmo": f"{sd_s.loc['1966':].median():.2f}", "LastSe": f"{sd_f.iloc[-1]:.2f}"})
print({k: numbers[k] for k in ("SMin", "SMinDate", "SMax", "SMaxDate", "SeFilt", "SeSmo")})

# %% [markdown]
# ## 7. Which method predicts best? (notes, Section 5.5)
#
# Every method predicts the return of banks in month $t$, given the market return of that month, with coefficients estimated from data up to month $t-1$. This is the problem of a manager who hedges market risk. The variances of the TVP model are estimated again each July with past data only. The comparison starts in July 1983. To judge the predictions by their density, every method receives the same rule for its variance: an EWMA of its own past squared errors.

# %%
start = 240
pred = {}
pred["Beta equal to one"] = X @ np.array([0.0, 1.0])
def lagged(b):
    return np.concatenate([[np.nan], np.einsum("ij,ij->i", X[1:], b[:-1])])
pred["OLS, all past data"] = lagged(rls["b"])
for w in (60, 120):
    b = np.array([np.linalg.lstsq(X[max(0, t - w + 1):t + 1], y[max(0, t - w + 1):t + 1], rcond=None)[0] if t >= 1 else np.zeros(2) for t in range(T)])
    pred[f"Window of {w} months"] = lagged(b)
for lam in (0.95, 0.98, 0.99):
    pred[f"Forgetting factor {lam}"] = lagged(tvp_filter(y, X, 1.0, lam=lam)["b"])
b_real, p = np.zeros((T, 2)), np.array([2.4, -5.0]); path = []
for s0 in range(start, T, 12):                                           # yearly re-estimation, past data only
    prev = tvp_filter(y[:s0], X[:s0], np.exp(p[0]), Q=np.diag([0, np.exp(p[1])]))
    hh = ewma(prev["v"]); hh = hh / hh.mean()
    p, _, _ = fit(y[:s0], X[:s0], np.array([p[0], max(p[1], -8.0)]), h=hh)
    end = min(s0 + 12, T)
    full = tvp_filter(y[:end], X[:end], np.exp(p[0]), Q=np.diag([0, np.exp(p[1])]))
    hh = ewma(full["v"]); hh = hh / hh[:s0].mean()
    b_real[s0 - 1:end] = tvp_filter(y[:end], X[:end], np.exp(p[0]) * hh, Q=np.diag([0, np.exp(p[1])]))["b"][s0 - 1:end]
    path.append(np.exp(p[1] / 2))
pred["Kalman filter, estimated variances"] = lagged(b_real)
print("estimated sd of beta shocks over time: first", round(path[0], 3), "min", round(min(path), 3), "max", round(max(path), 3), "last", round(path[-1], 3))
res, score = [], {}
for name, f in pred.items():
    e = y - f; e[:3] = 0
    hv = ewma(e)
    ls = -0.5 * (np.log(2 * np.pi * hv) + e ** 2 / hv)
    score[name] = ls[start:]
    res.append((name, np.sqrt(np.mean(e[start:] ** 2)), ls[start:].sum()))
res = pd.DataFrame(res, columns=["method", "rmse", "score"]).set_index("method")
res["gain"] = res["score"] - res.loc["OLS, all past data", "score"]
display(res.round(3))
kf = "Kalman filter, estimated variances"
def tstat(a, b):
    r = sm.OLS(score[a] - score[b], np.ones(T - start)).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    return r.tvalues[0]
t_ols, t_roll = tstat(kf, "OLS, all past data"), tstat(kf, "Window of 60 months")
print("t statistics of the difference in log score: against OLS", t_ols.round(2), "against window of 60", t_roll.round(2))
write("tables/case_scores.tex", "\\begin{tabular}{@{}lcc@{}}\n\\toprule\nMethod & RMSE (\\% per month) & Log score relative to OLS \\\\\n\\midrule\n" + "\n".join(f"{n} & {r.rmse:.3f} & ${r.gain:+.1f}$ \\\\" if n != "OLS, all past data" else f"{n} & {r.rmse:.3f} & 0 \\\\" for n, r in res.iterrows()) + "\n\\bottomrule\n\\end{tabular}\n")
diff = pd.DataFrame({k: np.cumsum(score[k] - score["OLS, all past data"]) for k in (kf, "Window of 60 months", "Forgetting factor 0.98")}, index=data.index[start:])
fig, ax = plt.subplots(figsize=(5.9, 2.3))
for (k, s), c in zip(diff.items(), (NAVY, GREY, AMBER)):
    ax.plot(s, color=c, lw=1.2, label=k)
ax.axhline(0, color="black", lw=0.6); ax.set_ylabel("Cumulative log score"); ax.set_ylim(-9, 13); ax.legend(fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig("figures/case_scores.pdf"); plt.show()
kd = diff[kf]
print("cumulative score of the filter against OLS at the end of selected years:", {yr: round(kd.loc[str(yr)].iloc[-1], 1) for yr in (1990, 1995, 2000, 2005, 2007, 2009, 2015, 2019, 2020, 2025)})
print("monthly differences, worst:", kd.diff().nsmallest(4).round(1).to_dict(), "best:", kd.diff().nlargest(4).round(1).to_dict())
store({"NumPred": f"{T - start}", "RmseOls": f"{res.loc['OLS, all past data', 'rmse']:.2f}", "RmseKf": f"{res.loc[kf, 'rmse']:.2f}", "RmseRoll": f"{res.loc['Window of 60 months', 'rmse']:.2f}",
       "GainKf": f"{res.loc[kf, 'gain']:.1f}", "GainRoll": f"{res.loc['Window of 60 months', 'gain']:.1f}", "TOls": f"{t_ols:.1f}", "TRoll": f"{t_roll:.1f}",
       "RmseCut": f"{100 * (1 - res.loc[kf, 'rmse'] / res.loc['OLS, all past data', 'rmse']):.1f}"})

# %% [markdown]
# ## 8. What moves beta? (notes, Section 5.6)
#
# If beta rises because the value of equity falls and leverage increases, beta should be high after periods in which bank shares lost value relative to the market. We compare the average filtered beta after the 20% of months with the poorest relative return over two years with that of the other months. The last cell also computes the cost of equity with a premium of 5%.

# %%
cum = pd.Series(np.log1p(data["banks"]) - np.log1p(data["mkt_rf"]), data.index).rolling(24).sum()
low = cum < cum.quantile(0.2)
m1, m0 = beta_f.loc["1966":][low.loc["1966":]].mean(), beta_f.loc["1966":][~low.loc["1966":]].mean()
print(f"mean filtered beta after two years of poor relative returns {m1:.2f}, otherwise {m0:.2f}")
print("filtered beta when banks lagged the market most:", cum.idxmin().date(), beta_f[cum.idxmin()].round(2))
store({"BetaPoor": f"{m1:.2f}", "BetaOther": f"{m0:.2f}"})
b_T, s_T = beta_f.iloc[-1], sd_f.iloc[-1]
store({"CoeLast": f"{5 * b_T:.1f}", "CoeLo": f"{5 * (b_T - 1.96 * s_T):.1f}", "CoeHi": f"{5 * (b_T + 1.96 * s_T):.1f}", "BLo": f"{b_T - 1.96 * s_T:.2f}", "BHi": f"{b_T + 1.96 * s_T:.2f}"})

# %% [markdown]
# ## 9. Numbers for the notes

# %%
assert all(k.isalpha() for k in numbers)
write("numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items()))
print(len(numbers), "macros written")
for k, v in numbers.items():
    print(f"{k:14s} {v}")

# %% [markdown]
# ## 10. Discussion
#
# 1. Would a supervisor in 2006 have been misled by a correct estimate of beta?
# 2. Does beta rise because the business of banks becomes riskier, or because the value of their equity falls?
# 3. The random walk allows beta to move without limit. Which alternative would you propose, and which data would you need to prefer it?
#
# **Extension.** Allow beta to return to a long-run mean, as in Chapter 4 of Week 4. Does the likelihood improve?
