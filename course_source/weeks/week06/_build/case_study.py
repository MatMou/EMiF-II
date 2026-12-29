# %% [markdown]
# # Has the link between interest rates and stocks changed?
#
# **Empirical Methods in Finance II. Week 6: Time-Varying Parameter Models II: Multivariate**
#
# This notebook accompanies Chapter 5 of the lecture notes and produces every number, table and figure in it.
#
# An asset allocator assumes that rising long-term interest rates are bad for stocks. We estimate a vector autoregression for the 10-year Treasury yield and the US stock market whose coefficients and covariances may change every week, and ask when this assumption was correct.
#
# The steps follow the notes: the TVP-VAR (Chapter 1), forgetting factors (Chapter 2), responses at each date (Chapter 3), and the choice of the factors (Chapter 4).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels
from statsmodels.tsa.api import VAR

print("numpy", np.__version__, "| pandas", pd.__version__, "| statsmodels", statsmodels.__version__)

SEED = 20270602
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
# The sheet `Case` contains the weekly change in the 10-year Treasury par yield (basis points) and the weekly log return of the US stock market (percent) since January 1990. The data are real (US Treasury; Kenneth R. French Data Library).

# %%
data = pd.read_excel("week06_data.xlsx", sheet_name="Case", parse_dates=["week"]).set_index("week").asfreq("W-FRI")
assert data.notna().all().all()
Y = data[["dy10", "ret"]].values
print(data.shape, data.index[0].date(), data.index[-1].date()); display(data.describe().round(2))
print("correlation, whole sample:", data.corr().iloc[0, 1].round(3))
store({"CaseT": f"{len(Y):,}", "SdY": f"{data['dy10'].std():.1f}", "SdR": f"{data['ret'].std():.1f}", "CorrAll": f"{data.corr().iloc[0, 1]:.2f}"})

# %% [markdown]
# ## 2. The constant VAR (notes, Section 5.3)

# %%
var = VAR(data).fit(1)
print(var.summary())
S0 = np.asarray(var.sigma_u); A0 = var.coefs[0]
print("lags selected by BIC up to 8:", VAR(data).select_order(8).bic, "| p-value, yields do not predict returns:", round(var.test_causality("ret", ["dy10"]).pvalue, 3), "| returns do not predict yields:", round(var.test_causality("dy10", ["ret"]).pvalue, 3))
imp0 = S0[0, 1] / np.sqrt(S0[0, 0])
print("impact of one standard deviation yield shock on stocks:", round(imp0, 3), "%, of 10 basis points:", round(10 * S0[0, 1] / S0[0, 0], 3), "%")
r2 = 1 - np.var(var.resid["ret"]) / np.var(data["ret"].iloc[1:])
store({"ConstImp": f"{imp0:.2f}", "ConstTen": f"{10 * S0[0, 1] / S0[0, 0]:.2f}", "ConstP": f"{var.test_causality('ret', ['dy10']).pvalue:.2f}", "ConstRsq": f"{100 * r2:.1f}", "ConstAtwo": f"{A0[1, 0]:.3f}", "ConstSe": f"{np.asarray(var.stderr)[1, 1]:.3f}"})

# %% [markdown]
# ## 3. The TVP-VAR (notes, Chapter 2 and Section 5.4)
#
# The function follows Key result 2.1. The first 156 weeks (three years) provide the starting values. The log predictive likelihood of each week uses only earlier data.

# %%
TRAIN = 156


def tvp_var(Y, lam, kap, train=TRAIN):
    """TVP-VAR(1) with forgetting factor lam for the coefficients and decay factor kap for the covariance matrix."""
    T, K = Y.shape
    X = np.column_stack([np.ones(T - 1), Y[:-1]]); Z = Y[1:]
    k = K + 1
    x0, z0 = X[:train], Z[:train]
    XX = np.linalg.inv(x0.T @ x0); B0 = XX @ x0.T @ z0
    U0 = z0 - x0 @ B0; S = U0.T @ U0 / (train - k)
    b, P = B0.T.ravel(), np.kron(S, XX)
    n = len(Z) - train
    out = {"b": np.empty((n, K * k)), "P": np.empty((n, K * k, K * k)), "S": np.empty((n, K, K)), "v": np.empty((n, K)), "ll": np.empty(n)}
    for i in range(n):
        H = np.kron(np.eye(K), X[train + i])                       # I_K kron x_t'
        Pp = P / lam
        v = Z[train + i] - H @ b
        V = H @ Pp @ H.T + S                                       # S is the estimate of the previous week
        G = np.linalg.solve(V, H @ Pp).T
        out["ll"][i] = -0.5 * (K * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + v @ np.linalg.solve(V, v))
        b, P = b + G @ v, Pp - G @ V @ G.T
        P = (P + P.T) / 2                                          # keeps P symmetric in spite of rounding
        S = kap * S + (1 - kap) * np.outer(v, v)
        out["b"][i], out["P"][i], out["S"][i], out["v"][i] = b, P, S, v
    out["A"] = out["b"].reshape(n, K, k)[:, :, 1:]
    return out


LAM, KAP = 0.99, 0.97
f = tvp_var(Y, LAM, KAP)
weeks = data.index[1 + TRAIN:]
print("weeks:", len(weeks), "from", weeks[0].date(), "| largest eigenvalue of A_t in absolute value:", np.abs(np.linalg.eigvals(f["A"])).max().round(2))
corr = pd.Series(f["S"][:, 0, 1] / np.sqrt(f["S"][:, 0, 0] * f["S"][:, 1, 1]), weeks)
impact = pd.Series(f["S"][:, 0, 1] / np.sqrt(f["S"][:, 0, 0]), weeks)              # Cholesky, yield first
ten = pd.Series(10 * f["S"][:, 0, 1] / f["S"][:, 0, 0], weeks)
se_corr = (1 - corr ** 2) * np.sqrt((1 - KAP) / (1 + KAP))
year = pd.DataFrame({"corr": corr, "impact": impact, "ten": ten}).groupby(weeks.year).mean()
display(year.round(2))
store({"NumWeeks": f"{len(weeks):,}", "MaxEig": f"{np.abs(np.linalg.eigvals(f['A'])).max():.2f}",
       **{f"Imp{n}": f"{year.loc[y, 'impact']:.1f}" for n, y in (("NineSeven", 1997), ("OneTwo", 2012), ("TwoFour", 2024), ("TwoSix", 2026))},
       **{f"Ten{n}": f"{year.loc[y, 'ten']:.2f}" for n, y in (("NineSeven", 1997), ("OneTwo", 2012), ("TwoFour", 2024))},
       "CorrLast": f"{corr.iloc[-1]:.2f}", "CorrLastLo": f"{corr.iloc[-1] - 1.96 * se_corr.iloc[-1]:.2f}", "CorrLastHi": f"{corr.iloc[-1] + 1.96 * se_corr.iloc[-1]:.2f}",
       "CorrMax": f"{corr.max():.2f}", "CorrMaxDate": corr.idxmax().strftime("%B %Y"), "CorrMin": f"{corr.min():.2f}", "CorrMinDate": corr.idxmin().strftime("%B %Y")})

fig, axs = plt.subplots(2, 1, figsize=(5.9, 4.4), sharex=True)
axs[0].fill_between(weeks, corr - 1.96 * se_corr, corr + 1.96 * se_corr, color=NAVY, alpha=0.18, lw=0); axs[0].plot(corr, color=NAVY, lw=1.1); axs[0].axhline(S0[0, 1] / np.sqrt(S0[0, 0] * S0[1, 1]), color=GREY, ls="--", lw=0.9)
axs[0].axhline(0, color="black", lw=0.5); axs[0].set_ylabel("Correlation of the errors")
axs[1].plot(impact, color=AMBER, lw=1.1); axs[1].axhline(0, color="black", lw=0.5); axs[1].axhline(imp0, color=GREY, ls="--", lw=0.9); axs[1].set_ylabel("Response of stocks (%)")
fig.tight_layout(); fig.savefig("figures/case_link.pdf"); plt.show()

# %% [markdown]
# The complete responses at three dates need intervals. We draw coefficients from their normal distribution and covariance matrices from a Wishart distribution whose degrees of freedom equal the equivalent number of observations $(1+\kappa)/(1-\kappa)$ (notes, Section 3.4).

# %%
rng = np.random.default_rng(SEED)


def response_draws(b, P, S, kap, H=6, draws=5000, d=10.0):
    """Cumulative response of stocks to a yield shock of d basis points: point estimate and 5%, 95% quantiles."""
    def path(A, S):
        x = np.array([d, d * S[0, 1] / S[0, 0]]); out = []
        for _ in range(H + 1):
            out.append(x[1]); x = A @ x
        return np.cumsum(out)
    nu = int(round((1 + kap) / (1 - kap))); L = np.linalg.cholesky(S); C = np.linalg.cholesky(P)
    sims = []
    for _ in range(draws):
        A = (b + C @ rng.standard_normal(len(b))).reshape(2, 3)[:, 1:]
        z = L @ rng.standard_normal((2, nu)); sims.append(path(A, z @ z.T / nu))
    return path(b.reshape(2, 3)[:, 1:], S), *np.quantile(sims, (0.05, 0.95), axis=0)


fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.3), sharey=True)
for ax, d, key in zip(axs, ("1997-06-27", "2012-06-29", "2024-06-28"), ("A", "B", "C")):
    i = weeks.get_loc(pd.Timestamp(d)); m, lo, hi = response_draws(f["b"][i], f["P"][i], f["S"][i], KAP)
    ax.fill_between(range(7), lo, hi, color=NAVY, alpha=0.18, lw=0); ax.plot(m, "o-", color=NAVY, ms=3, lw=1.2); ax.axhline(0, color="black", lw=0.5)
    ax.set_title(pd.Timestamp(d).strftime("%B %Y"), fontsize=9); ax.set_xlabel("Weeks after the shock")
    print(d, "impact", m[0].round(2), (lo[0].round(2), hi[0].round(2)), "| after six weeks", m[-1].round(2), (lo[-1].round(2), hi[-1].round(2)))
    store({f"Resp{key}": f"{m[0]:.2f}", f"Resp{key}Lo": f"{lo[0]:.2f}", f"Resp{key}Hi": f"{hi[0]:.2f}"})
axs[0].set_ylabel("Response of stocks (%)")
fig.tight_layout(); fig.savefig("figures/case_irf.pdf"); plt.show()

# %% [markdown]
# ## 4. Subperiods as a check (notes, Section 5.4)
#
# The dates below were chosen after looking at the figure, so the intervals describe the periods and are not a test (Week 3).

# %%
rows = []
for a, b in (("1990", "1997"), ("1998", "2021"), ("2022", "2026")):
    d = data.loc[a:b]; r = d.corr().iloc[0, 1]; s = (1 - r ** 2) / np.sqrt(len(d))
    rows.append(f"{a}--{b} & {len(d):,} & ${r:.2f}$ & $[{r - 1.96 * s:.2f},\\ {r + 1.96 * s:.2f}]$ & ${10 * np.polyfit(d['dy10'], d['ret'], 1)[0]:.2f}$ \\\\")
print("\n".join(rows))
write("tables/case_periods.tex", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nPeriod & Weeks & Correlation & 95\\% interval & Return for a rise of 10 bp (\\%) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# %% [markdown]
# ## 5. Shocks or transmission? (notes, Section 5.5)
#
# The cumulative response of stocks after four weeks depends on $\hat\Sigma_t$ and on $\hat A_t$. We hold one of them at its value in the constant VAR and let the other change.

# %%
def cumulative(A, S, H=4):
    """Cumulative response of stocks to a yield shock of 10 basis points after H weeks."""
    b = np.array([10.0, 10 * S[0, 1] / S[0, 0]]); total, x = 0.0, b
    for _ in range(H + 1):
        total += x[1]; x = A @ x
    return total


both = pd.Series([cumulative(A, S) for A, S in zip(f["A"], f["S"])], weeks)
only_S = pd.Series([cumulative(A0, S) for S in f["S"]], weeks)
only_A = pd.Series([cumulative(A, S0) for A in f["A"]], weeks)
print("standard deviation over time: both", both.std().round(3), "only covariance", only_S.std().round(3), "only coefficients", only_A.std().round(3))
print("correlation with the full response: covariance", both.corr(only_S).round(2), "coefficients", both.corr(only_A).round(2))
se21 = np.sqrt(f["P"][:, 4, 4]); a21 = f["A"][:, 1, 0]
print("share of weeks in which the lagged effect of yields on stocks differs from zero:", np.mean(np.abs(a21 / se21) > 1.96).round(3), "| range of a21", a21.min().round(3), a21.max().round(3))
fig, ax = plt.subplots(figsize=(5.9, 2.4))
ax.plot(both, color=GREY, lw=1.0, label="Both change"); ax.plot(only_S, color=NAVY, lw=1.2, label=r"Only $\Sigma_t$ changes"); ax.plot(only_A, color=AMBER, lw=1.2, label=r"Only $A_{1,t}$ changes")
ax.axhline(0, color="black", lw=0.5); ax.set_ylabel("% after four weeks"); ax.legend(fontsize=7, ncol=3, loc="lower center"); ax.set_ylim(-2.3, 2.1)
fig.tight_layout(); fig.savefig("figures/case_sources.pdf"); plt.show()
store({"SdBoth": f"{both.std():.2f}", "SdSig": f"{only_S.std():.2f}", "SdCoef": f"{only_A.std():.2f}", "CorSig": f"{both.corr(only_S):.2f}", "CorCoef": f"{both.corr(only_A):.2f}", "ShareSig": f"{100 * np.mean(np.abs(a21 / se21) > 1.96):.0f}"})

# %% [markdown]
# ## 6. Choice of the factors (notes, Section 5.6)
#
# We compare nine pairs by the sum of the log predictive likelihoods, and add three simpler models: covariances without decay ($\kappa=1$), and changing variances with a constant correlation, estimated from all past data.

# %%
lams, kaps = (0.97, 0.99, 1.0), (0.94, 0.97, 0.99)
fits = {(l, k): tvp_var(Y, l, k) for l in lams for k in kaps}
score = pd.DataFrame({k: [fits[l, k]["ll"].sum() for l in lams] for k in kaps}, index=lams)
display(score.round(1))
best = max(fits, key=lambda c: fits[c]["ll"].sum()); top = fits[best]["ll"].sum()
fixed = tvp_var(Y, 1.0, 1.0)["ll"].sum()


def constant_corr(Y, kap):
    """Log predictive likelihood with constant coefficients, EWMA variances and one correlation estimated from the past."""
    g = tvp_var(Y, 1.0, kap); v = g["v"]
    T = len(Y); X = np.column_stack([np.ones(TRAIN), Y[:TRAIN]]); U = Y[1:TRAIN + 1] - X @ np.linalg.lstsq(X, Y[1:TRAIN + 1], rcond=None)[0]
    h = U.var(0); sxy, sxx, syy = (U[:, 0] / np.sqrt(h[0]) * U[:, 1] / np.sqrt(h[1])).sum(), TRAIN, TRAIN
    ll = 0.0
    for t in range(len(v)):
        r = sxy / np.sqrt(sxx * syy); z = v[t] / np.sqrt(h)
        ll += -np.log(2 * np.pi) - 0.5 * (np.log(h).sum() + np.log(1 - r * r) + (z @ z - 2 * r * z[0] * z[1]) / (1 - r * r))
        sxy += z[0] * z[1]; sxx += z[0] ** 2; syy += z[1] ** 2
        h = kap * h + (1 - kap) * v[t] ** 2
    return ll


ccc = constant_corr(Y, best[1])
print("best pair", best, round(top, 1), "| no decay at all", round(fixed, 1), "| changing variances, constant correlation", round(ccc, 1))
lines = [f"{l:.2f} & " + " & ".join((f"\\textbf{{{score.loc[l, k] - top:.1f}}}" if (l, k) == best else f"${score.loc[l, k] - top:.1f}$") for k in kaps) + r" \\" for l in lams]
write("tables/case_tuning.tex", "\\begin{tabular}{@{}cccc@{}}\n\\toprule\n$\\lambda$ & $\\kappa=0.94$ & $\\kappa=0.97$ & $\\kappa=0.99$ \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
fb = fits[best]; cb = pd.Series(fb["S"][:, 0, 1] / np.sqrt(fb["S"][:, 0, 0] * fb["S"][:, 1, 1]), weeks)
yb = cb.groupby(weeks.year).mean()
print("years with a negative average correlation, main model:", [int(y) for y in year.index[year["corr"] < 0]], "| best model:", [int(y) for y in yb.index[yb < 0]])
store({"BestLam": f"{best[0]:.0f}" if best[0] == 1 else f"{best[0]}", "BestKap": f"{best[1]}", "MainLoss": f"{top - score.loc[LAM, KAP]:.0f}", "LamLoss": f"{top - score.loc[0.97, best[1]]:.0f}", "FixedLoss": f"{top - fixed:,.0f}", "CccLoss": f"{top - ccc:.0f}", "CorrBest": f"{np.corrcoef(cb, corr)[0, 1]:.2f}"})

# %% [markdown]
# ## 7. Robustness (notes, Section 5.6)
#
# With stocks ordered first, the immediate response of stocks to a yield shock is zero by assumption. The mirror image is the response of yields to a stock shock. We also repeat the main model with the 2-week and 4-week changes, which are less affected by differences in the closing times of the two markets.

# %%
rev = pd.Series(f["S"][:, 0, 1] / np.sqrt(f["S"][:, 1, 1]), weeks).groupby(weeks.year).mean()
print("response of the yield (bp) to a stock shock:", rev.loc[[1997, 2012, 2024]].round(1).to_dict())
for m in (2, 4):
    d = data.resample(f"{m}W-FRI").sum()
    print(m, "weeks:", [round(d.loc[a:b].corr().iloc[0, 1], 2) for a, b in (("1990", "1997"), ("1998", "2021"), ("2022", "2026"))])
store({"RevNineSeven": f"{rev.loc[1997]:.1f}", "RevOneTwo": f"{rev.loc[2012]:.1f}", "RevTwoFour": f"{rev.loc[2024]:.1f}"})

# %% [markdown]
# ## 8. Consequences for a balanced portfolio (notes, Section 5.7)
#
# A bond with a duration of eight years loses about 0.08% when its yield rises by one basis point. We compute the volatility of a portfolio with 60% stocks and 40% bonds implied by the average covariance matrix of selected years, and the volatility that would result from a correlation of zero.

# %%
def portfolio(S, w=0.6, dur=8.0):
    c = np.array([-(1 - w) * dur / 100, w])
    return np.sqrt(52 * c @ S @ c), np.sqrt(52 * c @ np.diag(np.diag(S)) @ c)


for n, y in (("NineSeven", 1997), ("OneTwo", 2012), ("TwoFour", 2024)):
    Sy = f["S"][weeks.year == y].mean(0); a, b = portfolio(Sy)
    print(y, "portfolio volatility", a.round(2), "with zero correlation", b.round(2))
    store({f"Port{n}": f"{a:.1f}", f"PortZero{n}": f"{b:.1f}"})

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
# 1. What would an allocator have concluded from the constant VAR?
# 2. Yields can rise because of growth, inflation or monetary policy. Which mix of causes could explain each of the three periods?
# 3. The best model has constant coefficients and a changing covariance matrix. Is a TVP-VAR then the right tool for this question?
#
# **Extension.** Split the change of the yield into a real and an inflation component with inflation-protected bonds. Which one drives the sign of the correlation?
