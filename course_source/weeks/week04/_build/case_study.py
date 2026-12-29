# %% [markdown]
# # What is the trend in market volatility?
#
# **Empirical Methods in Finance II. Week 4: State-Space Models and the Kalman Filter**
#
# This notebook accompanies Chapter 5 of the lecture notes and produces every number, table and figure in it.
#
# A pension fund reduces its equity weight when volatility rises. The volatility measured in one month is noisy, and trading on noise is costly. We ask how much of a change in monthly realised volatility is a lasting change in risk.
#
# The steps follow the notes: the local level model (Chapter 1), the filter (Chapter 2), maximum likelihood and smoothing (Chapter 3), the general form and diagnostics (Chapter 4).

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.stats import chi2, jarque_bera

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
# The sheet `Case` contains the annualised realised volatility of the US stock market for each month since January 1990, computed from daily returns (real data, Kenneth R. French Data Library). We model its logarithm $y_t$, because volatility is positive and its changes are roughly proportional to its level.
#
# With $n$ daily returns, normal and with constant volatility within the month, the logarithm of realised volatility has a standard error of about $1/\sqrt{2n}$. This is the noise that would exist even in ideal conditions.

# %%
data = pd.read_excel("week04_data.xlsx", sheet_name="Case", parse_dates=["month"]).set_index("month")
y = data["lrv"].values
T = len(y)
print(data.shape); display(data.head(3)); display(data.describe().round(2))
dy = np.diff(y)
rho1 = sm.tsa.acf(dy, nlags=1)[1]
sampling = 1 / np.sqrt(2 * data["days"].mean())
print("std of monthly change", dy.std().round(3), "| first autocorrelation of changes", rho1.round(3), "| implied q", round(-1 / rho1 - 2, 3), "| ideal noise", sampling.round(3))
store({"CaseT": f"{T}", "RvMean": f"{data['rv'].mean():.1f}", "RvMedian": f"{data['rv'].median():.1f}", "RvMin": f"{data['rv'].min():.1f}",
       "RvMinDate": data["rv"].idxmin().strftime("%B %Y"), "RvMax": f"{data['rv'].max():.0f}", "RvMaxDate": data["rv"].idxmax().strftime("%B %Y"),
       "DySd": f"{dy.std():.2f}", "DyRho": f"{rho1:.2f}", "MomQ": f"{-1 / rho1 - 2:.2f}", "IdealNoise": f"{sampling:.2f}"})

# %% [markdown]
# ## 2. The Kalman filter in general form (notes, Chapter 4)
#
# One function covers all models of this week. The observation is a scalar, $y_t=\mathbf z'\boldsymbol\xi_t+\varepsilon_t$, and the state follows $\boldsymbol\xi_t=\mathcal T\boldsymbol\xi_{t-1}+\boldsymbol\eta_t$. The first observation does not enter the likelihood, so that models with different starting conditions can be compared.

# %%
def kalman(y, z, Tr, Q, R, a0, P0):
    """Kalman filter for a scalar observation. Returns filtered and predicted moments, errors and log-likelihood."""
    n, m = len(y), len(z)
    a, P = np.asarray(a0, float), np.asarray(P0, float)
    out = {"af": np.empty((n, m)), "Pf": np.empty((n, m, m)), "ap": np.empty((n, m)), "Pp": np.empty((n, m, m)),
           "v": np.empty(n), "F": np.empty(n), "K": np.empty((n, m))}
    for t in range(n):
        ap, Pp = Tr @ a, Tr @ P @ Tr.T + Q
        v, F = y[t] - z @ ap, z @ Pp @ z + R
        K = Pp @ z / F
        a, P = ap + K * v, Pp - np.outer(K, z @ Pp)
        for name, value in zip(("af", "Pf", "ap", "Pp", "v", "F", "K"), (a, P, ap, Pp, v, F, K)):
            out[name][t] = value
    v, F = out["v"][1:], out["F"][1:]
    out["loglik"] = -0.5 * np.sum(np.log(2 * np.pi * F) + v ** 2 / F)
    return out


def smoother(f, Tr):
    """Fixed-interval smoother applied to the output of `kalman`."""
    s, S = f["af"].copy(), f["Pf"].copy()
    for t in range(len(s) - 2, -1, -1):
        J = f["Pf"][t] @ Tr.T @ np.linalg.inv(f["Pp"][t + 1])
        s[t] += J @ (s[t + 1] - f["ap"][t + 1])
        S[t] += J @ (S[t + 1] - f["Pp"][t + 1]) @ J.T
    return s, S


def level_model(par):
    """Local level model. par = log variances of noise and level."""
    return dict(z=np.ones(1), Tr=np.eye(1), Q=np.exp(par[1]) * np.eye(1), R=np.exp(par[0]), a0=[0.0], P0=1e7 * np.eye(1))

# %% [markdown]
# ## 3. Maximum likelihood (notes, Section 5.3)
#
# The variances are estimated in logarithms, which keeps them positive. Standard errors come from the matrix of second derivatives and the delta method. We check the result against `statsmodels`.

# %%
def fit(y, model, start):
    f = lambda p: -kalman(y, **model(p))["loglik"]
    r = minimize(f, start, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 6000, "maxfev": 6000})
    return r.x


def hessian(f, p, h=1e-3):
    k = len(p); H = np.empty((k, k)); E = h * np.eye(k)
    for i in range(k):
        for j in range(k):
            H[i, j] = (f(p + E[i] + E[j]) - f(p + E[i] - E[j]) - f(p - E[i] + E[j]) + f(p - E[i] - E[j])) / (4 * h * h)
    return H


par = fit(y, level_model, [-3.0, -3.0])
cov = np.linalg.inv(hessian(lambda p: -kalman(y, **level_model(p))["loglik"], par))
se, sh = np.exp(par / 2)
se_se, se_sh = np.sqrt(np.diag(cov)) * np.array([se, sh]) / 2
q = (sh / se) ** 2
s_lnq = np.sqrt(np.array([-1, 1]) @ cov @ np.array([-1, 1]))
q_lo, q_hi = q * np.exp(-1.96 * s_lnq), q * np.exp(1.96 * s_lnq)
K_inf = (np.sqrt(q * q + 4 * q) - q) / 2
gain = lambda u: (np.sqrt(u * u + 4 * u) - u) / 2
level = kalman(y, **level_model(par))
check = sm.tsa.UnobservedComponents(y, "llevel").fit(disp=0)
assert np.allclose(np.sqrt(check.params), [se, sh], rtol=2e-3), check.params
print(f"noise {se:.4f} ({se_se:.4f}), level {sh:.4f} ({se_sh:.4f}), q {q:.3f} [{q_lo:.2f}, {q_hi:.2f}], gain {K_inf:.3f}, loglik {level['loglik']:.2f}")
print("filter reaches the steady state quickly:", level["K"][:6, 0].round(3))
store({"SigE": f"{se:.3f}", "SigESe": f"{se_se:.3f}", "SigH": f"{sh:.3f}", "SigHSe": f"{se_sh:.3f}", "Qhat": f"{q:.2f}", "QLo": f"{q_lo:.2f}", "QHi": f"{q_hi:.2f}",
       "KInf": f"{K_inf:.2f}", "KPct": f"{100 * K_inf:.0f}", "KLo": f"{gain(q_lo):.2f}", "KHi": f"{gain(q_hi):.2f}", "HalfLife": f"{np.log(0.5) / np.log(1 - K_inf):.1f}",
       "NoiseShare": f"{100 * 2 * se ** 2 / (2 * se ** 2 + sh ** 2):.0f}", "LogLikLevel": f"{level['loglik']:.1f}"})

# %% [markdown]
# ## 4. Filtered and smoothed volatility (notes, Section 5.4)

# %%
smooth, S = smoother(level, np.eye(1))
filt, pf = level["af"][:, 0], level["Pf"][:, 0, 0]
smo, ps = smooth[:, 0], S[:, 0, 0]
fig, axs = plt.subplots(2, 1, figsize=(5.9, 4.3))
for ax, start, end in zip(axs, ("1990", "2007-06"), ("2026", "2010-06")):
    d = slice(start, end)
    ax.semilogy(data["rv"].loc[d], ".", color=GREY, ms=2.5 if start == "1990" else 5, label="Realised volatility")
    ax.semilogy(pd.Series(np.exp(filt), data.index).loc[d], color=AMBER, lw=1.1, label="Filtered")
    ax.semilogy(pd.Series(np.exp(smo), data.index).loc[d], color=NAVY, lw=1.4, label="Smoothed")
    ax.set_yticks([5, 10, 20, 40, 80]); ax.set_yticklabels(["5", "10", "20", "40", "80"]); ax.minorticks_off(); ax.set_ylabel("% per year")
axs[0].legend(fontsize=7, ncol=3, loc="upper left"); axs[0].set_ylim(4, 170)
axs[1].set_xticks(pd.to_datetime(["2007-07-01", "2008-01-01", "2008-07-01", "2009-01-01", "2009-07-01", "2010-01-01"])); axs[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.tight_layout(); fig.savefig("figures/case_levels.pdf"); plt.show()

table = pd.DataFrame({"rv": data["rv"], "filter": np.exp(filt), "smoother": np.exp(smo)}, index=data.index)
print(table.loc["2008-07":"2009-03"].round(1)); print(table.loc["2020-01":"2020-06"].round(1)); print(table.tail(3).round(1))
val = lambda d, c: f"{table.loc[d, c].iloc[0]:.0f}"
store({"AugRv": val("2008-08", "rv"), "AugF": val("2008-08", "filter"), "AugS": val("2008-08", "smoother"),
       "OctRv": val("2008-10", "rv"), "OctF": val("2008-10", "filter"), "OctS": val("2008-10", "smoother"),
       "FebF": val("2020-02", "filter"), "FebS": val("2020-02", "smoother"), "MarRv": val("2020-03", "rv"), "MarF": val("2020-03", "filter"), "MarS": val("2020-03", "smoother"),
       "LastRv": f"{table['rv'].iloc[-1]:.1f}", "LastF": f"{table['filter'].iloc[-1]:.1f}",
       "LastLo": f"{np.exp(filt[-1] - 1.96 * np.sqrt(pf[-1])):.1f}", "LastHi": f"{np.exp(filt[-1] + 1.96 * np.sqrt(pf[-1])):.1f}",
       "FiltSe": f"{np.sqrt(pf[-1]):.2f}", "SmoSe": f"{np.sqrt(ps[T // 2]):.2f}"})

# %% [markdown]
# ## 5. Diagnostics (notes, Section 5.5)
#
# If the model is correct, the standardised errors $v_t/\sqrt{F_t}$ are independent standard normal variables. With two estimated variances, the Ljung-Box statistic for $h$ lags is compared with $\chi^2_{h-1}$ (Durbin and Koopman, 2012).

# %%
def diagnostics(f, lags=12, params=2):
    e = f["v"][1:] / np.sqrt(f["F"][1:])
    r = sm.tsa.acf(e, nlags=lags)[1:]; n = len(e)
    Q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    jb = jarque_bera(e)
    return e, r, Q, chi2.sf(Q, lags - params + 1), jb.statistic, jb.pvalue


e, acf, Q12, pQ, JB, pJB = diagnostics(level)
errors = pd.Series(e, data.index[1:])
print(f"Q(12)={Q12:.1f} p={pQ:.4f} | JB={JB:.0f} p={pJB:.1e} | skew {errors.skew():.2f} kurtosis {errors.kurt() + 3:.2f}")
print(errors.abs().sort_values(ascending=False).head(6).round(2)); print("autocorrelations", acf.round(2))
fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.3), gridspec_kw={"width_ratios": [2, 1]})
axs[0].plot(errors, color=NAVY, lw=0.7); axs[0].axhline(3, color=GREY, ls="--", lw=0.7); axs[0].axhline(-3, color=GREY, ls="--", lw=0.7); axs[0].set_ylabel("Standardised error"); axs[0].xaxis.set_major_locator(mdates.YearLocator(10))
axs[1].bar(range(1, 13), acf, color=NAVY, width=0.6); axs[1].axhline(0, color="black", lw=0.6)
for s in (-1, 1):
    axs[1].axhline(s * 1.96 / np.sqrt(len(e)), color=AMBER, ls="--", lw=0.8)
axs[1].set_xlabel("Lag (months)"); axs[1].set_ylabel("Autocorrelation")
fig.tight_layout(); fig.savefig("figures/case_errors.pdf"); plt.show()
store({"LbQ": f"{Q12:.1f}", "LbP": f"{pQ:.3f}" if pQ >= 0.0005 else "below 0.001", "JbStat": f"{JB:.0f}", "ErrSkew": f"{errors.skew():.2f}", "ErrKurt": f"{errors.kurt() + 3:.1f}",
       "BigErr": f"{errors.max():.1f}", "BigErrDate": errors.idxmax().strftime("%B %Y"), "NumBig": f"{(errors > 3).sum()}", "NumSmall": f"{(errors < -3).sum()}", "AcfFour": f"{acf[3]:.2f}"})

# %% [markdown]
# ## 6. A level that returns to a mean (notes, Section 5.6)
#
# The errors of a random-walk level are negatively autocorrelated at several lags, which suggests that volatility returns to a mean. We replace the random walk by $\xi_t=\mu+\phi(\xi_{t-1}-\mu)+\eta_t$. The state vector is $(\xi_t-\mu,\ \mu)'$ with $\mu$ constant and unknown, so $\mu$ is estimated by the filter itself.

# %%
def mean_model(par):
    """Noise plus stationary AR(1) around an unknown mean. par = log noise variance, log level variance, logit phi."""
    phi = 1 / (1 + np.exp(-par[2]))
    s2 = np.exp(par[1])
    return dict(z=np.ones(2), Tr=np.diag([phi, 1.0]), Q=np.diag([s2, 0.0]), R=np.exp(par[0]), a0=[0.0, 0.0], P0=np.diag([s2 / (1 - phi ** 2), 1e7]))


par2 = fit(y, mean_model, [par[0], par[1], 3.0])
ar = kalman(y, **mean_model(par2))
phi = 1 / (1 + np.exp(-par2[2]))
cov2 = np.linalg.inv(hessian(lambda p: -kalman(y, **mean_model(p))["loglik"], par2))
se_phi = np.sqrt(cov2[2, 2]) * phi * (1 - phi)
_, acf2, Q2, pQ2, JB2, _ = diagnostics(ar, params=3)
print(f"noise {np.exp(par2[0] / 2):.3f}, level {np.exp(par2[1] / 2):.3f}, phi {phi:.3f} ({se_phi:.3f}), mean {np.exp(ar['af'][-1, 1]):.1f}%, loglik {ar['loglik']:.1f}, Q {Q2:.1f} p {pQ2:.3f}")
print("gain", ar["K"][-1].round(3), "| half-life of a deviation", round(np.log(0.5) / np.log(phi), 1), "months")
rows = [("Standard deviation of the noise, $\\sigma_\\varepsilon$", f"{se:.3f} ({se_se:.3f})", f"{np.exp(par2[0] / 2):.3f} ({np.sqrt(cov2[0, 0]) * np.exp(par2[0] / 2) / 2:.3f})"),
        ("Standard deviation of the level shock, $\\sigma_\\eta$", f"{sh:.3f} ({se_sh:.3f})", f"{np.exp(par2[1] / 2):.3f} ({np.sqrt(cov2[1, 1]) * np.exp(par2[1] / 2) / 2:.3f})"),
        ("Persistence, $\\phi$", "1", f"{phi:.3f} ({se_phi:.3f})"),
        ("Mean level, $e^{\\mu}$ (\\% per year)", "--", f"{np.exp(ar['af'][-1, 1]):.1f}"),
        ("Steady-state gain", f"{K_inf:.2f}", f"{ar['K'][-1, 0]:.2f}"),
        ("Log-likelihood", f"${level['loglik']:.1f}$", f"${ar['loglik']:.1f}$"),
        ("Ljung-Box $Q(12)$ ($p$-value)", f"{Q12:.1f} ($<$0.001)" if pQ < 0.0005 else f"{Q12:.1f} ({pQ:.3f})", f"{Q2:.1f} ({pQ2:.3f})")]
write("tables/case_models.tex", "\\begin{tabular}{@{}lcc@{}}\n\\toprule\n & Random-walk level & Mean-reverting level \\\\\n\\midrule\n" + "\n".join(" & ".join(r) + r" \\" for r in rows) + "\n\\bottomrule\n\\end{tabular}\n")
store({"PhiHat": f"{phi:.2f}", "PhiSe": f"{se_phi:.2f}", "MuHat": f"{np.exp(ar['af'][-1, 1]):.1f}", "PhiHalf": f"{np.log(0.5) / np.log(phi):.0f}", "KAr": f"{ar['K'][-1, 0]:.2f}",
       "LogLikAr": f"{ar['loglik']:.1f}", "LbQAr": f"{Q2:.1f}", "LbPAr": f"{pQ2:.3f}"})

# %% [markdown]
# ## 7. Forecasts out of sample (notes, Section 5.6)
#
# The parameters are estimated with data up to December 2007 and then kept fixed. From January 2008 on, each method forecasts $y_{t+h}$ with the observations up to month $t$. The $h$-step forecast of the first model is the filtered level; that of the second is $\mu+\phi^h(\xi_t-\mu)$.

# %%
cut = int((data.index <= "2007-12-31").sum())
p1, p2 = fit(y[:cut], level_model, par), fit(y[:cut], mean_model, par2)
f1, f2 = kalman(y, **level_model(p1)), kalman(y, **mean_model(p2))
phi2 = 1 / (1 + np.exp(-p2[2]))
rmse = {}
for h in (1, 12):
    t = np.arange(cut - 1, T - h)                                      # forecast origins
    target = y[t + h]
    fc = {"Last observation": y[t], "Average of all past months": np.array([y[:i + 1].mean() for i in t]), "Average of the last 12 months": np.array([y[i - 11:i + 1].mean() for i in t]),
          "Filter, random-walk level": f1["af"][t, 0], "Filter, mean-reverting level": f2["af"][t, 1] + phi2 ** h * f2["af"][t, 0]}
    rmse[h] = {k: np.sqrt(np.mean((target - v) ** 2)) for k, v in fc.items()}
rmse = pd.DataFrame(rmse); display(rmse.round(3)); print("estimated to 2007: phi", phi2.round(3), "gain", f1["K"][-1].round(2), "| forecasts from", data.index[cut].date())
write("tables/case_forecast.tex", "\\begin{tabular}{@{}lcc@{}}\n\\toprule\nMethod & 1 month ahead & 12 months ahead \\\\\n\\midrule\n" + "\n".join(f"{k} & {r[1]:.3f} & {r[12]:.3f} \\\\" for k, r in rmse.iterrows()) + "\n\\bottomrule\n\\end{tabular}\n")
names = {"Last": "Last observation", "All": "Average of all past months", "Year": "Average of the last 12 months", "Rw": "Filter, random-walk level", "Ar": "Filter, mean-reverting level"}
store({f"Rmse{k}{w}": f"{rmse.loc[v, h]:.3f}" for k, v in names.items() for h, w in ((1, "One"), (12, "Twelve"))})
store({"GainOne": f"{100 * (1 - rmse.loc[names['Rw'], 1] / rmse.loc[names['Last'], 1]):.0f}", "NumForecasts": f"{T - cut}"})

# %% [markdown]
# ## 8. The equity weight of the fund (notes, Section 5.7)
#
# The fund targets a portfolio volatility of 10% per year. The weight for month $t+1$ is $10\%$ divided by the volatility signal of month $t$, and at most 100%. We compare the raw signal, the filtered signal and the smoothed signal. The last one uses future data and is not available to the fund. Parameters are those estimated up to 2007, and the comparison covers the months from January 2008.

# %%
s1, _ = smoother(f1, np.eye(1))
signals = {"Raw": np.exp(y), "Filter": np.exp(f1["af"][:, 0]), "Smooth": np.exp(s1[:, 0])}
labels = {"Raw": "Realised volatility of the last month", "Filter": "Filtered volatility", "Smooth": "Smoothed volatility (not feasible)"}
lines, weights = [], {}
for k, sig in signals.items():
    w = np.minimum(1, 10 / sig)[cut - 1:T - 1]
    weights[k] = w
    turn = 12 * np.abs(np.diff(w)).mean(); realised = w * data["rv"].values[cut:]
    miss = np.sqrt(np.mean((realised - 10) ** 2))
    lines.append(f"{labels[k]} & {100 * w.mean():.0f}\\% & {100 * turn:.0f}\\% & {realised.mean():.1f}\\% & {miss:.1f} \\\\")
    print(f"{labels[k]:40s} mean weight {w.mean():.2f} | turnover per year {turn:.2f} | mean volatility {realised.mean():.1f} | rms distance from 10%: {miss:.2f}")
    store({f"Turn{k}": f"{100 * turn:.0f}", f"Miss{k}": f"{miss:.1f}", f"Vol{k}": f"{realised.mean():.1f}"})
store({"TurnCut": f"{100 * (1 - float(numbers['TurnFilter']) / float(numbers['TurnRaw'])):.0f}"})
write("tables/case_fund.tex", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nSignal & Mean weight & Turnover & Mean volatility & Distance from 10\\% \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
W = pd.DataFrame(weights, index=data.index[cut:]) * 100
jump = W.diff().abs() > 20
print("share of months with a change above 20 points:", jump.mean().round(3).to_dict()); print(W.loc["2008-08":"2009-04"].round(0)); print(W.loc["2020-02":"2020-07"].round(0))
store({"JumpRaw": f"{100 * jump['Raw'].mean():.0f}", "JumpFilter": f"{100 * jump['Filter'].mean():.0f}",
       "NovRaw": f"{W.loc['2008-11', 'Raw'].iloc[0]:.0f}", "NovFilter": f"{W.loc['2008-11', 'Filter'].iloc[0]:.0f}",
       "AprRaw": f"{W.loc['2020-04', 'Raw'].iloc[0]:.0f}", "AprFilter": f"{W.loc['2020-04', 'Filter'].iloc[0]:.0f}"})
fig, ax = plt.subplots(figsize=(5.9, 2.2))
ax.plot(data.index[cut:], 100 * weights["Raw"], color=GREY, lw=0.8, label="Raw signal"); ax.plot(data.index[cut:], 100 * weights["Filter"], color=NAVY, lw=1.4, label="Filtered signal")
ax.set_ylabel("Equity weight (%)"); ax.set_ylim(0, 125); ax.legend(fontsize=7, ncol=2, loc="upper right")
fig.tight_layout(); fig.savefig("figures/case_weights.pdf"); plt.show()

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
# 1. Should the level of volatility follow a random walk or return to a mean? Which evidence supports each answer?
# 2. The GARCH model of EMiF I also produces a volatility for each date. Which information does it use, and what plays the role of the gain?
# 3. The largest errors occur in crises. Would you want the fund to react more or less strongly to such observations than the filter does?
#
# **Extension.** Replace the normal noise by a noise variance that depends on the number of trading days. Does the estimate of $\sigma_\eta$ change?
