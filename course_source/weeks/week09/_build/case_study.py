# %% [markdown]
# # Do VaR models hold in a crisis?
#
# **Empirical Methods in Finance II. Week 9: Tail Risk**
#
# This notebook accompanies Chapter 5 of the lecture notes and produces every number, table and figure in it.
#
# A supervisor reviews the internal risk model of a bank. The bank reports that its model has an acceptable number of exceedances over many years. We compare four models for the daily 1% value at risk of the US stock market and ask whether they keep their promise in crises.
#
# The steps follow the notes: measures (Chapter 1), estimation (Chapter 2), backtests (Chapter 3), quantile regression (Chapter 4).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from scipy.optimize import linprog
from scipy.stats import chi2, norm

print("numpy", np.__version__, "| pandas", pd.__version__, "| statsmodels", statsmodels.__version__)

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
# The sheet `Case` contains the daily return of the US stock market since January 1988 (real data, Kenneth R. French Data Library). We work in percent and set the daily mean to zero.

# %%
P, W, LAM = 0.01, 500, 0.94
data = 100 * pd.read_excel("week09_data.xlsx", sheet_name="Case", parse_dates=["date"]).set_index("date")["mkt"]
r = data.values; T = len(r)
q = -np.quantile(r, P); es = -r[r <= -q].mean()
print(T, data.index[0].date(), data.index[-1].date(), "| std", r.std().round(2), "kurtosis", round(data.kurt() + 3, 1), "| worst day", data.idxmin().date(), data.min())
print(f"whole sample: VaR {q:.2f}, ES {es:.2f}; normal with the same std: VaR {-norm.ppf(P) * r.std():.2f}, ES {norm.pdf(norm.ppf(P)) / P * r.std():.2f}")
store({"SdAll": f"{r.std():.2f}", "KurtAll": f"{data.kurt() + 3:.0f}", "WorstDay": data.idxmin().strftime("%d %B %Y").lstrip("0"), "WorstRet": f"{-data.min():.1f}", "VarAll": f"{q:.2f}", "EsAll": f"{es:.2f}",
       "VarNor": f"{-norm.ppf(P) * r.std():.2f}", "EsNor": f"{norm.pdf(norm.ppf(P)) / P * r.std():.2f}"})

# %% [markdown]
# ## 2. Four models (notes, Section 5.3)
#
# Every forecast for day $t+1$ uses only returns up to day $t$. The first forecasts are for January 1990.
#
# 1. **HS**: historical simulation with the last 500 days.
# 2. **EWMA normal**: EWMA volatility ($\lambda=0.94$) and the normal quantile.
# 3. **FHS**: filtered historical simulation. The same volatility, with the empirical quantile of the last 500 standardised returns.
# 4. **QR**: quantile regression of the return on the EWMA volatility forecast, estimated again every 20 days with all past data.

# %%
def quantile_regression(y, X, p):
    """Exact quantile regression: the check function is minimised by linear programming (dual form)."""
    s = linprog(-y, A_eq=X.T, b_eq=(1 - p) * X.sum(0), bounds=(0, 1), method="highs")
    return -s.eqlin.marginals


h = np.empty(T + 1); h[0] = r[:20].var()
for t in range(T):
    h[t + 1] = LAM * h[t] + (1 - LAM) * r[t] ** 2
vol = np.sqrt(h[:T])                                            # forecast for day t from data up to t-1
z = r / vol
first = int((data.index < "1990-01-01").sum())
VaR = {k: np.full(T, np.nan) for k in ("HS", "EWMA normal", "FHS", "QR")}; ES = {k: np.full(T, np.nan) for k in ("HS", "EWMA normal", "FHS")}
path = []
for t in range(first, T):
    past, zp = r[t - W:t] if t >= W else r[:t], z[max(20, t - W):t]
    c, cz = np.quantile(past, P), np.quantile(zp, P)
    VaR["HS"][t], ES["HS"][t] = -c, -past[past <= c].mean()
    VaR["EWMA normal"][t], ES["EWMA normal"][t] = -norm.ppf(P) * vol[t], norm.pdf(norm.ppf(P)) / P * vol[t]
    VaR["FHS"][t], ES["FHS"][t] = -cz * vol[t], -zp[zp <= cz].mean() * vol[t]
    if (t - first) % 20 == 0:
        b = quantile_regression(r[20:t], np.column_stack([np.ones(t - 20), vol[20:t]]), P); path.append(b)
    VaR["QR"][t] = -(b[0] + b[1] * vol[t])
check = sm.QuantReg(r[20:t], sm.add_constant(vol[20:t])).fit(q=0.05).params; assert np.allclose(check, quantile_regression(r[20:t], sm.add_constant(vol[20:t]), 0.05), atol=0.01)
days = data.index[first:]; R = r[first:]; VaR = {k: v[first:] for k, v in VaR.items()}; ES = {k: v[first:] for k, v in ES.items()}
print("days evaluated:", len(R), days[0].date(), "| mean VaR", {k: v.mean().round(2) for k, v in VaR.items()})
print("quantile regression, last estimate: constant", path[-1][0].round(3), "slope", path[-1][1].round(3), "| normal slope", norm.ppf(P).round(3))
store({"NumDays": f"{len(R):,}", "QrA": f"{path[-1][0]:.2f}", "QrB": f"{path[-1][1]:.2f}", **{f"Mean{k}": f"{VaR[n].mean():.2f}" for k, n in (("Hs", "HS"), ("Ew", "EWMA normal"), ("Fh", "FHS"), ("Qr", "QR"))}})

d = (days >= "2007-06-01") & (days <= "2009-12-31")
fig, axs = plt.subplots(2, 1, figsize=(5.9, 4.6))
for ax, m in zip(axs, (np.ones(len(R), bool), d)):
    ax.plot(days[m], R[m], color=GREY, lw=0.4 if m.all() else 0.7)
    ax.plot(days[m], -VaR["FHS"][m], color=NAVY, lw=0.7 if m.all() else 1.1, label="FHS"); ax.plot(days[m], -VaR["HS"][m], color=AMBER, lw=1.2, label="Historical simulation")
    hit = m & (R < -VaR["HS"]); ax.plot(days[hit], R[hit], ".", color=RED, ms=3 if m.all() else 5, label="Exceedance of HS"); ax.set_ylabel("Return, $-VaR$ (%)"); ax.set_ylim(-15, 13)
axs[0].legend(fontsize=7, ncol=3, loc="upper left"); fig.tight_layout(); fig.savefig("figures/case_var.pdf"); plt.show()

# %% [markdown]
# ## 3. Coverage and independence (notes, Section 5.4)

# %%
def lr_tests(I, p):
    """Kupiec test, Christoffersen independence test and their sum for a series of exceedances (0/1)."""
    I = np.asarray(I, int); T, n = len(I), I.sum(); pi = n / T
    ll = lambda a, b, q: (b * np.log(q) if b else 0.0) + (a * np.log(1 - q) if a else 0.0)     # a times no, b times yes
    uc = -2 * (ll(T - n, n, p) - ll(T - n, n, pi))
    a, b = I[:-1], I[1:]; n00, n01, n10, n11 = [int(((a == i) & (b == j)).sum()) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
    p01, p11, p2 = n01 / (n00 + n01), n11 / max(n10 + n11, 1), (n01 + n11) / (T - 1)
    ind = -2 * (ll(n00 + n10, n01 + n11, p2) - ll(n00, n01, p01) - ll(n10, n11, p11))
    return dict(n=n, pi=pi, uc=uc, p_uc=chi2.sf(uc, 1), ind=ind, p_ind=chi2.sf(ind, 1), cc=uc + ind, p_cc=chi2.sf(uc + ind, 2), p01=p01, p11=p11)


def dq_test(I, v, p, lags=5):
    """Dynamic quantile test: can the exceedance be predicted from past exceedances and today's VaR?"""
    H = np.asarray(I, float) - p
    X = np.column_stack([np.ones(len(H) - lags), *[H[lags - k:len(H) - k] for k in range(1, lags + 1)], v[lags:]])
    g = X.T @ H[lags:]; s = g @ np.linalg.solve(X.T @ X, g) / (p * (1 - p))
    return s, chi2.sf(s, X.shape[1])


fp = lambda p: "$<$0.001" if p < 0.0005 else f"{p:.3f}"
hit = {k: (R < -v).astype(int) for k, v in VaR.items()}
KEY = {"HS": "Hs", "EWMA normal": "Ew", "FHS": "Fh", "QR": "Qr"}
LONG = {"HS": "Historical simulation", "EWMA normal": "EWMA, normal", "FHS": "Filtered hist.\\ simulation", "QR": "Quantile regression"}
rows = []
for k, I in hit.items():
    t = lr_tests(I, P); dq = dq_test(I, VaR[k], P)
    rows.append(f"{LONG[k]} & {t['n']} & {100 * t['pi']:.2f}\\% & {t['uc']:.1f} ({fp(t['p_uc'])}) & {t['ind']:.1f} ({fp(t['p_ind'])}) & {100 * t['p11']:.1f}\\% & {dq[0]:.0f} ({fp(dq[1])}) \\\\")
    print(f"{k:12s} n={t['n']} rate {100 * t['pi']:.2f}% | uc {t['uc']:.2f} p {t['p_uc']:.4f} | ind {t['ind']:.2f} p {t['p_ind']:.4f} | after an exceedance {100 * t['p11']:.1f}% | DQ {dq[0]:.1f} p {dq[1]:.4f}")
    store({f"N{KEY[k]}": f"{t['n']}", f"Rate{KEY[k]}": f"{100 * t['pi']:.2f}", f"Uc{KEY[k]}": f"{t['uc']:.1f}", f"Ucp{KEY[k]}": "below 0.001" if t["p_uc"] < 0.0005 else f"{t['p_uc']:.3f}", f"Pone{KEY[k]}": f"{100 * t['p11']:.1f}", f"Ind{KEY[k]}": f"{t['ind']:.1f}", f"Dq{KEY[k]}": f"{dq[0]:.0f}", f"Dqp{KEY[k]}": "below 0.001" if dq[1] < 0.0005 else f"{dq[1]:.3f}"})
write("tables/case_tests.tex", "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\nModel & $n$ & Rate & $LR_{uc}$ ($p$) & $LR_{ind}$ ($p$) & $\\hat\\pi_{11}$ & $DQ$ ($p$) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
store({"ExpN": f"{P * len(R):.0f}"})

# %% [markdown]
# ## 4. Crises (notes, Section 5.5)
#
# The four crisis periods are whole calendar years, chosen because they are known as crises. All other years are calm periods.

# %%
yr = np.asarray(days.year)
periods = {"Dot-com crash, 2000--2002": (yr >= 2000) & (yr <= 2002), "Financial crisis, 2007--2009": (yr >= 2007) & (yr <= 2009), "Pandemic, 2020": yr == 2020, "Inflation shock, 2022": yr == 2022}
periods["All other years"] = ~np.any(list(periods.values()), axis=0)
rows = []
for n, m in periods.items():
    cells = []
    for k in hit:
        t = lr_tests(hit[k][m], P); star = "*" if t["p_uc"] < 0.05 else ""
        cells.append(f"{t['n']} ({100 * t['pi']:.1f}\\%{star})")
    rows.append(f"{n} & {m.sum():,} & {P * m.sum():.0f} & " + " & ".join(cells) + r" \\")
    if "2007" in n or "other" in n or "2020" in n:
        store({("Gfc" if "2007" in n else "Calm" if "other" in n else "Cov") + KEY[k]: f"{100 * hit[k][m].mean():.1f}" for k in hit})
print("\n".join(rows))
write("tables/case_periods.tex", "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\nPeriod & Days & Expected & HS & EWMA & FHS & QR \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
sep = (days >= "2008-09-15") & (days <= "2008-12-15"); print("15 September to 15 December 2008:", sep.sum(), "days, exceedances", {k: int(hit[k][sep].sum()) for k in hit})
year_n = pd.DataFrame(hit, index=days).groupby(days.year).sum(); print("years with at least 7 exceedances:", {k: year_n.index[year_n[k] >= 7].tolist() for k in hit}, "| years without any:", {k: int((year_n[k] == 0).sum()) for k in hit})
store({"SepDays": f"{sep.sum()}", **{f"Sep{KEY[k]}": f"{int(hit[k][sep].sum())}" for k in hit}})

# %% [markdown]
# ## 5. How large are the losses beyond VaR? (notes, Section 5.6)
#
# On days with an exceedance, the average loss should equal the average ES forecast. The test of McNeil and Frey (2000) uses the standardised differences $(-R_t-ES_t)/\sigma_t$ on these days, which should have mean zero. We use a simple $t$ statistic.

# %%
rows = []
for k in ES:
    m = hit[k] == 1; e = (-R[m] - ES[k][m]) / vol[first:][m]; t = e.mean() / (e.std(ddof=1) / np.sqrt(m.sum()))
    rows.append(f"{LONG[k]} & {-R[m].mean():.2f} & {ES[k][m].mean():.2f} & {-R[m].mean() / ES[k][m].mean():.2f} & ${t:.1f}$ \\\\")
    print(k, "mean loss", -R[m].mean().round(2), "mean ES", ES[k][m].mean().round(2), "t", t.round(2))
    store({f"Loss{KEY[k]}": f"{-R[m].mean():.2f}", f"Esf{KEY[k]}": f"{ES[k][m].mean():.2f}", f"Est{KEY[k]}": f"{t:.1f}"})
write("tables/case_es.tex", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nModel & Mean loss & Mean ES forecast & Ratio & $t$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# %% [markdown]
# ## 6. Which model is best? (notes, Section 5.7)
#
# The check function of quantile regression is also a loss function for VaR forecasts. A lower mean is better. The $t$ statistics compare each model with historical simulation (Newey-West standard errors, 20 lags).

# %%
def check_loss(R, v, p):
    u = R + v; return u * (p - (u < 0))


L = {k: check_loss(R, v, P) for k, v in VaR.items()}
def hac(d):
    return sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 20}).tvalues[0]
gfc, calm = periods["Financial crisis, 2007--2009"], periods["All other years"]
rows = []
for k in L:
    ts = None if k == "HS" else hac(L["HS"] - L[k])
    rows.append(f"{LONG[k]} & {VaR[k].mean():.2f} & {100 * L[k].mean():.2f} & {'--' if ts is None else f'${ts:.1f}$'} & {100 * L[k][gfc].mean():.2f} & {100 * L[k][calm].mean():.2f} \\\\")
    if ts is not None:
        store({f"T{KEY[k]}": f"{ts:.1f}"})
    store({f"L{KEY[k]}": f"{100 * L[k].mean():.2f}"})
print("\n".join(rows)); print("FHS against EWMA normal", hac(L["EWMA normal"] - L["FHS"]).round(2), "| FHS against QR", hac(L["QR"] - L["FHS"]).round(2))
store({"TFhEw": f"{hac(L['EWMA normal'] - L['FHS']):.1f}", "TFhQr": f"{hac(L['QR'] - L['FHS']):.1f}", "LossCut": f"{100 * (1 - L['FHS'].mean() / L['HS'].mean()):.0f}"})
write("tables/case_loss.tex", "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & Mean & \\multicolumn{2}{c}{All days} & 2007--2009 & Calm years \\\\\n\\cmidrule(lr){3-4}\nModel & VaR (\\%) & Loss & $t$ & Loss & Loss \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# %% [markdown]
# Sensitivity to the length of the window for historical simulation.

# %%
for w in (250, 1000):
    s = max(first, w); v = np.array([-np.quantile(r[t - w:t], P) for t in range(s, T)]); Rw = r[s:]; I = Rw < -v; g = (data.index[s:].year >= 2007) & (data.index[s:].year <= 2009)
    print("window", w, "rate", (100 * I.mean()).round(2), "in 2007-2009", (100 * I[g].mean()).round(1)); store({f"W{'Short' if w == 250 else 'Long'}": f"{100 * I.mean():.2f}", f"Wg{'Short' if w == 250 else 'Long'}": f"{100 * I[g].mean():.1f}"})
fig, ax = plt.subplots(figsize=(5.9, 2.4))
for k, c in (("HS", AMBER), ("EWMA normal", GREY), ("FHS", NAVY)):
    ax.plot(days, np.cumsum(hit[k]), color=c, lw=1.3, label={"HS": "Historical simulation", "EWMA normal": "EWMA, normal", "FHS": "FHS"}[k])
ax.plot(days, P * np.arange(1, len(R) + 1), color="black", lw=0.8, ls="--", label="Expected"); ax.set_ylabel("Cumulative exceedances"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("figures/case_cumulative.pdf"); plt.show()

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
# 1. Which model would you prefer as a bank, and which as a supervisor?
# 2. What does a VaR model say about the size of the losses beyond it?
# 3. A bank reports no exceedance in three years. Is this good news?
#
# **Extension.** Repeat the analysis at 2.5% and for a horizon of ten days. How would you test forecasts for overlapping periods?
