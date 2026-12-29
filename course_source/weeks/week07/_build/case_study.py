# %% [markdown]
# # Does volatility spill over from banks to other industries?
#
# **Empirical Methods in Finance II. Week 7: Multivariate Volatility I: VECH and BEKK**
#
# This notebook accompanies Chapter 5 of the lecture notes and produces every number, table and figure in it.
#
# A risk committee holds no bank shares. It asks whether turbulence in banks today raises the volatility of other industries tomorrow. We estimate BEKK models for banks paired with insurance, construction and oil, and test for volatility spillovers in both directions, first with raw returns and then with returns from which the movement of the market has been removed.
#
# The steps follow the notes: EWMA covariances (Chapter 1), the BEKK model (Chapters 2 and 3), estimation and tests (Chapter 4).
#
# The recursion over more than 9,000 days is compiled with `numba`. If the package is missing, install it with `pip install numba`.

# %%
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
# The sheet `Case` contains daily value-weighted returns of four US industries and of the market since January 1990 (real data, Kenneth R. French Data Library). We work in percent.
#
# The second data set removes the market: for each industry, the return net of the market is $r_{i,t}-\hat\beta_{i,t-1}r_{m,t}$, where the beta is estimated from the previous 250 days. Both data sets start in January 1991, so that they cover the same days.

# %%
data = 100 * pd.read_excel("week07_data.xlsx", sheet_name="Case", parse_dates=["date"]).set_index("date")
INDUSTRIES = ["banks", "insur", "cnstr", "oil"]
LABEL = {"banks": "Banks", "insur": "Insurance", "cnstr": "Construction", "oil": "Oil"}
beta = pd.DataFrame({i: (data[i].rolling(250).cov(data["mkt"]) / data["mkt"].rolling(250).var()).shift(1) for i in INDUSTRIES})
raw = data.loc["1991":, INDUSTRIES]
net = (data[INDUSTRIES] - beta.mul(data["mkt"], axis=0)).loc["1991":]
assert net.notna().all().all()
print(raw.shape, raw.index[0].date(), raw.index[-1].date()); display(raw.describe().round(2))
print("correlation with banks, raw:", raw.corr()["banks"].round(2).to_dict(), "| net of the market:", net.corr()["banks"].round(2).to_dict())
store({"CaseT": f"{len(raw):,}", **{f"CorRaw{LABEL[i][:3]}": f"{raw.corr().loc['banks', i]:.2f}" for i in INDUSTRIES[1:]}, **{f"CorNet{LABEL[i][:3]}": f"{net.corr().loc['banks', i]:.2f}" for i in INDUSTRIES[1:]},
       "SdBan": f"{raw['banks'].std():.1f}", "SdCon": f"{raw['cnstr'].std():.1f}"})

# %% [markdown]
# ## 2. EWMA covariances (notes, Section 5.3)

# %%
def ewma(e, lam=0.94):
    """Covariance matrices h11, h12, h22 for each day from earlier returns."""
    x = np.column_stack([e[:, 0] ** 2, e[:, 0] * e[:, 1], e[:, 1] ** 2]); h = np.empty_like(x); h[0] = x[:250].mean(0)
    for t in range(1, len(x)):
        h[t] = lam * h[t - 1] + (1 - lam) * x[t - 1]
    return h


he = ewma(raw[["banks", "cnstr"]].values)
vol = pd.DataFrame(np.sqrt(252 * he[:, [0, 2]]), raw.index, columns=["banks", "cnstr"])
corr = pd.Series(he[:, 1] / np.sqrt(he[:, 0] * he[:, 2]), raw.index)
print("correlation of the two log volatilities:", np.log(vol).corr().iloc[0, 1].round(2), "| peaks:", vol.max().round(0).to_dict(), vol.idxmax().dt.date.to_dict())
fig, axs = plt.subplots(2, 1, figsize=(5.9, 3.8), sharex=True)
axs[0].plot(vol["banks"], color=NAVY, lw=0.9, label="Banks"); axs[0].plot(vol["cnstr"], color=AMBER, lw=0.8, label="Construction"); axs[0].set_ylabel("Volatility (% per year)"); axs[0].legend(fontsize=7)
axs[1].plot(corr, color=GREY, lw=0.8); axs[1].set_ylabel("Correlation"); axs[1].set_ylim(-0.2, 1)
fig.tight_layout(); fig.savefig("figures/case_ewma.pdf"); plt.show()
store({"VolCorr": f"{np.log(vol).corr().iloc[0, 1]:.2f}", "CorrLow": f"{corr.min():.2f}", "CorrHigh": f"{corr.max():.2f}"})

# %% [markdown]
# ## 3. The BEKK model (notes, Chapters 3 and 4)
#
# $H_t=CC'+A'\varepsilon_{t-1}\varepsilon_{t-1}'A+B'H_{t-1}B$ with a lower triangular $C$. Asset 1 is banks, asset 2 the other industry. The coefficients $a_{12},b_{12}$ carry volatility from banks to the other industry, $a_{21},b_{21}$ in the opposite direction. We verify the compiled recursion against a direct matrix calculation.

# %%
@njit
def loglik_terms(c, A, B, e, H0):
    """One log-likelihood term per day and the elements h11, h12, h22."""
    T = e.shape[0]
    out = np.empty((T, 4))
    k11, k12, k22 = c[0] ** 2, c[0] * c[1], c[1] ** 2 + c[2] ** 2
    h11, h12, h22 = H0[0, 0], H0[0, 1], H0[1, 1]
    for t in range(T):
        if t > 0:
            e1, e2 = e[t - 1, 0], e[t - 1, 1]
            u1, u2 = A[0, 0] * e1 + A[1, 0] * e2, A[0, 1] * e1 + A[1, 1] * e2
            n11 = k11 + u1 * u1 + B[0, 0] ** 2 * h11 + 2 * B[0, 0] * B[1, 0] * h12 + B[1, 0] ** 2 * h22
            n12 = k12 + u1 * u2 + B[0, 0] * B[0, 1] * h11 + (B[0, 0] * B[1, 1] + B[1, 0] * B[0, 1]) * h12 + B[1, 0] * B[1, 1] * h22
            n22 = k22 + u2 * u2 + B[0, 1] ** 2 * h11 + 2 * B[0, 1] * B[1, 1] * h12 + B[1, 1] ** 2 * h22
            h11, h12, h22 = n11, n12, n22
        d = h11 * h22 - h12 * h12
        if not (d > 1e-12 and h11 > 0 and h11 < 1e8 and h22 < 1e8):
            out[:, 0] = -1e6
            return out
        x, y = e[t, 0], e[t, 1]
        out[t, 0] = -np.log(2 * np.pi) - 0.5 * (np.log(d) + (h22 * x * x - 2 * h12 * x * y + h11 * y * y) / d)
        out[t, 1], out[t, 2], out[t, 3] = h11, h12, h22
    return out


def unpack(p, diagonal=False):
    """Parameter vector to c, A, B."""
    if diagonal:
        return p[:3], np.diag(p[3:5]), np.diag(p[5:7])
    return p[:3], p[3:7].reshape(2, 2), p[7:11].reshape(2, 2)


def fit(e, diagonal=False, start=None):
    """Quasi maximum likelihood with three passes of the optimiser. Returns parameters and log-likelihood."""
    H0 = np.cov(e.T)
    neg = lambda p: -loglik_terms(*unpack(p, diagonal), e, H0)[:, 0].mean()
    if start is None:
        L = np.linalg.cholesky(H0) * 0.1
        start = np.array([L[0, 0], L[1, 0], L[1, 1], 0.25, 0.25, 0.96, 0.96] if diagonal else [L[0, 0], L[1, 0], L[1, 1], 0.25, 0, 0, 0.25, 0.96, 0, 0, 0.96])
    r = minimize(neg, start, method="BFGS", options={"gtol": 1e-6, "maxiter": 1000})
    r = minimize(neg, r.x, method="Nelder-Mead", options={"maxiter": 4000, "maxfev": 4000, "xatol": 1e-7, "fatol": 1e-11, "adaptive": True})
    p = minimize(neg, r.x, method="BFGS", options={"gtol": 1e-7, "maxiter": 1000}).x
    if p[3] < 0:                                                # the signs of A and B are identified only jointly
        p[3:5 if diagonal else 7] *= -1
    if p[5 if diagonal else 7] < 0:
        p[5 if diagonal else 7:] *= -1
    return p, -neg(p) * len(e)


def robust_cov(p, e, h=1e-4):
    """Sandwich covariance matrix of the full model from numerical derivatives."""
    H0, k = np.cov(e.T), len(p)
    f = lambda q: loglik_terms(*unpack(q), e, H0)[:, 0]
    E = h * np.eye(k)
    G = np.column_stack([(f(p + E[i]) - f(p - E[i])) / (2 * h) for i in range(k)])
    J = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            J[i, j] = J[j, i] = (f(p + E[i] + E[j]).sum() - f(p + E[i] - E[j]).sum() - f(p - E[i] + E[j]).sum() + f(p - E[i] - E[j]).sum()) / (4 * h * h)
    Ji = np.linalg.inv(-J)
    return Ji @ (G.T @ G) @ Ji


def wald(p, V, ix):
    """Robust Wald statistic and p-value for the hypothesis that the parameters `ix` are zero."""
    w = p[ix] @ np.linalg.solve(V[np.ix_(ix, ix)], p[ix])
    return w, chi2.sf(w, len(ix))


# check of the compiled recursion
e = raw[["banks", "cnstr"]].values[:50]; c, A, B = np.array([0.1, 0.05, 0.1]), np.array([[0.3, 0.05], [0.02, 0.2]]), np.array([[0.95, -0.01], [-0.01, 0.97]])
H = np.cov(e.T); C = np.array([[c[0], 0], [c[1], c[2]]]); fast = loglik_terms(c, A, B, e, np.cov(e.T))
for t in range(1, 50):
    H = C @ C.T + A.T @ np.outer(e[t - 1], e[t - 1]) @ A + B.T @ H @ B
assert np.allclose(fast[-1, 1:], [H[0, 0], H[0, 1], H[1, 1]]); print("recursion verified")

# %% [markdown]
# ## 4. Estimates for raw returns (notes, Section 5.4)

# %%
def analyse(D, other, first="banks"):
    """Diagonal and full BEKK for one pair, with tests of spillovers in both directions."""
    e = D[[first, other]].values; e = e - e.mean(0)
    pd_, ld = fit(e, True); p, l = fit(e)
    alt, la = fit(e, start=np.concatenate([p[:3], [pd_[3], 0.05, -0.05, pd_[4], pd_[5], 0.01, 0.01, pd_[6]]]))      # second starting point
    if la > l:
        p, l = alt, la
    V = robust_cov(p, e); _, A, B = unpack(p)
    return dict(e=e, p=p, V=V, l=l, ld=ld, pdiag=pd_, A=A, B=B, out=wald(p, V, [4, 8]), into=wald(p, V, [5, 9]), eig=np.abs(np.linalg.eigvals(np.kron(A, A) + np.kron(B, B))).max())


res = {(name, o): analyse(D, o) for name, D in (("raw", raw), ("net", net)) for o in INDUSTRIES[1:]}
for (name, o), r in res.items():
    print(f"{name} {o:6s} A {r['A'].round(3).tolist()} B {r['B'].round(3).tolist()} | LR(4) {2 * (r['l'] - r['ld']):.1f} | from banks {r['out'][0]:.1f} ({r['out'][1]:.4f}) to banks {r['into'][0]:.1f} ({r['into'][1]:.4f}) | eigenvalue {r['eig']:.4f}")
pn = ["$a_{11}$", "$a_{12}$ (from banks)", "$a_{21}$ (to banks)", "$a_{22}$", "$b_{11}$", "$b_{12}$ (from banks)", "$b_{21}$ (to banks)", "$b_{22}$"]
lines = []
for i, n in enumerate(pn):
    lines.append(n + " & " + " & ".join(f"${res['raw', o]['p'][3 + i]:.3f}$ ({np.sqrt(res['raw', o]['V'][3 + i, 3 + i]):.3f})" for o in INDUSTRIES[1:]) + r" \\")
lines += ["\\midrule", "Largest eigenvalue & " + " & ".join(f"{res['raw', o]['eig']:.3f}" for o in INDUSTRIES[1:]) + r" \\"]
write("tables/case_bekk.tex", "\\begin{tabular}{@{}lccc@{}}\n\\toprule\n & Insurance & Construction & Oil \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# %% [markdown]
# ## 5. Tests of spillovers with and without the market (notes, Section 5.5)

# %%
fp = lambda p: "$<$0.001" if p < 0.0005 else f"{p:.3f}"
rows = []
for name, title in (("raw", "Raw returns"), ("net", "Returns net of the market")):
    rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
    for o in INDUSTRIES[1:]:
        r = res[name, o]; LR = 2 * (r["l"] - r["ld"])
        rows.append(f"{LABEL[o]} & {LR:.1f} & {r['out'][0]:.1f} & {fp(r['out'][1])} & {r['into'][0]:.1f} & {fp(r['into'][1])} \\\\")
        k = ("Raw" if name == "raw" else "Net") + LABEL[o][:3]
        store({f"W{k}": f"{r['out'][0]:.1f}", f"P{k}": "below 0.001" if r["out"][1] < 0.0005 else f"{r['out'][1]:.3f}", f"Wb{k}": f"{r['into'][0]:.1f}", f"Pb{k}": f"{r['into'][1]:.3f}", f"Lr{k}": f"{LR:.1f}"})
    if name == "raw":
        rows.append("\\addlinespace")
write("tables/case_tests.tex", "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & & \\multicolumn{2}{c}{Banks $\\to$ industry} & \\multicolumn{2}{c}{Industry $\\to$ banks} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nIndustry & $LR$ (4) & Wald (2) & $p$ & Wald (2) & $p$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("5% critical values: chi2(4)", chi2.ppf(0.95, 4).round(2), "chi2(2)", chi2.ppf(0.95, 2).round(2))

# the market itself as asset 1: does it predict the volatility of construction as well as banks do?
M = data.loc["1991":, ["mkt", "cnstr", "oil"]]
for o in ("cnstr", "oil"):
    r = analyse(M, o, first="mkt"); print("market ->", o, "Wald", r["out"][0].round(1), "p", r["out"][1].round(4), "a12", r["A"][0, 1].round(3))
    store({f"WMkt{LABEL[o][:3]}": f"{r['out'][0]:.1f}"})

# two halves of the sample
for a, b, n in (("1991", "2006", "One"), ("2007", "2026", "Two")):
    r = analyse(raw.loc[a:b], "cnstr"); q = analyse(net.loc[a:b], "cnstr")
    print(a, b, "construction, raw: from banks", r["out"][0].round(1), r["out"][1].round(4), "| net:", q["out"][0].round(1), q["out"][1].round(4))
    store({f"WHalf{n}": f"{r['out'][0]:.1f}", f"PHalf{n}": "below 0.001" if r["out"][1] < 0.0005 else f"{r['out'][1]:.3f}", f"PHalfNet{n}": "below 0.001" if q["out"][1] < 0.0005 else f"{q['out'][1]:.3f}"})

# %% [markdown]
# ## 6. How large is the effect? (notes, Section 5.6)
#
# The news impact curve shows the variance of construction on the next day as a function of today's bank return, with all variances at their sample means before the shock.

# %%
def next_variance(r, e1, e2, diagonal=False):
    """Variance of asset 2 after the shocks (e1, e2), starting from the sample covariance matrix."""
    c, A, B = unpack(r["pdiag"], True) if diagonal else unpack(r["p"])
    H = np.cov(r["e"].T)
    return c[1] ** 2 + c[2] ** 2 + (A[0, 1] * e1 + A[1, 1] * e2) ** 2 + (B[:, 1] @ H @ B[:, 1])


x = np.linspace(-8, 8, 161)
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
for ax, name, title in zip(axs, ("raw", "net"), ("Raw returns", "Net of the market")):
    for o, c in zip(INDUSTRIES[1:], (GREY, NAVY, AMBER)):
        r = res[name, o]; ax.plot(x, [np.sqrt(252 * next_variance(r, s, 0.0)) / np.sqrt(252 * next_variance(r, 0.0, 0.0)) - 1 for s in x] * np.array(100), color=c, lw=1.3, label=LABEL[o])
    ax.set_title(title, fontsize=9); ax.set_xlabel("Shock to banks (%)")
axs[0].set_ylabel("Change in volatility (%)"); axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig("figures/case_news.pdf"); plt.show()
r = res["raw", "cnstr"]; base = np.sqrt(252 * next_variance(r, 0, 0))
slope = r["e"][:, 0] @ r["e"][:, 1] / (r["e"][:, 0] @ r["e"][:, 0])
alone, own, joint, jd = (np.sqrt(252 * next_variance(r, *s, d)) for s, d in (((-5, 0), False), ((0, -5 * slope), False), ((-5, -5 * slope), False), ((-5, -5 * slope), True)))
print(f"volatility of construction: no shock {base:.1f}, bank shock -5% alone {alone:.1f}, usual fall of construction alone {own:.1f}, both {joint:.1f}, both in the diagonal model {jd:.1f}; usual fall {5 * slope:.1f}%")
store({"NewsBase": f"{base:.1f}", "NewsAlone": f"{alone:.1f}", "NewsJoint": f"{joint:.1f}", "NewsDiag": f"{jd:.1f}", "NewsFall": f"{5 * slope:.1f}", "NewsOwn": f"{own:.1f}"})

# %% [markdown]
# The effect of a shock over the following weeks follows from the VECH form of the model. The difference between the expected covariance matrices with and without the shock is $(\mathcal A+\mathcal B)^{h-1}\mathcal A\,\mathrm{vech}(\varepsilon\varepsilon')$.

# %%
def vech_matrix(M):
    """Matrix that maps vech(X) to vech(M'XM) for two assets, with vech = (x11, x12, x22)."""
    return np.array([[M[0, 0] ** 2, 2 * M[0, 0] * M[1, 0], M[1, 0] ** 2],
                     [M[0, 0] * M[0, 1], M[0, 0] * M[1, 1] + M[1, 0] * M[0, 1], M[1, 0] * M[1, 1]],
                     [M[0, 1] ** 2, 2 * M[0, 1] * M[1, 1], M[1, 1] ** 2]])


def persistence(r, e1, e2, H=60, diagonal=False):
    """Expected increase of the variance of asset 2 for h = 1, ..., H days after the shocks."""
    _, A, B = unpack(r["pdiag"], True) if diagonal else unpack(r["p"])
    a, b = vech_matrix(A), vech_matrix(B); x = a @ np.array([e1 ** 2, e1 * e2, e2 ** 2]); out = []
    for _ in range(H):
        out.append(x[2]); x = (a + b) @ x
    return np.array(out)


r = res["raw", "cnstr"]; fall = -5 * slope
assert np.isclose(persistence(r, -5, fall)[0], next_variance(r, -5, fall) - next_variance(r, 0, 0))
full, diag = persistence(r, -5, fall), persistence(r, -5, fall, diagonal=True)
print("increase in variance after 1, 5, 20, 60 days: full", full[[0, 4, 19, 59]].round(2), "diagonal", diag[[0, 4, 19, 59]].round(2))
fig, ax = plt.subplots(figsize=(5.6, 2.2))
ax.plot(range(1, 61), full, color=NAVY, lw=1.4, label="Full BEKK"); ax.plot(range(1, 61), diag, color=AMBER, lw=1.4, label="Diagonal BEKK"); ax.set_ylim(0, None)
ax.set_xlabel("Days after the shock"); ax.set_ylabel("Increase in variance"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("figures/case_persist.pdf"); plt.show()
store({"PerFullOne": f"{full[0]:.2f}", "PerDiagOne": f"{diag[0]:.2f}", "PerFullTwenty": f"{full[19]:.2f}", "PerDiagTwenty": f"{diag[19]:.2f}", "PerFullSixty": f"{full[59]:.2f}", "PerDiagSixty": f"{diag[59]:.2f}"})

# %% [markdown]
# Is the model adequate? The standardised shocks $\hat z_t=\hat H_t^{-1/2}\hat\varepsilon_t$ should have no autocorrelation in their squares and in their product (notes, Section 4.6).

# %%
def standardise(r, diagonal=False):
    p = r["pdiag"] if diagonal else r["p"]; h = loglik_terms(*unpack(p, diagonal), r["e"], np.cov(r["e"].T))[:, 1:]
    l11 = np.sqrt(h[:, 0]); l21 = h[:, 1] / l11; l22 = np.sqrt(h[:, 2] - l21 ** 2)
    z1 = r["e"][:, 0] / l11
    return np.column_stack([z1, (r["e"][:, 1] - l21 * z1) / l22])


def ljung_box(x, lags=20):
    a = sm.tsa.acf(x, nlags=lags)[1:]; n = len(x)
    return n * (n + 2) * np.sum(a ** 2 / (n - np.arange(1, lags + 1)))


e0 = r["e"]; z = standardise(r)
lines = []
for n, v0, v1 in (("Squared, banks", e0[:, 0] ** 2, z[:, 0] ** 2), ("Squared, construction", e0[:, 1] ** 2, z[:, 1] ** 2), ("Product", e0[:, 0] * e0[:, 1], z[:, 0] * z[:, 1])):
    q0, q1 = ljung_box(v0), ljung_box(v1); lines.append(f"{n} & {q0:,.0f} & {q1:.1f} & {fp(chi2.sf(q1, 20))} \\\\"); print(n, round(q0), round(q1, 1), chi2.sf(q1, 20).round(4))
write("tables/case_diag.tex", "\\begin{tabular}{@{}lccc@{}}\n\\toprule\n & Returns & Standardised & $p$ \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
kz = pd.DataFrame(z).kurt() + 3; print("kurtosis", kz.round(1).to_dict()); store({"KurtBan": f"{kz[0]:.1f}", "KurtCon": f"{kz[1]:.1f}"})

# %% [markdown]
# ## 7. Does the bank market improve forecasts? (notes, Section 5.6)
#
# Both models are estimated with data up to December 2010. From January 2011 on, we compare their one-day variance forecasts for the other industry with the QLIKE loss $\ln h+\varepsilon^2/h$ (Patton, 2011). A positive difference means that the full model is better.

# %%
cut = (raw.index <= "2010-12-31").sum()
lines = []
for o in INDUSTRIES[1:]:
    e = raw[["banks", o]].values; e = e - e[:cut].mean(0); H0 = np.cov(e[:cut].T)
    h = {}
    for d in (True, False):
        p, _ = fit(e[:cut], d); h[d] = loglik_terms(*unpack(p, d), e, H0)[cut:, 3]
    L = {d: np.log(v) + e[cut:, 1] ** 2 / v for d, v in h.items()}
    diff = L[True] - L[False]; t = sm.OLS(diff, np.ones(len(diff))).fit(cov_type="HAC", cov_kwds={"maxlags": 20}).tvalues[0]
    print(o, "QLIKE diagonal", L[True].mean().round(4), "full", L[False].mean().round(4), "difference", diff.mean().round(4), "t", t.round(2), "| correlation of forecasts", np.corrcoef(np.sqrt(h[True]), np.sqrt(h[False]))[0, 1].round(3))
    lines.append(f"{LABEL[o]} & {L[True].mean():.3f} & {L[False].mean():.3f} & ${diff.mean():.4f}$ & ${t:.1f}$ \\\\")
    store({f"Ql{LABEL[o][:3]}": f"{t:.1f}", f"Qc{LABEL[o][:3]}": f"{np.corrcoef(np.sqrt(h[True]), np.sqrt(h[False]))[0, 1]:.3f}"})
write("tables/case_qlike.tex", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nIndustry & Diagonal BEKK & Full BEKK & Difference & $t$ \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
store({"NumOut": f"{len(raw) - cut:,}"})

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
# 1. What would make a spillover test informative about contagion?
# 2. Is a lag of one day the right horizon for stock prices?
# 3. The test net of the market removes news that reaches all industries. Could it also remove a genuine effect of banks?
#
# **Extension.** Replace the market by the first principal component of all 49 industries without banks. Do the conclusions change?
