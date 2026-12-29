"""Simulations, figures and tables for Chapters 1 to 4. Run from the week06 folder: python _build/theory.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 20270601
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A93A0"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def table_count():
    rows = []
    for K, p in ((2, 1), (2, 4), (4, 1), (8, 1), (8, 4)):
        nb = K * (K * p + 1); s = K * (K + 1) // 2
        rows.append(f"{K} & {p} & {nb} & {s} & {nb * (nb + 1) // 2:,}" + r" \\")
    write("tables/theory_count.tex", "\\begin{tabular}{@{}ccccc@{}}\n\\toprule\nVariables $K$ & Lags $p$ & Coefficients $n_\\beta$ & Elements of $\\Sigma_t$ & Elements of $Q$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def ewma_corr(u, kap):
    """u: T x n x 2. EWMA correlation (T x n), started at the first 50 observations."""
    s = np.einsum("tni,tnj->nij", u[:50], u[:50]) / 50
    out = np.empty(u.shape[:2])
    for t in range(len(u)):
        s = kap * s + (1 - kap) * u[t][:, :, None] * u[t][:, None, :]
        out[t] = s[:, 0, 1] / np.sqrt(s[:, 0, 0] * s[:, 1, 1])
    return out


def table_corr(rng, T=1000, n=2000, rho=0.2):
    e = rng.standard_normal((T + 50, n, 2)); u = np.stack([e[..., 0], rho * e[..., 0] + np.sqrt(1 - rho ** 2) * e[..., 1]], -1)
    rows, out = [], {}
    for kap in (0.94, 0.97, 0.99):
        r = ewma_corr(u, kap)[50 + 200:]
        th = (1 - rho ** 2) * np.sqrt((1 - kap) / (1 + kap))
        lo, hi = np.median(r.min(0)), np.median(r.max(0)); out[kap] = (lo, hi, (r.min(0) < 0).mean())
        rows.append(f"{kap} & {1 / (1 - kap):.0f} & {(1 + kap) / (1 - kap):.0f} & {th:.3f} & {r.std():.3f} & ${lo:.2f}$ & {hi:.2f} & {100 * out[kap][2]:.0f}\\%" + r" \\")
    write("tables/theory_corr.tex", "\\begin{tabular}{@{}cccccccc@{}}\n\\toprule\n & Effective & Equivalent & \\multicolumn{2}{c}{Standard error} & \\multicolumn{2}{c}{Median extreme values} & Changes \\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n$\\kappa$ & window & observations & Formula & Simulated & Lowest & Highest & sign \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    e = rng.standard_normal((750, 1, 2)); path = 0.6 * np.sin(np.linspace(0, 2 * np.pi, 750))
    u1 = np.stack([e[..., 0], 0.2 * e[..., 0] + np.sqrt(0.96) * e[..., 1]], -1)
    u2 = np.stack([e[..., 0], path[:, None] * e[..., 0] + np.sqrt(1 - path[:, None] ** 2) * e[..., 1]], -1)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    for ax, u_, tr, name in zip(axs, (u1, u2), (np.full(750, 0.2), path), ("Constant correlation", "Changing correlation")):
        r = ewma_corr(u_, 0.97)[:, 0]; se = (1 - r ** 2) * np.sqrt(0.03 / 1.97)
        ax.fill_between(range(750), r - 1.96 * se, r + 1.96 * se, color=NAVY, alpha=0.15, lw=0); ax.plot(r, color=NAVY, lw=1.1, label=r"Estimate, $\kappa=0.97$"); ax.plot(tr, color=AMBER, lw=1.4, label="True value")
        ax.axhline(0, color="black", lw=0.5); ax.set_title(name, fontsize=9); ax.set_xlabel("Period $t$"); ax.set_ylim(-1, 1)
    axs[0].legend(fontsize=7, loc="lower right"); fig.tight_layout(); fig.savefig("figures/theory_corr.pdf"); plt.close(fig)
    return out


def batch_score(Y, lam, kap, train=100):
    """Sum of log predictive likelihoods of a TVP-VAR(1) with two variables for many samples. Y: T x n x 2."""
    T, n, K = Y.shape
    X = np.concatenate([np.ones((T - 1, n, 1)), Y[:-1]], -1); Z = Y[1:]
    XX = np.linalg.inv(np.einsum("tni,tnj->nij", X[:train], X[:train])); B = XX @ np.einsum("tni,tnj->nij", X[:train], Z[:train])
    U = Z[:train] - np.einsum("tni,nij->tnj", X[:train], B); S = np.einsum("tni,tnj->nij", U, U) / (train - 3)
    b = B.transpose(0, 2, 1).reshape(n, 6)
    P = np.einsum("nij,nkl->nikjl", S, XX).reshape(n, 6, 6)
    ll = np.zeros(n)
    for t in range(train, T - 1):
        H = np.zeros((n, 2, 6)); H[:, 0, :3] = X[t]; H[:, 1, 3:] = X[t]
        P = P / lam
        PH = P @ H.transpose(0, 2, 1); V = H @ PH + S
        v = Z[t] - (H @ b[:, :, None])[:, :, 0]
        d = V[:, 0, 0] * V[:, 1, 1] - V[:, 0, 1] ** 2
        Vi = np.stack([np.stack([V[:, 1, 1], -V[:, 0, 1]], -1), np.stack([-V[:, 0, 1], V[:, 0, 0]], -1)], -2) / d[:, None, None]
        ll += -np.log(2 * np.pi) - 0.5 * np.log(d) - 0.5 * np.einsum("ni,nij,nj->n", v, Vi, v)
        G = PH @ Vi
        b = b + (G @ v[:, :, None])[:, :, 0]; P = P - G @ PH.transpose(0, 2, 1); P = (P + P.transpose(0, 2, 1)) / 2
        S = kap * S + (1 - kap) * v[:, :, None] * v[:, None, :]
    return ll


def table_tuning(rng, T=1000, n=300):
    """How often does the log predictive likelihood select the correct type of model?"""
    lams, kaps = (0.98, 0.99, 1.0), (0.94, 0.97, 1.0)
    cases = (("Neither", 0, 0), ("Covariance only", 0, 1), ("Coefficients only", 1, 0), ("Both", 1, 1))
    rows, out = [], {}
    phase = np.linspace(0, 4 * np.pi, T)
    for name, da, ds in cases:
        a21 = 0.4 * np.sin(phase) * da; rho = 0.6 * np.cos(phase) * ds
        e = rng.standard_normal((T, n, 2)); Y = np.zeros((T, n, 2))
        for t in range(1, T):
            u1 = e[t, :, 0]; u2 = rho[t] * u1 + np.sqrt(1 - rho[t] ** 2) * e[t, :, 1]
            Y[t, :, 0] = 0.3 * Y[t - 1, :, 0] + u1; Y[t, :, 1] = a21[t] * Y[t - 1, :, 0] + 0.2 * Y[t - 1, :, 1] + u2
        sc = np.array([[batch_score(Y, l, k) for k in kaps] for l in lams]).reshape(9, n).argmax(0)
        l_, k_ = sc // 3 < 2, sc % 3 < 2
        out[name] = (l_.mean(), k_.mean())
        rows.append(f"{name} & {100 * l_.mean():.0f}\\% & {100 * k_.mean():.0f}\\%" + r" \\")
    write("tables/theory_tuning.tex", "\\begin{tabular}{@{}lcc@{}}\n\\toprule\nWhat changes in the true model & $\\lambda<1$ selected & $\\kappa<1$ selected \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return out


def volatile_case(rng, T=1000, n=300):
    """Constant coefficients and correlation, but volatility triples in two episodes. Is drift selected when kappa is fixed at 1?"""
    scale = np.ones(T); scale[400:500] = 3; scale[700:750] = 3
    e = rng.standard_normal((T, n, 2)) * scale[:, None, None]; Y = np.zeros((T, n, 2))
    for t in range(1, T):
        Y[t, :, 0] = 0.3 * Y[t - 1, :, 0] + e[t, :, 0]; Y[t, :, 1] = 0.2 * Y[t - 1, :, 1] + e[t, :, 1]
    wrong = {}
    for name, kaps in (("fixed", (1.0,)), ("free", (0.94, 0.97, 1.0))):
        sc = np.array([[batch_score(Y, l, k) for k in kaps] for l in (0.98, 0.99, 1.0)]).reshape(-1, n).argmax(0)
        wrong[name] = (sc // len(kaps) < 2).mean()
    return wrong


def figure_irf():
    """Responses at two dates that differ in the covariance matrix or in the coefficients."""
    A = [np.array([[0.5, 0.0], [-0.4, 0.2]]), np.array([[0.5, 0.0], [0.4, 0.2]])]
    S = [np.array([[1.0, -0.5], [-0.5, 1.0]]), np.array([[1.0, 0.5], [0.5, 1.0]])]
    def resp(a, s):
        B = np.linalg.cholesky(s); return [(np.linalg.matrix_power(a, h) @ B)[1, 0] for h in range(9)]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.3), sharey=True)
    axs[0].plot(resp(A[0], S[0]), "o-", color=NAVY, ms=3, lw=1.2, label="Date 1"); axs[0].plot(resp(A[0], S[1]), "s-", color=AMBER, ms=3, lw=1.2, label="Date 2"); axs[0].set_title(r"Only $\Sigma_t$ changes", fontsize=9)
    axs[1].plot(resp(A[0], S[0]), "o-", color=NAVY, ms=3, lw=1.2, label="Date 1"); axs[1].plot(resp(A[1], S[0]), "s-", color=AMBER, ms=3, lw=1.2, label="Date 2"); axs[1].set_title(r"Only $A_{1,t}$ changes", fontsize=9)
    for ax in axs:
        ax.axhline(0, color="black", lw=0.5); ax.set_xlabel("Horizon $h$")
    axs[0].set_ylabel("Response of variable 2"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figures/theory_irf.pdf"); plt.close(fig)


rng = np.random.default_rng(SEED)
table_count(); figure_irf(); co = table_corr(rng); tu = table_tuning(rng)
vo = volatile_case(rng); print("drift selected although coefficients are constant:", vo)
values = {"VolFixed": f"{100 * vo['fixed']:.0f}\\%", "VolFree": f"{100 * vo['free']:.0f}\\%", "SpurLow": f"{co[0.97][0]:.2f}", "SpurHigh": f"{co[0.97][1]:.2f}", "SpurSign": f"{100 * co[0.97][2]:.0f}\\%"}
write("theory_numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
print(values, tu); print(open("tables/theory_corr.tex").read(), open("tables/theory_count.tex").read())
