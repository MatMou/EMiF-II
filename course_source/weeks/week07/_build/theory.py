"""Simulations, figures and tables for Chapters 1 to 4. Run from the week07 folder: python _build/theory.py"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bekk import fit, robust_cov

SEED = 20270701
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A93A0"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def table_count():
    rows = []
    for N in (2, 3, 5, 10):
        n = N * (N + 1) // 2
        rows.append(f"{N} & {n} & {n * (1 + 2 * n):,} & {3 * n} & {n + 2 * N * N} & {n + 2 * N} & {n + 2}" + r" \\")
    write("tables/theory_count.tex", "\\begin{tabular}{@{}ccccccc@{}}\n\\toprule\nAssets $N$ & Elements $n_h$ & VECH & Diagonal VECH & BEKK & Diagonal BEKK & Scalar BEKK \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def garch_factor(rng, T, a=0.08, b=0.90):
    h, f = np.empty(T), np.empty(T); h[0] = 1.0
    z = rng.standard_normal(T)
    for t in range(T):
        if t:
            h[t] = 1 - a - b + a * f[t - 1] ** 2 + b * h[t - 1]
        f[t] = np.sqrt(h[t]) * z[t]
    return f


def figure_psd(rng, T=1500):
    """Different decay factors for variances and covariance can give a correlation outside [-1, 1]."""
    f = garch_factor(rng, T, 0.12, 0.86); e = np.column_stack([f + 0.45 * rng.standard_normal(T), f + 0.45 * rng.standard_normal(T)])
    def ew(x, lam):
        h = np.empty(T); h[0] = x[:50].mean()
        for t in range(1, T):
            h[t] = lam * h[t - 1] + (1 - lam) * x[t - 1]
        return h
    c = ew(e[:, 0] * e[:, 1], 0.97)
    mixed = c / np.sqrt(ew(e[:, 0] ** 2, 0.92) * ew(e[:, 1] ** 2, 0.92))
    same = ew(e[:, 0] * e[:, 1], 0.94) / np.sqrt(ew(e[:, 0] ** 2, 0.94) * ew(e[:, 1] ** 2, 0.94))
    fig, ax = plt.subplots(figsize=(5.8, 2.3))
    ax.plot(mixed, color=AMBER, lw=0.9, label=r"$\lambda=0.92$ for variances, $0.97$ for the covariance"); ax.plot(same, color=NAVY, lw=1.0, label=r"$\lambda=0.94$ for all elements")
    ax.axhline(1, color="black", lw=0.8, ls="--"); ax.set_xlabel("Period $t$"); ax.set_ylabel("Implied correlation"); ax.legend(fontsize=7, loc="upper left"); ax.set_ylim(0, max(3, mixed.max() * 1.25))
    fig.tight_layout(); fig.savefig("figures/theory_psd.pdf"); plt.close(fig)
    return (mixed[50:] > 1).mean()


def figure_news():
    """Variance of asset 2 after a shock to asset 1, for three values of a12."""
    x = np.linspace(-4, 4, 201)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    for ax, e2, name in zip(axs, (0.0, 2.0), (r"$\varepsilon_{2,t-1}=0$", r"$\varepsilon_{2,t-1}=2$")):
        for a12, c in ((0.0, GREY), (0.1, AMBER), (0.2, NAVY)):
            ax.plot(x, 0.05 + (a12 * x + 0.25 * e2) ** 2 + 0.9, color=c, lw=1.4, label=f"$a_{{12}}={a12:g}$")
        ax.set_title(name, fontsize=9); ax.set_xlabel(r"Shock to asset 1, $\varepsilon_{1,t-1}$")
    axs[0].set_ylabel("Variance $h_{22,t}$"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figures/theory_news.pdf"); plt.close(fig)


def simulate_diagonal(rng, T):
    """Diagonal BEKK with unconditional variances of 1 and 1.5 and a correlation of 0.6: no spillovers."""
    A, B = np.diag([0.28, 0.22]), np.diag([0.95, 0.965]); Hb = np.array([[1, 0.6 * np.sqrt(1.5)], [0.6 * np.sqrt(1.5), 1.5]])
    C = Hb - A @ Hb @ A - B @ Hb @ B; H, e = Hb.copy(), np.empty((T, 2))
    for t in range(T):
        if t:
            H = C + A @ np.outer(e[t - 1], e[t - 1]) @ A + B @ H @ B
        e[t] = np.linalg.cholesky(H) @ rng.standard_normal(2)
    return e


def simulate_factor(rng, T):
    """One common factor with GARCH volatility; asset 1 has little own noise, asset 2 much. No transmission."""
    f = garch_factor(rng, T)
    return np.column_stack([f + 0.3 * rng.standard_normal(T), f + 1.2 * rng.standard_normal(T)])


def table_size(rng, T=3000, n=200):
    out, rows = {}, []
    for name, sim in (("Diagonal BEKK, no common factor", simulate_diagonal), ("Common volatility factor", simulate_factor)):
        rej = np.zeros(2); ok = 0
        for _ in range(n):
            e = sim(rng, T); e -= e.mean(0)
            p, _ = fit(e)
            try:
                V = robust_cov(p, e); w = [p[ix] @ np.linalg.solve(V[np.ix_(ix, ix)], p[ix]) for ix in ([4, 8], [5, 9])]
            except np.linalg.LinAlgError:
                continue
            if min(w) < 0:
                continue
            rej += np.array(w) > chi2.ppf(0.95, 2); ok += 1
        out[name] = np.round(rej / ok, 2)
        rows.append(f"{name} & {100 * out[name][0]:.0f}\\% & {100 * out[name][1]:.0f}\\%" + r" \\"); print(name, rej / ok, ok)
    write("tables/theory_size.tex", "\\begin{tabular}{@{}lcc@{}}\n\\toprule\nTrue model & Asset 1 $\\to$ asset 2 & Asset 2 $\\to$ asset 1 \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return out


rng = np.random.default_rng(SEED)
table_count(); share = figure_psd(rng); figure_news(); s = table_size(rng)
values = {"PsdShare": f"{100 * share:.0f}\\%", "SizeA": f"{100 * s['Diagonal BEKK, no common factor'][0]:.0f}\\%", "SizeB": f"{100 * s['Diagonal BEKK, no common factor'][1]:.0f}\\%",
          "FacA": f"{100 * s['Common volatility factor'][0]:.0f}\\%", "FacB": f"{100 * s['Common volatility factor'][1]:.0f}\\%"}
write("theory_numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
print(values); print(open("tables/theory_count.tex").read())
