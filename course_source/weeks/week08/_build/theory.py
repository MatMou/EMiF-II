"""Simulations, figures and tables for Chapters 1 to 4. Run from the week08 folder: python _build/theory.py"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dcc import corr_terms, dcc_path, fit_dcc, moments

SEED = 20270801
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A93A0"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def draw(rng, rho):
    """Standard normal pairs with correlation rho[t]."""
    e = rng.standard_normal((len(rho), 2))
    return np.column_stack([e[:, 0], rho * e[:, 0] + np.sqrt(1 - rho ** 2) * e[:, 1]])


def simulate_dcc(rng, T, a, b, q):
    """Data from a DCC model with unconditional correlation q."""
    z, Q, r = np.empty((T, 2)), np.array([1.0, q, 1.0]), np.empty(T)
    e = rng.standard_normal((T, 2))
    for t in range(T):
        if t:
            x, y = z[t - 1]; Q = (1 - a - b) * np.array([1, q, 1]) + a * np.array([x * x, x * y, y * y]) + b * Q
        r[t] = Q[1] / np.sqrt(Q[0] * Q[2]); z[t] = e[t, 0], r[t] * e[t, 0] + np.sqrt(1 - r[t] ** 2) * e[t, 1]
    return z, r


def table_count():
    rows = []
    for N in (2, 5, 10, 50):
        c = N * (N - 1) // 2
        rows.append(f"{N} & {c:,} & {3 * N + c:,} & {3 * N} & {c:,} & 2 & {N * (N + 1) // 2 + 2 * N * N:,}" + r" \\")
    write("tables/theory_count.tex", "\\begin{tabular}{@{}ccccccc@{}}\n\\toprule\n & & & \\multicolumn{3}{c}{DCC} & \\\\\n\\cmidrule(lr){4-6}\nAssets $N$ & Correlations & CCC & Step 1 & $\\bar Q$ (sample) & Step 2 & BEKK \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def figure_paths(rng, T=750):
    z, r = simulate_dcc(rng, T, 0.04, 0.95, 0.3); m = moments(z)
    fig, ax = plt.subplots(figsize=(5.9, 2.4))
    ax.plot(r, color="black", lw=1.3, label="True correlation, $a=0.04$, $b=0.95$")
    for a, b, c in ((0.01, 0.98, AMBER), (0.10, 0.80, GREY)):
        ax.plot(dcc_path(a, b, 0.0, z, *m), color=c, lw=0.9, label=f"DCC with $a={a}$, $b={b}$")
    ax.axhline(np.corrcoef(z.T)[0, 1], color=NAVY, ls="--", lw=0.9, label="CCC"); ax.set_xlabel("Period $t$"); ax.set_ylabel("Correlation"); ax.set_ylim(-0.75, 1.25); ax.set_yticks([-0.5, 0, 0.5, 1]); ax.legend(fontsize=6.5, ncol=2, loc="upper center")
    fig.tight_layout(); fig.savefig("figures/theory_paths.pdf"); plt.close(fig)


def table_test(rng, n=1000):
    """LR statistic of DCC against CCC: distribution under constant correlation, and power."""
    rows, out = [], {}
    for T in (1000, 3000):
        stat, est = [], []
        for _ in range(n):
            z = draw(rng, np.full(T, 0.3)); z = (z - z.mean(0)) / z.std(0)
            p, l = fit_dcc(z); stat.append(2 * (l - corr_terms((0, 0), z).sum())); est.append(p)
        stat, est = np.array(stat), np.array(est); crit = np.quantile(stat, (0.90, 0.95, 0.99))
        pw = []
        for a, b in ((0.01, 0.98), (0.04, 0.95)):
            s = []
            for _ in range(200):
                z, _r = simulate_dcc(rng, T, a, b, 0.3); z = (z - z.mean(0)) / z.std(0)
                s.append(2 * (fit_dcc(z)[1] - corr_terms((0, 0), z).sum()))
            pw.append((np.array(s) > crit[1]).mean())
        out[T] = dict(crit=crit, big=(est[:, 0] > 0.01).mean(), over=(stat > 5.99).mean(), power=pw)
        rows.append(f"{T:,} & " + " & ".join(f"{c:.1f}" for c in crit) + f" & {100 * out[T]['over']:.1f}\\% & {100 * pw[0]:.0f}\\% & {100 * pw[1]:.0f}\\%" + r" \\")
    write("tables/theory_test.tex", "\\begin{tabular}{@{}ccccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{Critical value} & Rejections & \\multicolumn{2}{c}{Power (5\\%)} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){6-7}\n$T$ & 10\\% & 5\\% & 1\\% & with 5.99 & $a=0.01$ & $a=0.04$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return out


def figure_loss():
    """Relative increase of the volatility of the minimum-variance portfolio if a wrong correlation is used."""
    s1, s2 = 1.0, 0.5; x = np.linspace(-0.9, 0.9, 181)
    def w(r):
        h = r * s1 * s2; return (s2 ** 2 - h) / (s1 ** 2 + s2 ** 2 - 2 * h)
    def vol(v, r):
        return np.sqrt(v ** 2 * s1 ** 2 + (1 - v) ** 2 * s2 ** 2 + 2 * v * (1 - v) * r * s1 * s2)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4))
    axs[0].plot(x, 100 * w(x), color=NAVY, lw=1.4); axs[0].set_xlabel(r"Correlation $\rho$"); axs[0].set_ylabel("Weight of asset 1 (%)"); axs[0].axhline(0, color="black", lw=0.5)
    for tr, c in ((-0.5, NAVY), (0.0, GREY), (0.5, AMBER)):
        axs[1].plot(x, 100 * (vol(w(x), tr) / vol(w(tr), tr) - 1), color=c, lw=1.4, label=rf"True $\rho={tr:g}$")
    axs[1].set_ylim(0, 40); axs[1].set_xlabel("Correlation used"); axs[1].set_ylabel("Extra volatility (%)"); axs[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figures/theory_loss.pdf"); plt.close(fig)
    loss = lambda used, tr: 100 * (vol(w(used), tr) / vol(w(tr), tr) - 1)
    return loss(-0.1, -0.5), loss(-0.1, 0.5)


def figure_news(a=0.05, b=0.93, g=0.04, rho0=0.3):
    """Correlation on the next day as a function of the two residuals, starting from Q = [1, rho0; rho0, 1]."""
    x = np.linspace(-3, 3, 121); X, Y = np.meshgrid(x, x); nx, ny = np.minimum(X, 0), np.minimum(Y, 0)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    n12 = 0.5 * rho0                                            # rough value; it only shifts the level of the second panel
    for ax, gg, name in zip(axs, (0.0, g), ("DCC", "Asymmetric DCC")):
        c = 1 - a - b
        q11 = c - gg * 0.5 + a * X ** 2 + gg * nx ** 2 + b; q22 = c - gg * 0.5 + a * Y ** 2 + gg * ny ** 2 + b
        r = (c * rho0 - gg * n12 + a * X * Y + gg * nx * ny + b * rho0) / np.sqrt(q11 * q22)
        cs = ax.contour(x, x, r, levels=np.arange(-0.2, 0.71, 0.1), colors=[NAVY], linewidths=0.9); ax.clabel(cs, fontsize=6.5, fmt="%.1f")
        ax.set_title(name, fontsize=9); ax.set_xlabel("$z_{1,t-1}$"); ax.axhline(0, color=GREY, lw=0.5); ax.axvline(0, color=GREY, lw=0.5)
    axs[0].set_ylabel("$z_{2,t-1}$"); fig.tight_layout(); fig.savefig("figures/theory_news.pdf"); plt.close(fig)


rng = np.random.default_rng(SEED)
figure_news(); table_count(); figure_paths(rng); lo = figure_loss(); t = table_test(rng)
values = {"CritFive": f"{t[3000]['crit'][1]:.1f}", "OverBig": f"{100 * t[3000]['over']:.1f}\\%", "LossNeg": f"{lo[0]:.1f}", "LossPos": f"{lo[1]:.1f}"}
write("theory_numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
print(values, t); print(open("tables/theory_count.tex").read())
