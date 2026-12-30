"""Simulations, tables and figures of the theory chapters. Run from the week11 folder. Seed 20271101."""
import itertools
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from connect import gfevd, indices, ols_var, tvp_var

NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A93A0", "#A23B2A"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})
rng = np.random.default_rng(20271101); num = {}

# ---------- ordering ----------
A = np.array([[0.5, 0.1, 0.0], [0.3, 0.4, 0.0], [0.1, 0.2, 0.4]]); S = np.array([[1.0, 0.6, 0.5], [0.6, 1.0, 0.4], [0.5, 0.4, 1.0]]); H = 10


def cholesky_fevd(A, S, order):
    """Variance decomposition with the Cholesky factor for a given order of the variables."""
    o = list(order); L = np.zeros_like(S); C = np.linalg.cholesky(S[np.ix_(o, o)]); L[np.ix_(o, o)] = C
    F, num_, F0 = np.eye(3), np.zeros((3, 3)), None
    for _ in range(H):
        num_ += (F @ L) ** 2; F = F @ A
    return num_ / num_.sum(1, keepdims=True)


rows, T_, N1 = [], [], []
for o in itertools.permutations(range(3)):
    t = indices(cholesky_fevd(A, S, o)); T_.append(t[0]); N1.append(t[3])
    rows.append(f"Cholesky, order {', '.join(str(i + 1) for i in o)} & {t[0]:.1f} & " + " & ".join(f"${v:.1f}$" for v in t[3]) + r" \\")
t = indices(gfevd([A], S, H)); rows.append("\\midrule\nGeneralised & " + f"{t[0]:.1f} & " + " & ".join(f"${v:.1f}$" for v in t[3]) + r" \\"); print("\n".join(rows))
open("tables/theory_order.tex", "w").write("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & Total & \\multicolumn{3}{c}{$\\mathit{NET}_i$} \\\\\n\\cmidrule(l){3-5}\nDecomposition & index & Variable 1 & Variable 2 & Variable 3 \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
N1 = np.array(N1); num |= {"OrdLo": f"{min(T_):.0f}", "OrdHi": f"{max(T_):.0f}", "OrdNetLo": f"{N1[:, 1].min():.0f}", "OrdNetHi": f"{N1[:, 1].max():.0f}", "OrdGen": f"{t[0]:.0f}"}

# ---------- index of unconnected series ----------
rows = []
for K in (4, 8):
    c = []
    for T in (100, 200, 500, 1500):
        v = []
        for _ in range(1000):
            y = np.zeros((T + 50, K)); e = rng.standard_normal((T + 50, K))
            for s in range(1, T + 50):
                y[s] = 0.6 * y[s - 1] + e[s]
            a = ols_var(y[50:]); v.append(indices(gfevd(*a[:2]))[0])
        c.append(np.mean(v)); num[f"Zero{'Four' if K == 4 else 'Eight'}{ {100: 'A', 200: 'B', 500: 'C', 1500: 'D'}[T]}"] = f"{np.mean(v):.0f}"
    f = []
    for kap in (0.97, 0.99):
        v = []
        for _ in range(100):
            y = np.zeros((900, K)); e = rng.standard_normal((900, K))
            for s in range(1, 900):
                y[s] = 0.6 * y[s - 1] + e[s]
            B, Q, _l = tvp_var(y, 0.99, kap); v.append(np.mean([indices(gfevd([b[:, 1:]], q))[0] for b, q in zip(B[200::50], Q[200::50])]))
        f.append(np.mean(v))
    rows.append(f"{K} & " + " & ".join(f"{x:.1f}" for x in c) + " & " + " & ".join(f"{x:.1f}" for x in f) + r" \\"); print(rows[-1])
    if K == 8:
        num |= {"ZeroTvpA": f"{f[0]:.0f}", "ZeroTvpB": f"{f[1]:.0f}"}
open("tables/theory_zero.tex", "w").write("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{4}{c}{Constant VAR, sample size $T$} & \\multicolumn{2}{c}{TVP-VAR, $\\lambda=0.99$} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(l){6-7}\n$K$ & 100 & 200 & 500 & 1,500 & $\\kappa=0.97$ & $\\kappa=0.99$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------- common shock, unchanged links ----------
K, T = 4, 1100; A = 0.5 * np.eye(K) + 0.05 * (1 - np.eye(K)); load = np.array([0.7, 0.6, 0.5, 0.6]); sf = np.where((np.arange(T) >= 600) & (np.arange(T) < 800), 6.0, 1.0)
Sig = lambda v: v * np.outer(load, load) + np.eye(K) * 0.8
y = np.zeros((T, K))
for s in range(1, T):
    y[s] = A @ y[s - 1] + load * np.sqrt(sf[s]) * rng.standard_normal() + np.sqrt(0.8) * rng.standard_normal(K)
true = np.array([indices(gfevd([A], Sig(v)))[0] for v in sf]); num |= {"ComLo": f"{true[0]:.0f}", "ComHi": f"{true[700]:.0f}"}
B, Q, _l = tvp_var(y, 0.99, 0.97); tv = [indices(gfevd([b[:, 1:]], q))[0] for b, q in zip(B, Q)]; ro = [indices(gfevd(*ols_var(y[s - 200:s])[:2]))[0] for s in range(200, T + 1)]
fig, ax = plt.subplots(figsize=(5.9, 2.5)); ax.plot(np.arange(200, T + 1), ro, color=AMBER, lw=1.2, label="Rolling VAR, 200 periods"); ax.plot(np.arange(157, T), tv, color=NAVY, lw=1.1, label="TVP-VAR"); ax.plot(true, color="black", lw=0.9, ls="--", label="True index")
ax.set_xlim(400, T); ax.set_ylim(15, 75); ax.set_xlabel("Period"); ax.set_ylabel("Total index"); ax.legend(fontsize=7, ncol=3, loc="upper center"); fig.tight_layout(); fig.savefig("figures/theory_common.pdf"); plt.close(fig)

# ---------- index as a function of the correlation, and persistence ----------
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.4)); r = np.linspace(0, 0.99, 100)
for K, c in ((2, GREY), (4, AMBER), (8, NAVY)):
    ax[0].plot(r, 100 * (K - 1) * r ** 2 / (1 + (K - 1) * r ** 2), color=c, lw=1.4, label=f"$K={K}$")
ax[0].set_xlabel(r"Correlation $\rho$ of all pairs"); ax[0].set_ylabel("Total index, $H=1$"); ax[0].legend(fontsize=7)
A0 = np.array([[0.6, 0.0], [0.5, 0.4]])
for rho, c in ((0.0, GREY), (0.5, NAVY)):
    ax[1].plot(range(1, 13), [indices(gfevd([A0], np.array([[1, rho], [rho, 1]]), h))[0] for h in range(1, 13)], "o-", color=c, ms=3, lw=1.2, label=rf"$\rho={rho}$")
ax[1].set_xlabel("Horizon $H$"); ax[1].set_ylabel("Total index"); ax[1].set_ylim(0, 45); ax[1].legend(fontsize=7); fig.tight_layout(); fig.savefig("figures/theory_index.pdf"); plt.close(fig)
open("theory_numbers.tex", "w").write("".join(f"\\newcommand{{\\{a}}}{{{b}}}\n" for a, b in num.items())); print(num)
