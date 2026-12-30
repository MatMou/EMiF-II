"""Simulations, tables and figures of the theory chapters. Run from the week10 folder. Seed 20271001."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A93A0", "#A23B2A"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})
rng = np.random.default_rng(20271001); P = 0.05


def quantile_regression(y, x, p):
    X = np.column_stack([np.ones(len(y)), x])
    return -linprog(-y, A_eq=X.T, b_eq=(1 - p) * X.sum(0), bounds=(0, 1), method="highs").eqlin.marginals


def t5(n):
    """Student t with 5 degrees of freedom, scaled to unit variance."""
    return rng.standard_t(5, n) * np.sqrt(3 / 5)


def measures(m, x):
    c = np.quantile(m, P); es, mes = -m[m <= c].mean(), -x[m <= c].mean()
    beta = np.cov(x, m)[0, 1] / m.var(ddof=1)
    b = quantile_regression(m, x, P)[1]
    return mes, beta * es, -b * (np.quantile(x, P) - np.median(x))


# conditioning regions
m = t5(1500); x = 1.2 * m + 0.9 * t5(1500); qm, qx = np.quantile(m, P), np.quantile(x, P); tail = m <= qm
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.7))
ax[0].plot(m[~tail], x[~tail], ".", color=GREY, ms=2); ax[0].plot(m[tail], x[tail], ".", color=RED, ms=3.5); ax[0].axvline(qm, color="black", lw=0.8, ls="--"); ax[0].axhline(x[tail].mean(), color=NAVY, lw=1.3)
ax[0].text(6.0, x[tail].mean() + 0.3, r"$-MES_i$", color=NAVY, fontsize=8, ha="right"); ax[0].set_xlabel("System return"); ax[0].set_ylabel("Return of institution $i$"); ax[0].set_title("MES: condition on the system", fontsize=9)
a, b = quantile_regression(m, x, P); g = np.array([-7.0, 7.0])
ax[1].plot(x, m, ".", color=GREY, ms=2); ax[1].plot(g, a + b * g, color=NAVY, lw=1.3)
for v, l in ((qx, "$-VaR_i$"), (np.median(x), "median")):
    ax[1].plot([v, v], [-7, a + b * v], color="black", lw=0.8, ls="--"); ax[1].plot(v, a + b * v, "o", color=RED, ms=4); ax[1].text(v + 0.15, -6.6, l, fontsize=7.5)
ax[1].set_xlabel("Return of institution $i$"); ax[1].set_ylabel("System return"); ax[1].set_title("CoVaR: condition on the institution", fontsize=9)
for a_ in ax:
    a_.set_xlim(-7, 7); a_.set_ylim(-7, 7)
fig.tight_layout(); fig.savefig("figures/theory_regions.pdf"); plt.close(fig)

# linear and nonlinear dependence with the same beta
N = 1_000_000; m = t5(N); down = np.minimum(m + 1, 0); xa = m; xb = 0.8 * m + 0.9 * down; k = np.cov(xb, m)[0, 1] / m.var(); xa = k * m; xb = xb - xb.mean()
c = np.quantile(m, P); es = -m[m <= c].mean(); mesa, mesb = -xa[m <= c].mean(), -xb[m <= c].mean()
print("beta", k, "ES", es, "MES linear", mesa, "MES nonlinear", mesb, "ratio", mesb / (k * es))
fig, ax = plt.subplots(figsize=(5.0, 2.4)); g = np.linspace(-5, 5, 300); shift = (0.8 * m + 0.9 * down).mean()
ax.plot(g, k * g, color=GREY, lw=1.4, label="Bank A: linear"); ax.plot(g, 0.8 * g + 0.9 * np.minimum(g + 1, 0) - shift, color=NAVY, lw=1.4, label="Bank B: stronger reaction to falls")
ax.axvline(c, color="black", lw=0.8, ls="--"); ax.text(c - 0.1, 3.2, "tail", fontsize=8, ha="right"); ax.set_xlabel("System return"); ax.set_ylabel(r"$\mathrm{E}[R_i\,|\,R_s]$"); ax.legend(fontsize=7, loc="lower right"); fig.tight_layout(); fig.savefig("figures/theory_nonlinear.pdf"); plt.close(fig)

# SRISK relative to equity
kk = 0.08; L = np.linspace(1, 30, 200); fig, ax = plt.subplots(figsize=(5.0, 2.4))
for l, col in ((0.2, GREY), (0.4, AMBER), (0.6, NAVY)):
    ax.plot(L, kk * L - 1 + (1 - kk) * l, color=col, lw=1.4, label=f"$LRMES={l}$")
ax.axhline(0, color="black", lw=0.7); ax.set_xlabel(r"Leverage $(\mathcal{D}+\mathcal{E})/\mathcal{E}$"); ax.set_ylabel(r"$SRISK/\mathcal{E}$"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig("figures/theory_srisk.pdf"); plt.close(fig)

# precision of the estimates and of the ranking
R = 2000; rows = []; num = {}
big = 2_000_000; m = t5(big); c = np.quantile(m, P); ES = -m[m <= c].mean()
xs = 1.2 * m[:400_000] + t5(400_000); true_d = measures(m[:400_000], xs)[2]
for T, word in ((250, "Year"), (500, "Two"), (1000, "Four"), (2500, "Ten")):
    out = np.empty((R, 2, 3))
    for i in range(R):
        m = t5(T); out[i, 0] = measures(m, 1.2 * m + t5(T)); out[i, 1] = measures(m, 1.0 * m + t5(T))
    se = 100 * out[:, 0].std(0) / np.array([1.2 * ES, 1.2 * ES, true_d]); win = 100 * (out[:, 0] > out[:, 1]).mean(0)
    rows.append(f"{T:,} & {0.05 * T:.0f} & " + " & ".join(f"{v:.0f}\\%" for v in se) + " & " + " & ".join(f"{v:.0f}\\%" for v in win) + r" \\"); print(rows[-1])
    num |= {f"SeMes{word}": f"{se[0]:.0f}", f"SeCov{word}": f"{se[2]:.0f}", f"WinMes{word}": f"{win[0]:.0f}", f"WinBeta{word}": f"{win[1]:.0f}", f"WinCov{word}": f"{win[2]:.0f}"}
open("tables/theory_precision.tex", "w").write("\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n & & \\multicolumn{3}{c}{Relative standard error} & \\multicolumn{3}{c}{Correct ranking of A and B} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\nDays & Tail days & $\\mathit{MES}$ & $\\hat\\beta\\,\\mathit{ES}$ & $\\Delta\\mathit{CoVaR}$ & $\\mathit{MES}$ & $\\hat\\beta\\,\\mathit{ES}$ & $\\Delta\\mathit{CoVaR}$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
num |= {"NlBeta": f"{k:.2f}", "NlEs": f"{es:.2f}", "NlMesA": f"{mesa:.2f}", "NlMesB": f"{mesb:.2f}", "NlMore": f"{100 * (mesb / mesa - 1):.0f}"}
open("theory_numbers.tex", "w").write("".join(f"\\newcommand{{\\{a}}}{{{b}}}\n" for a, b in num.items())); print(num)
