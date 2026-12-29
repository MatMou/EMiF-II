"""Simulated illustrations and critical values for Chapters 1 to 4 of the notes.

Everything here is simulated with a fixed seed or tabulated from MacKinnon (1996).
Run from the week01 folder: python _build/theory.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from statsmodels.tsa.adfvalues import mackinnoncrit

SEED = 20270101
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A93A0"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "mathtext.fontset": "cm"})


def df_tstat(y):
    """t statistics of theta in dy = c + theta*y(-1) + u, for each column of y."""
    lag, dy = y[:-1], np.diff(y, axis=0)
    lag, dy = lag - lag.mean(0), dy - dy.mean(0)
    sxx = (lag ** 2).sum(0)
    b = (lag * dy).sum(0) / sxx
    s2 = ((dy - b * lag) ** 2).sum(0) / (len(dy) - 2)
    return b / np.sqrt(s2 / sxx)


def slope_stats(y, x):
    """Slope t statistic, R2 and Durbin-Watson of y on a constant and x, by column."""
    n = len(y)
    x, y = x - x.mean(0), y - y.mean(0)
    sxx = (x ** 2).sum(0)
    b = (x * y).sum(0) / sxx
    e = y - b * x
    rss = (e ** 2).sum(0)
    return (b / np.sqrt(rss / (n - 2) / sxx), 1 - rss / (y ** 2).sum(0),
            (np.diff(e, axis=0) ** 2).sum(0) / rss)


def figure_paths(rng):
    u = rng.standard_normal(200)
    walk, ar = np.cumsum(u), np.zeros(200)
    for t in range(1, 200):
        ar[t] = 0.8 * ar[t - 1] + u[t]
    drift = 0.15 * np.arange(1, 201)
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5))
    ax[0].plot(walk, color=NAVY, lw=1.1, label=r"$\phi=1$")
    ax[0].plot(ar, color=AMBER, lw=1.0, label=r"$\phi=0.8$")
    ax[0].axhline(0, color=GREY, lw=0.6)
    ax[1].plot(drift + walk, color=NAVY, lw=1.1, label="Random walk with drift")
    ax[1].plot(drift + ar, color=AMBER, lw=1.0, label="Trend plus AR(1)")
    ax[1].plot(drift, color=GREY, lw=0.8, ls="--", label=r"Trend line $\mu t$")
    for a in ax:
        a.set_xlabel("Period $t$"); a.legend(fontsize=7.5)
    ax[0].set_ylabel("$y_t$")
    fig.tight_layout(); fig.savefig("figures/theory_paths.pdf"); plt.close(fig)


def figure_df(rng, n=100000, T=100):
    t = np.concatenate([df_tstat(np.cumsum(rng.standard_normal((T + 1, 10000)), axis=0))
                        for _ in range(n // 10000)])
    grid = np.linspace(-5, 4, 300)
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    ax.hist(t, bins=120, range=(-5, 4), density=True, color=NAVY, alpha=0.45,
            label="Dickey–Fuller statistic")
    ax.plot(grid, norm.pdf(grid), color=AMBER, lw=1.4, label="Standard normal")
    q = np.quantile(t, 0.05)
    ax.axvline(q, color=NAVY, lw=1, ls="--"); ax.axvline(-1.645, color=AMBER, lw=1, ls="--")
    ax.set_xlabel(r"$t$ statistic of $\hat\vartheta$"); ax.set_ylabel("Density")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout(); fig.savefig("figures/theory_df.pdf"); plt.close(fig)
    return q, (t < -1.645).mean()


def power_table(rng, n=20000):
    out = {}
    for T in (50, 100, 250):
        crit = mackinnoncrit(1, "c", T)[1]
        for phi in (0.80, 0.90, 0.95):
            y = np.zeros((T + 201, n))
            for t in range(1, T + 201):
                y[t] = phi * y[t - 1] + rng.standard_normal(n)
            out[T, phi] = (df_tstat(y[200:]) < crit).mean()
    rows = [f"${T}$ & " + " & ".join(f"{100 * out[T, p]:.0f}\\%" for p in (0.80, 0.90, 0.95)) + r" \\"
            for T in (50, 100, 250)]
    write("tables/theory_power.tex", r"""\begin{tabular}{@{}lccc@{}}
\toprule
$T$ & $\phi=0.80$ & $\phi=0.90$ & $\phi=0.95$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return out


def spurious_table(rng, n=10000):
    rows, out = [], {}
    for T in (50, 200, 1000):
        res = [[], [], [], []]
        for _ in range(10):
            a, b = (np.cumsum(rng.standard_normal((T, n // 10)), axis=0) for _ in range(2))
            t, r2, dw = slope_stats(a, b)
            td = slope_stats(np.diff(a, axis=0), np.diff(b, axis=0))[0]
            for store, v in zip(res, (t, r2, dw, td)):
                store.append(v)
        t, r2, dw, td = (np.concatenate(v) for v in res)
        out[T] = ((abs(t) > 1.96).mean(), np.median(abs(t)), np.median(r2), (r2 > 0.5).mean(),
                  np.median(dw), (abs(td) > 1.96).mean())
        o = out[T]
        rows.append(f"{T} & {100*o[0]:.0f}\\% & {o[1]:.1f} & {o[2]:.2f} & {100*o[3]:.0f}\\% & "
                    f"{o[4]:.2f} & {100*o[5]:.1f}\\% \\\\")
    write("tables/theory_spurious.tex", r"""\begin{tabular}{@{}rcccccc@{}}
\toprule
 & \multicolumn{5}{c}{Levels} & Changes \\
\cmidrule(lr){2-6}\cmidrule(l){7-7}
$T$ & Reject $b=0$ & Median $|t|$ & Median $R^2$ & $R^2>0.5$ & Median $DW$ & Reject $b=0$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return out


def critical_values():
    rows = []
    for T in (25, 50, 100, 250, 500):
        a, b, c = (mackinnoncrit(1, "c", T), mackinnoncrit(1, "ct", T), mackinnoncrit(2, "c", T))
        rows.append(f"{T} & " + " & ".join(f"${v:.2f}$" for s in (a, b, c) for v in s) + r" \\")
    write("tables/theory_crit.tex", r"""\begin{tabular}{@{}rccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{Unit root, constant} & \multicolumn{3}{c}{Unit root, trend} & \multicolumn{3}{c}{Engle--Granger} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
$T$ & 1\% & 5\% & 10\% & 1\% & 5\% & 10\% & 1\% & 5\% & 10\% \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def toy_df():
    """The eight-observation Dickey-Fuller illustration of Chapter 2."""
    y = np.array([2.0, 2.6, 2.3, 3.1, 2.9, 3.4, 3.0, 3.6])
    lag, dy = y[:-1], np.diff(y)
    sxx = ((lag - lag.mean()) ** 2).sum()
    sxy = ((lag - lag.mean()) * (dy - dy.mean())).sum()
    th = sxy / sxx
    c = dy.mean() - th * lag.mean()
    rss = ((dy - c - th * lag) ** 2).sum()
    se = np.sqrt(rss / 5 / sxx)
    return dict(ToyLagMean=f"{lag.mean():.4f}", ToyDiffMean=f"{dy.mean():.4f}", ToySxx=f"{sxx:.4f}",
                ToySxy=f"{sxy:.4f}", ToyTheta=f"{th:.3f}", ToyC=f"{c:.3f}", ToyRss=f"{rss:.4f}",
                ToySe=f"{se:.3f}", ToyT=f"{th/se:.2f}")


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


rng = np.random.default_rng(SEED)
figure_paths(rng)
q05, size = figure_df(rng)
power, spur = power_table(rng), spurious_table(rng)
critical_values()
values = toy_df() | dict(
    SimDfQuantile=f"{q05:.2f}", SimDfSize=f"{100*size:.0f}\\%",
    SimPowerLow=f"{100*power[100, 0.95]:.0f}\\%", SimPowerHigh=f"{100*power[250, 0.80]:.0f}\\%",
    SpurRejSmall=f"{100*spur[50][0]:.0f}\\%", SpurRejLarge=f"{100*spur[1000][0]:.0f}\\%",
    SpurTSmall=f"{spur[50][1]:.1f}", SpurTLarge=f"{spur[1000][1]:.1f}",
    SpurRsq=f"{spur[1000][2]:.2f}", SpurDiff=f"{100*spur[1000][5]:.1f}\\%")
write("theory_numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
print(values); print(open("tables/theory_crit.tex").read()); print(open("tables/theory_spurious.tex").read()); print(open("tables/theory_power.tex").read())
