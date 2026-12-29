"""Simulated illustrations and critical values for Chapters 1 to 4 of the notes.

Simulated data with a fixed seed. Run from the week02 folder: python _build/theory.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 20270201
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A93A0"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})

# 5% critical values of MacKinnon, Haug and Michelis (1999): {case: {K-m: (trace, max)}}
CRIT = {"restricted": {1: (9.16, 9.16), 2: (20.26, 15.89), 3: (35.19, 22.30)},
        "unrestricted": {1: (3.84, 3.84), 2: (15.49, 14.26), 3: (29.80, 21.13)}}


def eigenvalues(y, case):
    """Squared canonical correlations of dy and y(-1), no lagged changes.

    y has shape (replications, T+1, K). 'restricted' puts the constant inside the
    long-run relation, 'unrestricted' outside.
    """
    dy, lag = np.diff(y, axis=1), y[:, :-1]
    if case == "restricted":
        lag = np.concatenate([lag, np.ones(lag.shape[:2] + (1,))], axis=2)
    else:
        dy, lag = dy - dy.mean(1, keepdims=True), lag - lag.mean(1, keepdims=True)
    s00, s11 = dy.transpose(0, 2, 1) @ dy, lag.transpose(0, 2, 1) @ lag
    s01 = dy.transpose(0, 2, 1) @ lag
    m = np.linalg.solve(s00, s01) @ np.linalg.solve(s11, s01.transpose(0, 2, 1))
    return np.sort(np.linalg.eigvals(m).real, axis=1)[:, ::-1]


def check_critical_values(rng, T=1000, n=20000):
    """Simulate the null distributions and compare with the tabulated values."""
    for case in CRIT:
        for q in (1, 2, 3):
            tr, mx = [], []
            for _ in range(n // 1000):
                u = rng.standard_normal((1000, T, q))
                if case == "unrestricted":
                    u[:, :, 0] += 1.0       # the constant generates a trend in the levels
                y = np.concatenate([np.zeros((1000, 1, q)), np.cumsum(u, axis=1)], axis=1)
                stat = -T * np.log(1 - eigenvalues(y, case))
                tr.append(stat.sum(1)); mx.append(stat[:, 0])
            got = np.quantile(np.concatenate(tr), 0.95), np.quantile(np.concatenate(mx), 0.95)
            print(f"{case:13s} K-m={q}  simulated {got[0]:.2f} {got[1]:.2f}  table {CRIT[case][q]}")
            assert np.allclose(got, CRIT[case][q], rtol=0.04)
    rows = [f"${q}$ & " + " & ".join(f"{CRIT[c][q][j]:.2f}" for c in ("restricted", "unrestricted") for j in (0, 1)) + r" \\"
            for q in (1, 2, 3)]
    write("tables/theory_crit.tex", r"""\begin{tabular}{@{}ccccc@{}}
\toprule
 & \multicolumn{2}{c}{Constant inside the relation} & \multicolumn{2}{c}{Constant outside the relation} \\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
$K-m$ & Trace & Maximum & Trace & Maximum \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def simulate(gamma, T, n, rng, burn=0):
    """dy = gamma*(y1-y2)(-1) + u, two variables, unit shocks."""
    y = np.zeros((n, T + 1, 2))
    g = np.asarray(gamma)
    for t in range(1, T + 1):
        y[:, t] = y[:, t - 1] + (y[:, t - 1, 0] - y[:, t - 1, 1])[:, None] * g + rng.standard_normal((n, 2))
    return y


def rank_table(rng, n=10000):
    """Share of samples in which the trace test selects m = 0, 1, 2 (true m = 1)."""
    rows, out = [], {}
    for T in (100, 250, 800):
        cells = []
        for rho in (0.80, 0.90, 0.95):
            g = np.array([-2 / 3, 1 / 3]) * (1 - rho)
            tr = -T * np.log(1 - eigenvalues(simulate(g, T, n, rng), "restricted"))
            t0, t1 = tr.sum(1) > CRIT["restricted"][2][0], tr[:, 1] > CRIT["restricted"][1][0]
            share = [(~t0).mean(), (t0 & ~t1).mean(), (t0 & t1).mean()]
            out[T, rho] = share
            cells += [f"{100 * s:.0f}\\%" for s in share]
        rows.append(f"{T} & " + " & ".join(cells) + r" \\")
    write("tables/theory_rank.tex", r"""\begin{tabular}{@{}rccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{$1+\mathbf b'\boldsymbol\gamma=0.80$} & \multicolumn{3}{c}{$1+\mathbf b'\boldsymbol\gamma=0.90$} & \multicolumn{3}{c}{$1+\mathbf b'\boldsymbol\gamma=0.95$} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
$T$ & $m=0$ & $m=1$ & $m=2$ & $m=0$ & $m=1$ & $m=2$ & $m=0$ & $m=1$ & $m=2$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    print(rows)
    return out


def figure_system(rng):
    y = simulate([-0.10, 0.05], 250, 1, rng)[0]
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.4))
    ax[0].plot(y[:, 0], color=NAVY, lw=1.1, label="$y_{1t}$"); ax[0].plot(y[:, 1], color=AMBER, lw=1.1, label="$y_{2t}$")
    ax[1].plot(y[:, 0] - y[:, 1], color=NAVY, lw=1.0); ax[1].axhline(0, color=GREY, lw=0.8)
    ax[0].legend(fontsize=8); ax[0].set_ylabel("Level"); ax[1].set_ylabel(r"Deviation $y_{1t}-y_{2t}$")
    for a in ax:
        a.set_xlabel("Period $t$")
    fig.tight_layout(); fig.savefig("figures/theory_system.pdf"); plt.close(fig)


def figure_adjust():
    """Paths without shocks from a deviation of one, for three ways of adjusting."""
    fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.2), sharey=True)
    for a, g, title in zip(ax, ((-0.15, 0.0), (0.0, 0.15), (-0.10, 0.05)),
                           (r"$\mathbf{\gamma}=(-0.15,\,0)^\prime$", r"$\mathbf{\gamma}=(0,\,0.15)^\prime$",
                            r"$\mathbf{\gamma}=(-0.10,\,0.05)^\prime$")):
        y = [np.array([1.0, 0.0])]
        for _ in range(30):
            y.append(y[-1] + (y[-1][0] - y[-1][1]) * np.array(g))
        y = np.array(y)
        a.plot(y[:, 0], color=NAVY, lw=1.3, label="$y_{1t}$"); a.plot(y[:, 1], color=AMBER, lw=1.3, label="$y_{2t}$")
        a.set_title(title, fontsize=9); a.set_xlabel("Period $t$")
    ax[0].set_ylabel("Level"); ax[0].legend(fontsize=8, loc="center right")
    fig.tight_layout(); fig.savefig("figures/theory_adjust.pdf"); plt.close(fig)


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


rng = np.random.default_rng(SEED)
check_critical_values(rng)
out = rank_table(rng)
figure_system(rng)
figure_adjust()
values = {"RankLow": f"{100 * out[100, 0.95][1]:.0f}\\%", "RankLowZero": f"{100 * out[100, 0.95][0]:.0f}\\%",
          "RankHigh": f"{100 * out[800, 0.95][1]:.0f}\\%", "RankTwo": f"{100 * out[800, 0.80][2]:.0f}\\%"}
write("theory_numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
print(values)
