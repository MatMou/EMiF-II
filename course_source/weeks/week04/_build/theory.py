"""Simulations and figures for Chapters 1 to 4. Run from the week04 folder: python _build/theory.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 20270401
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A93A0"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})


def gain(q):
    return (np.sqrt(q * q + 4 * q) - q) / 2


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def kalman(y, s2e, s2h, P0=1e7):
    """Local level filter and smoother; missing observations are NaN."""
    T = len(y)
    a, P, ap, Pp = (np.empty(T) for _ in range(4))
    m, V = 0.0, P0
    for t in range(T):
        ap[t], Pp[t] = m, V + s2h
        if np.isnan(y[t]):
            m, V = ap[t], Pp[t]
        else:
            K = Pp[t] / (Pp[t] + s2e)
            m, V = ap[t] + K * (y[t] - ap[t]), (1 - K) * Pp[t]
        a[t], P[t] = m, V
    s, S = a.copy(), P.copy()
    for t in range(T - 2, -1, -1):
        J = P[t] / Pp[t + 1]
        s[t] = a[t] + J * (s[t + 1] - ap[t + 1])
        S[t] = P[t] + J ** 2 * (S[t + 1] - Pp[t + 1])
    return a, P, s, S


def figure_signal(rng, T=120):
    e, h = rng.standard_normal(T), rng.standard_normal(T)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    for ax, q in zip(axs, (0.02, 1.0)):
        xi = np.cumsum(np.sqrt(q) * h)
        ax.plot(xi + e, ".", color=GREY, ms=3, label="Observation $y_t$"); ax.plot(xi, color=NAVY, lw=1.4, label=r"Level $\xi_t$")
        ax.set_title(f"$q={q:g}$", fontsize=9); ax.set_xlabel("Period $t$")
    axs[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig("figures/theory_signal.pdf"); plt.close(fig)


def figure_gain():
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.3))
    for q, c, ls in ((0.01, GREY, "-"), (0.1, AMBER, "-"), (1.0, NAVY, "-")):
        P, K = 1e7, []
        for _ in range(30):
            k = (P + q) / (P + q + 1); K.append(k); P = k
        axs[0].plot(range(1, 31), K, color=c, ls=ls, lw=1.3, label=f"$q={q:g}$"); axs[0].axhline(gain(q), color=c, ls=":", lw=0.8)
    axs[0].set_xlabel("Period $t$"); axs[0].set_ylabel("Gain $K_t$"); axs[0].legend(fontsize=7); axs[0].set_ylim(0, 1.05)
    g = np.logspace(-3, 1.5, 200)
    axs[1].semilogx(g, gain(g), color=NAVY, lw=1.4); axs[1].set_xlabel("Signal-to-noise ratio $q$"); axs[1].set_ylabel(r"Steady-state gain $K_\infty$")
    fig.tight_layout(); fig.savefig("figures/theory_gain.pdf"); plt.close(fig)


def figure_smooth(rng, T=100, q=0.1):
    xi = np.cumsum(np.sqrt(q) * rng.standard_normal(T)); y = xi + rng.standard_normal(T); y[60:75] = np.nan
    a, P, s, S = kalman(y, 1.0, q)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, m, V, name in zip(axs, (a, s), (P, S), ("Filter", "Smoother")):
        t = np.arange(1, T + 1)
        ax.fill_between(t[2:], (m - 1.96 * np.sqrt(V))[2:], (m + 1.96 * np.sqrt(V))[2:], color=NAVY, alpha=0.18, lw=0)
        ax.plot(t, y, ".", color=GREY, ms=3, label="Observation"); ax.plot(t, xi, color=AMBER, lw=1.0, label="True level")
        ax.plot(t[2:], m[2:], color=NAVY, lw=1.4, label="Estimate"); ax.set_title(name, fontsize=9); ax.set_xlabel("Period $t$")
    axs[1].legend(fontsize=7, loc="upper left", ncol=3, columnspacing=1, handlelength=1.2); axs[0].set_ylim(-3.2, 4.6)
    fig.tight_layout(); fig.savefig("figures/theory_smooth.pdf"); plt.close(fig)


def table_steady():
    rows = []
    for q in (0.01, 0.1, 0.5, 1.0, 4.0):
        K, S = gain(q), np.sqrt(q / (q + 4))
        rows.append(f"{q:g} & {K:.3f} & {np.log(0.5) / np.log(1 - K):.1f} & {K:.3f} & {S:.3f} & {100 * (1 - S / K):.0f}\\%" + r" \\")
        a, P, s, V = kalman(np.zeros(2001), 1.0, q)
        assert np.isclose(P[-1], K) and np.isclose(V[1000], S)
    write("tables/theory_steady.tex", r"""\begin{tabular}{@{}cccccc@{}}
\toprule
 & & & \multicolumn{2}{c}{Error variance$/\sigma_\varepsilon^2$} & \\
\cmidrule(lr){4-5}
$q$ & $K_\infty$ & Half-life of weights & Filter & Smoother & Reduction \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def estimate_q(Y, grid):
    """Maximum likelihood estimate of q on a grid, with the noise variance concentrated out. Y is T x n."""
    T, n = Y.shape
    a = np.repeat(Y[0][:, None], len(grid), 1); P = np.ones(len(grid))     # exact start after a diffuse first observation
    sv, sf = np.zeros_like(a), np.zeros(len(grid))
    for t in range(1, T):
        Pp = P + grid; F = Pp + 1
        v = Y[t][:, None] - a
        sv += v * v / F; sf += np.log(F)
        a += Pp / F * v; P = Pp / F
    ll = -0.5 * ((T - 1) * np.log(sv / (T - 1)) + sf)
    return grid[ll.argmax(1)]


def table_ml(rng, n=5000):
    grid = np.concatenate([[0.0], np.logspace(-4, 1.7, 115)])
    rows, out = [], {}
    for T in (60, 120, 480):
        cells = []
        for q in (0.01, 0.1, 0.5):
            xi = np.cumsum(np.sqrt(q) * rng.standard_normal((T, n)), 0)
            est = estimate_q(xi + rng.standard_normal((T, n)), grid)
            lo, med, hi = np.quantile(est, (0.1, 0.5, 0.9)); zero = (est < 1e-3 * 0.5).mean()
            cells += [f"{med:.3f}" if q < 0.05 else f"{med:.2f}", f"{lo:.3f}--{hi:.3f}" if q < 0.05 else f"{lo:.2f}--{hi:.2f}", f"{100 * zero:.0f}\\%"]
            out[(T, q)] = (med, lo, hi, zero)
        rows.append(f"{T} & " + " & ".join(cells) + r" \\")
    write("tables/theory_ml.tex", r"""\begin{tabular}{@{}cccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{$q=0.01$} & \multicolumn{3}{c}{$q=0.1$} & \multicolumn{3}{c}{$q=0.5$} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
$T$ & Median & 10--90\% & Zero & Median & 10--90\% & Zero & Median & 10--90\% & Zero \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return out


def coverage(rng, T=120, q=0.1, n=4000):
    """Coverage of 95% intervals with the true variances and with estimated variances (last observation)."""
    grid = np.concatenate([[0.0], np.logspace(-4, 1.7, 115)])
    xi = np.cumsum(np.sqrt(q) * rng.standard_normal((T, n)), 0); Y = xi + rng.standard_normal((T, n))
    est = estimate_q(Y, grid); hit = np.zeros(2)
    for i in range(n):
        for j, qq in enumerate((q, est[i])):
            a, P, _, _ = kalman(Y[:, i], 1.0, qq)
            s2 = 1.0
            if j:
                m, V, sv = Y[0, i], 1.0, 0.0
                for t in range(1, T):
                    F = V + qq + 1; v = Y[t, i] - m; sv += v * v / F; m += (V + qq) / F * v; V = (V + qq) / F
                s2 = sv / (T - 1)
            hit[j] += abs(a[-1] - xi[-1, i]) <= 1.96 * np.sqrt(P[-1] * s2)
    return hit / n


rng = np.random.default_rng(SEED)
figure_signal(rng); figure_gain(); figure_smooth(rng); table_steady()
ml = table_ml(rng); cov = coverage(rng)
values = {"ZeroShort": f"{100 * ml[(60, 0.01)][3]:.0f}\\%", "ZeroMid": f"{100 * ml[(120, 0.01)][3]:.0f}\\%", "ZeroLong": f"{100 * ml[(480, 0.01)][3]:.0f}\\%",
          "CoverTrue": f"{100 * cov[0]:.0f}\\%", "CoverEst": f"{100 * cov[1]:.0f}\\%"}
write("theory_numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
print(values); print(open("tables/theory_ml.tex").read()); print(open("tables/theory_steady.tex").read())
