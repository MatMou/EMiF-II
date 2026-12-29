"""Simulations and figures for Chapters 1 to 4. Run from the week05 folder: python _build/theory.py

Scale of monthly returns in percent: regressor N(0, 4.5^2), error N(0, 3.5^2). One slope, no constant.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 20270501
SX, SE = 4.5, 3.5
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A93A0"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})
GRID = np.concatenate([[0.0], np.geomspace(0.002, 0.4, 34)])        # standard deviation of the slope shock (error sd = SE)


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def slope_filter(x, Y, q, lam=1.0):
    """Filter for one slope and many samples Y (T x n) that share x. q is the ratio of the variances.
    Returns filtered slopes, scaled variances and the profile log-likelihood (noise variance concentrated out)."""
    T, n = Y.shape
    b, P = Y[0] / x[0], 1 / x[0] ** 2                                # exact diffuse start
    B, V = np.empty((T, n)), np.empty(T)
    B[0], V[0] = b, P
    ss, lf = np.zeros(n), 0.0
    for t in range(1, T):
        Pp = P / lam + q
        F = x[t] ** 2 * Pp + 1
        v = Y[t] - x[t] * b
        b = b + Pp * x[t] / F * v
        P = Pp / F
        ss += v * v / F; lf += np.log(F)
        B[t], V[t] = b, P
    return B, V, -0.5 * ((T - 1) * np.log(ss / (T - 1)) + lf)


def fit(x, Y):
    """Grid maximum likelihood: LR statistic and estimated standard deviation of the slope shock."""
    ll = np.array([slope_filter(x, Y, (g / SE) ** 2)[2] for g in GRID])
    return 2 * (ll.max(0) - ll[0]), GRID[ll.argmax(0)], ll.argmax(0)


def simulate(rng, T, path, n):
    x = SX * rng.standard_normal(T)
    beta = path(rng, T, n)
    return x, beta, beta * x[:, None] + SE * rng.standard_normal((T, n))


walk = lambda s: (lambda rng, T, n: 1 + np.cumsum(s * rng.standard_normal((T, n)), 0))
brk = lambda rng, T, n: np.repeat((1 + 0.5 * (np.arange(T) >= T // 2))[:, None], n, 1)


def table_lr(rng, draws=40, n=250):
    rows, out = [], {}
    for T in (120, 240, 480, 760):
        res = {}
        for s in (0.0, 0.02, 0.05, 0.10):
            r = [fit(*[z for i, z in enumerate(simulate(rng, T, walk(s), n)) if i != 1]) for _ in range(draws)]
            res[s] = (np.concatenate([a[0] for a in r]), np.concatenate([a[1] for a in r]))
        crit = np.quantile(res[0.0][0], (0.90, 0.95, 0.99))
        zero = [(res[s][1] == 0).mean() for s in (0.0, 0.02, 0.05)]
        power = [(res[s][0] > crit[1]).mean() for s in (0.02, 0.05, 0.10)]
        out[T] = dict(crit=crit, zero=zero, power=power)
        rows.append(f"{T} & " + " & ".join(f"{c:.2f}" for c in crit) + " & " + " & ".join(f"{100 * z:.0f}\\%" for z in zero) + " & " + " & ".join(f"{100 * p:.0f}\\%" for p in power) + r" \\")
    write("tables/theory_lr.tex", r"""\begin{tabular}{@{}cccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{Critical value of $LR$} & \multicolumn{3}{c}{$\hat\sigma_\eta=0$ if $\sigma_\eta=$} & \multicolumn{3}{c}{Power (5\%) if $\sigma_\eta=$} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
$T$ & 10\% & 5\% & 1\% & 0 & 0.02 & 0.05 & 0.02 & 0.05 & 0.10 \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return out


def rolling(x, Y, w):
    xy, xx = np.cumsum(x[:, None] * Y, 0), np.cumsum(x ** 2)
    B = xy / xx[:, None]
    B[w:] = (xy[w:] - xy[:-w]) / (xx[w:] - xx[:-w])[:, None]
    return B


def table_methods(rng, T=480, draws=20, n=100):
    paths = (("Constant", walk(0.0)), ("One break of 0.5", brk), ("Random walk, $\\sigma_\\eta=0.02$", walk(0.02)), ("Random walk, $\\sigma_\\eta=0.07$", walk(0.07)))
    out, rows = {}, []
    for name, path in paths:
        mse = np.zeros(5)
        for _ in range(draws):
            x, beta, Y = simulate(rng, T, path, n)
            _, _, k = fit(x, Y)
            tvp = np.empty_like(Y)
            for j in np.unique(k):
                tvp[:, k == j] = slope_filter(x, Y[:, k == j], (GRID[j] / SE) ** 2)[0]
            est = [slope_filter(x, Y, 0.0)[0], rolling(x, Y, 60), slope_filter(x, Y, 0.0, 0.98)[0], slope_filter(x, Y, 0.0, 0.95)[0], tvp]
            mse += [np.mean((e[T // 2:] - beta[T // 2:]) ** 2) for e in est]
        r = np.sqrt(mse / draws); out[name] = r
        rows.append(name + " & " + " & ".join((f"\\textbf{{{v:.3f}}}" if i == r.argmin() else f"{v:.3f}") for i, v in enumerate(r)) + r" \\")
    write("tables/theory_methods.tex", r"""\begin{tabular}{@{}lccccc@{}}
\toprule
 & All past & Window & \multicolumn{2}{c}{Forgetting} & Kalman filter, \\
\cmidrule(lr){4-5}
True slope & data & of 60 & $\lambda=0.98$ & $\lambda=0.95$ & estimated $\sigma_\eta$ \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return out


def figure_paths(rng, T=360):
    x, e = SX * rng.standard_normal(T), SE * rng.standard_normal(T)
    walkpath = 1 + np.cumsum(0.06 * rng.standard_normal(T))
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, beta, name in zip(axs, (walkpath, 1 + 0.6 * (np.arange(T) >= T // 2)), ("Random walk", "One break")):
        Y = (beta * x + e)[:, None]
        _, s, _ = fit(x, Y)
        B, V, _ = slope_filter(x, Y, (s[0] / SE) ** 2)
        t = np.arange(T); sd = np.sqrt(V) * SE
        ax.fill_between(t[30:], (B[:, 0] - 1.96 * sd)[30:], (B[:, 0] + 1.96 * sd)[30:], color=NAVY, alpha=0.15, lw=0)
        ax.plot(beta, color=AMBER, lw=1.1, label="True slope"); ax.plot(t[60:], rolling(x, Y, 60)[60:, 0], color=GREY, lw=0.9, label="60-period window")
        ax.plot(t[30:], B[30:, 0], color=NAVY, lw=1.3, label="Kalman filter"); ax.set_title(name, fontsize=9); ax.set_xlabel("Period $t$")
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figures/theory_paths.pdf"); plt.close(fig)


def figure_weights():
    fig, ax = plt.subplots(figsize=(5.4, 2.2))
    j = np.arange(0, 181)
    for lam, c in ((0.95, GREY), (0.98, AMBER), (0.99, NAVY)):
        ax.plot(j, lam ** j, color=c, lw=1.4, label=rf"$\lambda={lam}$, effective window {1 / (1 - lam):.0f}")
    ax.step([0, 60, 60, 180], [1, 1, 0, 0], color="black", lw=0.8, ls="--", label="Window of 60")
    ax.set_xlabel("Age of the observation $j$"); ax.set_ylabel("Relative weight"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figures/theory_weights.pdf"); plt.close(fig)


def discounted_ar(Y, lam):
    """AR(1) with constant by discounted least squares, for many samples (T x n). Returns the persistence for each t."""
    T, n = Y.shape
    s = np.zeros((5, n)); out = np.full((T, n), np.nan)
    for t in range(1, T):
        a, b = Y[t - 1], Y[t]
        s = lam * s + np.array([np.ones(n), a, b, a * a, a * b])
        if t > 20:
            out[t] = (s[0] * s[4] - s[1] * s[2]) / (s[0] * s[3] - s[1] ** 2)
    return out


def figure_ar(rng, T=400, n=3000):
    """Mean estimated persistence when (left) persistence changes and (right) only the mean changes."""
    late = np.arange(T) >= T // 2
    cases = (("Persistence rises from 0.3 to 0.8", np.where(late, 0.8, 0.3), np.zeros(T)), ("Mean rises by 3, persistence 0.5", np.full(T, 0.5), np.where(late, 3.0, 0.0)))
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True); res = {}
    for ax, (name, phi, mu), key in zip(axs, cases, ("Phi", "Mean")):
        Y = np.zeros((T, n)); e = rng.standard_normal((T, n))
        for t in range(1, T):
            Y[t] = mu[t] + phi[t] * (Y[t - 1] - mu[t - 1]) + e[t]
        est = discounted_ar(Y, 0.97); full = discounted_ar(Y, 1.0)[-1]
        ax.plot(phi, color=AMBER, lw=1.3, label=r"True $\phi_t$"); ax.plot(est.mean(1), color=NAVY, lw=1.4, label=r"Mean estimate, $\lambda=0.97$")
        ax.axhline(full.mean(), color=GREY, ls="--", lw=0.9, label="Mean of OLS, constant coefficients")
        ax.set_title(name, fontsize=9); ax.set_xlabel("Period $t$"); ax.set_ylim(0, 1.45); ax.set_yticks([0, 0.5, 1])
        res[key] = (est.mean(1), full.mean())
    axs[0].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout(); fig.savefig("figures/theory_ar.pdf"); plt.close(fig)
    return res


rng = np.random.default_rng(SEED)
figure_paths(rng); figure_weights()
lr = table_lr(rng); me = table_methods(rng)
ar = figure_ar(rng)
values = {"ArOls": f"{ar['Mean'][1]:.2f}", "ArPeak": f"{ar['Mean'][0][200:].max():.2f}", "ArEnd": f"{ar['Mean'][0][-1]:.2f}", "ArStart": f"{ar['Mean'][0][199]:.2f}", "ArPhiOls": f"{ar['Phi'][1]:.2f}", "ArPhiEnd": f"{ar['Phi'][0][-1]:.2f}",
          "CritMid": f"{lr[480]['crit'][1]:.2f}", "ZeroNull": f"{100 * lr[480]['zero'][0]:.0f}\\%", "ZeroSmall": f"{100 * lr[120]['zero'][1]:.0f}\\%", "ZeroSmallLong": f"{100 * lr[480]['zero'][1]:.0f}\\%",
          "PowShort": f"{100 * lr[120]['power'][1]:.0f}\\%", "PowLong": f"{100 * lr[480]['power'][1]:.0f}\\%"}
write("theory_numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
print(values); print(open("tables/theory_lr.tex").read()); print(open("tables/theory_methods.tex").read())
