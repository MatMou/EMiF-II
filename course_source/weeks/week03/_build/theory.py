"""Simulated illustrations and critical values for Chapters 1 to 4 of the notes.

Simulated data with a fixed seed. Run from the week03 folder: python _build/theory.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 20270301
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A93A0"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})

# 5% and 1% critical values of K x sup F, trimming 15% (Andrews, 1993, corrected 2003)
CRIT = {1: (7.12, 8.68, 12.16), 2: (10.00, 11.72, 15.56)}


def rss_paths(x, y):
    """RSS of y on a constant and x for the first t and the last T-t observations, all t.

    x and y have shape (T, n). Returns two arrays of shape (T+1, n); entries that
    use fewer than three observations are not meaningful.
    """
    def forward(a, b):
        t = np.arange(1, len(a) + 1)[:, None]
        sa, sb = np.cumsum(a, 0), np.cumsum(b, 0)
        saa, sbb, sab = (np.cumsum(v, 0) for v in (a * a, b * b, a * b))
        saa, sbb, sab = saa - sa * sa / t, sbb - sb * sb / t, sab - sa * sb / t
        with np.errstate(divide="ignore", invalid="ignore"):
            out = sbb - sab ** 2 / saa
        return np.vstack([np.zeros((1, a.shape[1])), out])
    return forward(x, y), forward(x[::-1], y[::-1])[::-1]


def f_curve(x, y, trim=0.15):
    """Dates and Chow statistics F(T_b) for all admissible dates."""
    T = len(x)
    first, second = rss_paths(x, y)
    dates = np.arange(int(np.ceil(trim * T)), int(np.floor((1 - trim) * T)) + 1)
    split = first[dates] + second[dates]
    return dates, (first[T] - split) / 2 / (split / (T - 4))


def check_critical_values(rng, T=1000, n=20000):
    """Simulate K x sup F for K = 1 (constant only) and K = 2 (constant and slope)."""
    dates = np.arange(150, 851)
    stat = {1: [], 2: []}
    for _ in range(n // 1000):
        x, y = rng.standard_normal((2, T, 1000))
        s = np.cumsum(y, 0)
        yy = (y * y).sum(0)
        full = yy - s[-1] ** 2 / T
        split = yy - s[dates - 1] ** 2 / dates[:, None] - (s[-1] - s[dates - 1]) ** 2 / (T - dates[:, None])
        stat[1].append(((full - split) / (split / (T - 2))).max(0))
        stat[2].append(2 * f_curve(x, y)[1].max(0))
    for K in (1, 2):
        got = np.quantile(np.concatenate(stat[K]), [0.90, 0.95, 0.99])
        print("K", K, "simulated", got.round(2), "table", CRIT[K])
        assert np.allclose(got, CRIT[K], rtol=0.05)
    chi = {1: 3.84, 2: 5.99}
    write("tables/theory_crit.tex", r"""\begin{tabular}{@{}ccccc@{}}
\toprule
 & \multicolumn{3}{c}{$K\times\sup F$} & $K\times F$, known date \\
\cmidrule(lr){2-4}\cmidrule(l){5-5}
$K$ & 10\% & 5\% & 1\% & 5\% \\
\midrule
""" + "\n".join(f"{K} & " + " & ".join(f"{v:.2f}" for v in CRIT[K]) + f" & {chi[K]:.2f} \\\\" for K in CRIT)
          + "\n\\bottomrule\n\\end{tabular}\n")
    return (np.concatenate(stat[2]) > 5.99).mean()


def simulate(rng, beta, n):
    """y = beta_t x + e, x ~ N(0, 4.5^2), e ~ N(0, 3.5^2): the scale of monthly industry returns in %."""
    T = len(beta)
    x, e = 4.5 * rng.standard_normal((T, n)), 3.5 * rng.standard_normal((T, n))
    return x, np.asarray(beta).reshape(T, -1) * x + e


def power_table(rng, n=10000):
    """Power of the sup F test at 5% and accuracy of the estimated date; one break in the middle."""
    rows, out = [], {}
    for T in (120, 240, 480):
        cells = []
        for d in (0.0, 0.2, 0.4, 0.6):
            beta = 1 + d * (np.arange(1, T + 1) > T // 2)
            x, y = simulate(rng, beta, n)
            dates, F = f_curve(x, y)
            rej = (2 * F.max(0) > CRIT[2][1]).mean()
            near = (abs(dates[F.argmax(0)] - T // 2) <= 12).mean()
            out[T, d] = (rej, near)
            cells += [f"{100 * rej:.0f}\\%"] + ([f"{100 * near:.0f}\\%"] if d else [])
        rows.append(f"{T} & " + " & ".join(cells) + r" \\")
    write("tables/theory_power.tex", r"""\begin{tabular}{@{}rccccccc@{}}
\toprule
 & $\delta=0$ & \multicolumn{2}{c}{$\delta=0.2$} & \multicolumn{2}{c}{$\delta=0.4$} & \multicolumn{2}{c}{$\delta=0.6$} \\
\cmidrule(lr){2-2}\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}
$T$ & Reject & Reject & Within 12 & Reject & Within 12 & Reject & Within 12 \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    print(rows)
    return out


def shapes_table(rng, n=10000, T=480):
    """Power of the one-break test against different forms of instability with the same range of beta."""
    t = np.arange(1, T + 1)
    shapes = {"One break, $1.0\\to1.4$": 1 + 0.4 * (t > T // 2),
              "Fall and recovery, $1.0\\to0.6\\to1.0$": 1 - 0.4 * ((t > T // 3) & (t <= 2 * T // 3)),
              "Short episode, 48 periods at $1.4$": 1 + 0.4 * ((t > 216) & (t <= 264))}
    rows, out = [], []
    for name, beta in shapes.items():
        x, y = simulate(rng, beta, n)
        out.append((2 * f_curve(x, y)[1].max(0) > CRIT[2][1]).mean())
        rows.append(f"{name} & {100 * out[-1]:.0f}\\% \\\\")
    steps = rng.standard_normal((T, n)); steps[0] = 0
    walk = 1 + np.cumsum(0.02 * steps, 0)
    x, e = 4.5 * rng.standard_normal((T, n)), 3.5 * rng.standard_normal((T, n))
    out.append((2 * f_curve(x, walk * x + e)[1].max(0) > CRIT[2][1]).mean())
    rows.append(f"Random walk, monthly steps of standard deviation 0.02 & {100 * out[-1]:.0f}\\% \\\\")
    write("tables/theory_shapes.tex", "\\begin{tabular}{@{}lc@{}}\n\\toprule\nPath of $\\beta_t$ & Rejections \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    print(rows)
    return out


def rolling(x, y, w):
    """Rolling OLS slopes and their conventional standard errors."""
    b, se = np.full(len(x), np.nan), np.full(len(x), np.nan)
    for t in range(w, len(x) + 1):
        a, c = x[t - w:t] - x[t - w:t].mean(), y[t - w:t] - y[t - w:t].mean()
        b[t - 1] = a @ c / (a @ a)
        se[t - 1] = np.sqrt(((c - b[t - 1] * a) ** 2).sum() / (w - 2) / (a @ a))
    return b, se


def figure_rolling(rng, T=480):
    x, y0 = (v[:, 0] for v in simulate(rng, np.ones(T), 1))
    y1 = y0 + 0.5 * (np.arange(T) >= T // 2) * x
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    for a, y, true, title in ((ax[0], y0, np.ones(T), "Constant slope"), (ax[1], y1, 1 + 0.5 * (np.arange(T) >= T // 2), "One break")):
        for w, color in ((36, AMBER), (120, NAVY)):
            a.plot(rolling(x, y, w)[0], color=color, lw=1.1, label=f"$w={w}$")
        a.plot(true, color="black", lw=1.0, ls="--", label="True slope")
        a.set_title(title, fontsize=9); a.set_xlabel("Period $t$")
    ax[0].set_ylabel("Slope"); ax[0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig("figures/theory_rolling.pdf"); plt.close(fig)
    r = rolling(x, y0, 36)[0]
    return np.nanmin(r), np.nanmax(r)


def figure_curve(rng, T=240):
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    x, y0 = simulate(rng, np.ones(T), 1)
    for d, color in ((0.0, AMBER), (0.5, NAVY)):
        dates, F = f_curve(x, y0 + d * (np.arange(1, T + 1) > T // 2)[:, None] * x)
        ax.plot(dates, F, color=color, lw=1.3, label=rf"Break of $\delta={d:g}$ at $t=120$" if d else "No break")
    ax.axhline(CRIT[2][1] / 2, color="black", ls="--", lw=0.9, label=r"5% value of $\sup F$")
    ax.axhline(3.0, color=GREY, ls=":", lw=1.1, label="5% value for a known date")
    ax.set_xlabel("Break date $T_b$"); ax.set_ylabel("$F(T_b)$"); ax.legend(fontsize=7, loc="upper left")
    ax.set_ylim(0, max(F.max() * 1.45, 9))
    fig.tight_layout(); fig.savefig("figures/theory_curve.pdf"); plt.close(fig)


def date_interval(rng, d=0.6, T=480, n=10000):
    """Coverage and median half-width of the 95% interval of Bai (1997) for a break in the slope."""
    x, y = simulate(rng, 1 + d * (np.arange(1, T + 1) > T // 2), n)
    dates, F = f_curve(x, y)
    est = dates[F.argmax(0)]
    first, second = rss_paths(x, y)
    s2 = (first[est, np.arange(n)] + second[est, np.arange(n)]) / (T - 4)
    half = np.empty(n)
    for i in range(n):
        a, b = x[:est[i], i], x[est[i]:, i]
        ba, bb = np.polyfit(a, y[:est[i], i], 1), np.polyfit(b, y[est[i]:, i], 1)
        half[i] = np.floor(11.03 * s2[i] / np.mean(np.polyval(bb - ba, x[:, i]) ** 2)) + 1
    return (abs(est - T // 2) <= half).mean(), np.median(half)


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


rng = np.random.default_rng(SEED)
naive = check_critical_values(rng)
power, shapes = power_table(rng), shapes_table(rng)
lo, hi = figure_rolling(rng)
figure_curve(rng)
cover, half = date_interval(rng)
values = {"BaiCover": f"{100 * cover:.0f}\\%", "BaiHalf": f"{half:.0f}", "NaiveSize": f"{100 * naive:.0f}\\%", "RollLow": f"{lo:.2f}", "RollHigh": f"{hi:.2f}",
          "PowSmall": f"{100 * power[120, 0.4][0]:.0f}\\%", "PowLarge": f"{100 * power[480, 0.4][0]:.0f}\\%",
          "NearShort": f"{100 * power[120, 0.6][1]:.0f}\\%", "NearLong": f"{100 * power[480, 0.6][1]:.0f}\\%",
          "ShapeOne": f"{100 * shapes[0]:.0f}\\%", "ShapeTwo": f"{100 * shapes[1]:.0f}\\%",
          "ShapeThree": f"{100 * shapes[2]:.0f}\\%", "ShapeWalk": f"{100 * shapes[3]:.0f}\\%"}
write("theory_numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
print(values)
