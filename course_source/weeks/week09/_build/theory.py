"""Simulations, figures and tables for Chapters 1 to 4. Run from the week09 folder: python _build/theory.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from scipy.stats import chi2, norm, t as student

SEED = 20270901
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A93A0"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "mathtext.fontset": "cm"})


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def t_var_es(p, nu):
    """VaR and ES of a Student t variable scaled to unit variance."""
    s = np.sqrt((nu - 2) / nu); q = student.ppf(p, nu)
    return -s * q, s * student.pdf(q, nu) / p * (nu + q * q) / (nu - 1)


def table_ratio():
    rows = []
    for name, f in (("Normal", lambda p: (-norm.ppf(p), norm.pdf(norm.ppf(p)) / p)), ("Student $t$, 5 degrees", lambda p: t_var_es(p, 5)), ("Student $t$, 3 degrees", lambda p: t_var_es(p, 3))):
        rows.append(name + " & " + " & ".join(f"{f(p)[0]:.2f} & {f(p)[1]:.2f} & {f(p)[1] / f(p)[0]:.2f}" for p in (0.05, 0.01)) + r" \\")
    write("tables/theory_ratio.tex", "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{$p=5\\%$} & \\multicolumn{3}{c}{$p=1\\%$} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\nDistribution & VaR & ES & Ratio & VaR & ES & Ratio \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    x = np.linspace(-6, -0.5, 400); s3 = np.sqrt(1 / 3)
    fig, ax = plt.subplots(figsize=(5.8, 2.5)); y = student.pdf(x / s3, 3) / s3
    ax.plot(x, norm.pdf(x), color=NAVY, lw=1.4, label="Normal"); ax.plot(x, y, color=AMBER, lw=1.4, label="Student $t$, 3 degrees of freedom")
    v, e = t_var_es(0.01, 3); ax.fill_between(x[x <= -v], 0, y[x <= -v], color=AMBER, alpha=0.3)
    ax.axvline(-v, color="black", lw=0.8); ax.text(-v - 0.05, 0.03, "$-VaR_{1\\%}$", fontsize=8, ha="right"); ax.axvline(-e, color="black", lw=0.8, ls="--"); ax.text(-e + 0.05, 0.03, "$-ES_{1\\%}$", fontsize=8)
    ax.set_ylim(0, 0.05); ax.set_xlim(-6, -1.5); ax.set_xlabel("Return in standard deviations"); ax.set_ylabel("Density"); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig("figures/theory_tail.pdf"); plt.close(fig)


def table_precision(rng, n=10000):
    """Sampling error of historical simulation for independent t(5) returns with unit variance, p = 1%."""
    v, e = t_var_es(0.01, 5); rows, out = [], {}
    for w in (250, 500, 1000, 2500):
        x = np.sort(rng.standard_t(5, (n, w)) * np.sqrt(3 / 5), 1); q = np.quantile(x, 0.01, axis=1)
        es = np.array([-r[r <= c].mean() for r, c in zip(x, q)]); hs = -q
        out[w] = (hs.std() / v, es.std() / e)
        rows.append(f"{w:,} & {w * 0.01:g} & ${int(round(100 * (hs.mean() / v - 1)))}$\\% & {100 * hs.std() / v:.0f}\\% & ${int(round(100 * (es.mean() / e - 1)))}$\\% & {100 * es.std() / e:.0f}\\%" + r" \\")
    write("tables/theory_precision.tex", "\\begin{tabular}{@{}cccccc@{}}\n\\toprule\n & Expected & \\multicolumn{2}{c}{VaR} & \\multicolumn{2}{c}{ES} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nWindow $w$ & exceedances & Bias & Std.\\ error & Bias & Std.\\ error \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return out


def lr_uc(n, T, p):
    pi = n / T
    ll = lambda q: np.where(n > 0, n * np.log(np.maximum(q, 1e-300)), 0) + (T - n) * np.log(1 - q)
    return -2 * (ll(np.full_like(pi, p)) - ll(pi))


def table_power(rng, n=200000):
    rows, out = [], {}
    for T in (250, 1000, 2500, 5000):
        r = [(lr_uc(rng.binomial(T, q, n).astype(float), T, 0.01) > chi2.ppf(0.95, 1)).mean() for q in (0.01, 0.005, 0.015, 0.02, 0.03)]
        k = np.arange(T // 5).astype(float); ok = k[lr_uc(k, T, 0.01) <= chi2.ppf(0.95, 1)]
        out[T] = r; rows.append(f"{T:,} & {ok.min():.0f}--{ok.max():.0f} & " + " & ".join(f"{100 * v:.0f}\\%" for v in r) + r" \\")
    write("tables/theory_power.tex", "\\begin{tabular}{@{}ccccccc@{}}\n\\toprule\n & Exceedances & \\multicolumn{5}{c}{Rejection rate if the true probability is} \\\\\n\\cmidrule(l){3-7}\nDays $T$ & not rejected & 1\\% & 0.5\\% & 1.5\\% & 2\\% & 3\\% \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return out


def figure_late(rng, T=900):
    """Historical simulation and a volatility-based VaR when volatility triples."""
    s = np.where((np.arange(T) >= 550) & (np.arange(T) < 700), 3.0, 1.0); r = s * rng.standard_normal(T)
    h = np.empty(T); h[0] = 1.0
    for t in range(1, T):
        h[t] = 0.94 * h[t - 1] + 0.06 * r[t - 1] ** 2
    hs = np.array([np.nan if t < 250 else -np.quantile(r[t - 250:t], 0.01) for t in range(T)])
    fig, ax = plt.subplots(figsize=(5.9, 2.4)); x = np.arange(T)
    ax.plot(x[250:], r[250:], color=GREY, lw=0.5); ax.plot(x[250:], -hs[250:], color=AMBER, lw=1.4, label="Historical simulation, $w=250$"); ax.plot(x[250:], norm.ppf(0.01) * np.sqrt(h[250:]), color=NAVY, lw=1.1, label="Normal with EWMA volatility"); ax.plot(x[250:], norm.ppf(0.01) * s[250:], color="black", lw=0.9, ls="--", label="True 1% quantile")
    ax.set_xlabel("Day"); ax.set_ylabel("Return, $-VaR$ (%)"); ax.set_ylim(-12.5, 12); ax.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout(); fig.savefig("figures/theory_late.pdf"); plt.close(fig)


def figure_quantreg(rng, n=600):
    u = np.linspace(-2, 2, 201); fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for p, c in ((0.5, GREY), (0.05, NAVY)):
        axs[0].plot(u, u * (p - (u < 0)), color=c, lw=1.4, label=f"$p={p}$")
    axs[0].set_xlabel("Residual $u$"); axs[0].set_ylabel(r"$\varrho_p(u)$"); axs[0].legend(fontsize=7)
    x = rng.gamma(4, 0.25, n); y = 0.2 + 0.1 * x + (0.3 + 0.8 * x) * rng.standard_normal(n); X = sm.add_constant(x); g = np.array([x.min(), x.max()])
    axs[1].plot(x, y, ".", color=GREY, ms=2.5); res = {}
    for p, c in ((0.95, AMBER), (0.5, "black"), (0.05, NAVY)):
        b = sm.QuantReg(y, X).fit(q=p).params; res[p] = b; axs[1].plot(g, b[0] + b[1] * g, color=c, lw=1.4, label=f"$p={p}$: slope {b[1]:.2f}")
    axs[1].set_xlabel("$x_t$"); axs[1].set_ylabel("$y_t$"); axs[1].legend(fontsize=6.5, loc="upper left")
    fig.tight_layout(); fig.savefig("figures/theory_quantreg.pdf"); plt.close(fig)
    return res


rng = np.random.default_rng(SEED)
table_ratio(); pr = table_precision(rng); po = table_power(rng); figure_late(rng); qr = figure_quantreg(rng)
values = {"PrecVar": f"{100 * pr[500][0]:.0f}\\%", "PrecEs": f"{100 * pr[500][1]:.0f}\\%", "PowYear": f"{100 * po[250][3]:.0f}\\%", "PowTen": f"{100 * po[2500][3]:.0f}\\%"}
write("theory_numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items()))
print(values, qr); [print(open(f"tables/theory_{k}.tex").read()) for k in ("ratio", "precision", "power")]
