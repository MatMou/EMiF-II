"""GARCH(1,1), CCC, DCC and asymmetric DCC for two assets. The notebook contains the same functions."""
import numpy as np
from numba import njit
from scipy.optimize import minimize


@njit
def garch_path(w, a, b, e, h0):
    h = np.empty(len(e)); h[0] = h0
    for t in range(1, len(e)):
        h[t] = w + a * e[t - 1] ** 2 + b * h[t - 1]
    return h


def garch_terms(p, e, h0):
    """Log-likelihood terms of a GARCH(1,1). p = (omega, alpha, beta)."""
    if min(p) < 0 or p[1] + p[2] >= 1:
        return np.full(len(e), -1e6)
    h = garch_path(*p, e, h0)
    return -0.5 * (np.log(2 * np.pi) + np.log(h) + e ** 2 / h)


def fit_garch(e):
    v = e.var()
    r = minimize(lambda p: -garch_terms(p, e, v).mean(), [0.02 * v, 0.06, 0.92], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 5000, "maxfev": 5000})
    return r.x


@njit
def dcc_path(a, b, g, z, q11, q12, q22, n11, n12, n22):
    """Conditional correlation of two standardised series. g = 0 gives the DCC model, a = b = g = 0 the CCC model."""
    T = z.shape[0]; rho = np.empty(T)
    c = 1 - a - b
    k11, k12, k22 = c * q11 - g * n11, c * q12 - g * n12, c * q22 - g * n22
    s11, s12, s22 = q11, q12, q22
    for t in range(T):
        if t > 0:
            x, y = z[t - 1, 0], z[t - 1, 1]
            m, n = min(x, 0.0), min(y, 0.0)
            s11 = k11 + a * x * x + g * m * m + b * s11
            s12 = k12 + a * x * y + g * m * n + b * s12
            s22 = k22 + a * y * y + g * n * n + b * s22
        rho[t] = s12 / np.sqrt(s11 * s22) if s11 > 0 and s22 > 0 else 2.0
    return rho


def moments(z):
    """Elements of the sample second moments of z and of min(z, 0)."""
    n = np.minimum(z, 0); T = len(z); Q, N = z.T @ z / T, n.T @ n / T
    return Q[0, 0], Q[0, 1], Q[1, 1], N[0, 0], N[0, 1], N[1, 1]


def corr_terms(p, z, mom=None):
    """Correlation part of the log-likelihood. p = (a, b) or (a, b, g)."""
    a, b = p[:2]; g = p[2] if len(p) > 2 else 0.0
    m = mom or moments(z)
    k = [(1 - a - b) * m[i] - g * m[i + 3] for i in range(3)]                      # constant of the recursion
    if min(a, b, g) < 0 or a + b >= 1 or k[0] <= 0 or k[2] <= 0 or k[0] * k[2] <= k[1] ** 2:
        return np.full(len(z), -1e6)
    r = dcc_path(a, b, g, z, *m)
    if np.abs(r).max() >= 1:
        return np.full(len(z), -1e6)
    x, y = z.T
    return -0.5 * (np.log(1 - r * r) + (x * x - 2 * r * x * y + y * y) / (1 - r * r) - x * x - y * y)


def fit_dcc(z, asymmetric=False):
    best = None
    for s in ((0.03, 0.95), (0.02, 0.80), (0.05, 0.90)):
        r = minimize(lambda p: -corr_terms(p, z).mean(), [*s, 0.01] if asymmetric else s, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-12, "maxiter": 4000, "maxfev": 4000})
        best = r if best is None or r.fun < best.fun else best
    return best.x, -best.fun * len(z)


@njit
def dbekk_path(p, e, h0):
    """Diagonal BEKK of Week 7. p = (c11, c21, c22, a1, a2, b1, b2). Returns h11, h12, h22."""
    T = len(e); H = np.empty((T, 3)); H[0] = h0
    k = np.array([p[0] ** 2, p[0] * p[1], p[1] ** 2 + p[2] ** 2]); A = np.array([p[3] ** 2, p[3] * p[4], p[4] ** 2]); B = np.array([p[5] ** 2, p[5] * p[6], p[6] ** 2])
    for t in range(1, T):
        x, y = e[t - 1, 0], e[t - 1, 1]
        H[t, 0] = k[0] + A[0] * x * x + B[0] * H[t - 1, 0]
        H[t, 1] = k[1] + A[1] * x * y + B[1] * H[t - 1, 1]
        H[t, 2] = k[2] + A[2] * y * y + B[2] * H[t - 1, 2]
    return H


def joint_terms(H, e):
    """Bivariate normal log density of each day for covariance matrices H = (h11, h12, h22)."""
    d = H[:, 0] * H[:, 2] - H[:, 1] ** 2; x, y = e.T
    if d.min() <= 0:
        return np.full(len(e), -1e6)
    return -np.log(2 * np.pi) - 0.5 * (np.log(d) + (H[:, 2] * x * x - 2 * H[:, 1] * x * y + H[:, 0] * y * y) / d)


def fit_dbekk(e):
    S = np.cov(e.T); h0 = np.array([S[0, 0], S[0, 1], S[1, 1]]); L = 0.1 * np.linalg.cholesky(S)
    def f(p):
        if p[3] ** 2 + p[5] ** 2 >= 1 or p[4] ** 2 + p[6] ** 2 >= 1:              # not stationary
            return 1e6
        return -joint_terms(dbekk_path(p, e, h0), e).mean()
    x = np.array([L[0, 0], L[1, 0], L[1, 1], 0.25, 0.2, 0.96, 0.97])
    for _ in range(3):                                                             # restarts of the simplex
        x = minimize(f, x, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 6000, "maxfev": 6000, "adaptive": True}).x
    return np.abs(x) * np.array([1, np.sign(x[0] * x[1]), 1, 1, 1, 1, 1]), h0
