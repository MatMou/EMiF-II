"""Bivariate BEKK(1,1): likelihood, estimation and robust covariance matrix. The notebook contains the same functions."""
import numpy as np
from numba import njit
from scipy.optimize import minimize


@njit
def loglik_terms(c, A, B, e, H0):
    """One log-likelihood term per day. c = (c11, c21, c22) of the lower triangular C. Also returns h11, h12, h22."""
    T = e.shape[0]
    out = np.empty((T, 4))
    k11, k12, k22 = c[0] ** 2, c[0] * c[1], c[1] ** 2 + c[2] ** 2
    h11, h12, h22 = H0[0, 0], H0[0, 1], H0[1, 1]
    for t in range(T):
        if t > 0:
            e1, e2 = e[t - 1, 0], e[t - 1, 1]
            u1, u2 = A[0, 0] * e1 + A[1, 0] * e2, A[0, 1] * e1 + A[1, 1] * e2
            n11 = k11 + u1 * u1 + B[0, 0] ** 2 * h11 + 2 * B[0, 0] * B[1, 0] * h12 + B[1, 0] ** 2 * h22
            n12 = k12 + u1 * u2 + B[0, 0] * B[0, 1] * h11 + (B[0, 0] * B[1, 1] + B[1, 0] * B[0, 1]) * h12 + B[1, 0] * B[1, 1] * h22
            n22 = k22 + u2 * u2 + B[0, 1] ** 2 * h11 + 2 * B[0, 1] * B[1, 1] * h12 + B[1, 1] ** 2 * h22
            h11, h12, h22 = n11, n12, n22
        d = h11 * h22 - h12 * h12
        if not (d > 1e-12 and h11 > 0 and h11 < 1e8 and h22 < 1e8):
            out[:, 0] = -1e6
            return out
        x, y = e[t, 0], e[t, 1]
        out[t, 0] = -np.log(2 * np.pi) - 0.5 * (np.log(d) + (h22 * x * x - 2 * h12 * x * y + h11 * y * y) / d)
        out[t, 1], out[t, 2], out[t, 3] = h11, h12, h22
    return out


def unpack(p, diagonal):
    if diagonal:
        return p[:3], np.diag(p[3:5]), np.diag(p[5:7])
    return p[:3], p[3:7].reshape(2, 2), p[7:11].reshape(2, 2)


def fit(e, diagonal=False, start=None):
    """Quasi maximum likelihood. Returns parameters and log-likelihood."""
    H0 = np.cov(e.T)
    neg = lambda p: -loglik_terms(*unpack(p, diagonal), e, H0)[:, 0].mean()
    if start is None:
        L = np.linalg.cholesky(H0) * 0.1
        start = np.array([L[0, 0], L[1, 0], L[1, 1], 0.25, 0.25, 0.96, 0.96] if diagonal else [L[0, 0], L[1, 0], L[1, 1], 0.25, 0, 0, 0.25, 0.96, 0, 0, 0.96])
    r = minimize(neg, start, method="BFGS", options={"gtol": 1e-6, "maxiter": 1000})
    r = minimize(neg, r.x, method="Nelder-Mead", options={"maxiter": 4000, "maxfev": 4000, "xatol": 1e-7, "fatol": 1e-11, "adaptive": True})
    r = minimize(neg, r.x, method="BFGS", options={"gtol": 1e-7, "maxiter": 1000})
    p = r.x
    if p[3] < 0:                                                # signs of A and B are identified only jointly
        p[3:5 if diagonal else 7] *= -1
    if p[5 if diagonal else 7] < 0:
        p[5 if diagonal else 7:] *= -1
    return p, -r.fun * len(e)


def robust_cov(p, e, h=1e-4):
    """Sandwich covariance matrix from numerical derivatives of the full model."""
    H0, T, k = np.cov(e.T), len(e), len(p)
    f = lambda q: loglik_terms(*unpack(q, False), e, H0)[:, 0]
    E = h * np.eye(k)
    G = np.column_stack([(f(p + E[i]) - f(p - E[i])) / (2 * h) for i in range(k)])
    J = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            J[i, j] = J[j, i] = (f(p + E[i] + E[j]).sum() - f(p + E[i] - E[j]).sum() - f(p - E[i] + E[j]).sum() + f(p - E[i] - E[j]).sum()) / (4 * h * h)
    Ji = np.linalg.inv(-J)
    return Ji @ (G.T @ G) @ Ji
