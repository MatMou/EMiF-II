"""TVP-VAR with forgetting factors and connectedness measures. The notebook contains the same functions."""
import numpy as np

NAMES = ["Banks", "Insur", "RlEst", "Fin", "Cnstr", "Oil", "Util", "Softw"]


def gfevd(A, S, H=10):
    """Normalised generalised variance decomposition. A: list of K x K lag matrices, S: covariance, H: horizon."""
    K = len(S); Phi = [np.eye(K)]
    for h in range(1, H):
        Phi.append(sum(Phi[h - j - 1] @ A[j] for j in range(min(h, len(A)))))
    num = sum((F @ S) ** 2 for F in Phi) / np.diag(S)
    den = sum(np.einsum("ij,jk,ik->i", F, S, F) for F in Phi)
    th = num / den[:, None]
    return th / th.sum(1, keepdims=True)


def indices(th):
    """Total index, FROM, TO and NET in percent."""
    off = 100 * (th - np.diag(np.diag(th)))
    return off.sum() / len(th), off.sum(1), off.sum(0), off.sum(0) - off.sum(1)


def ols_var(Y, p=1):
    """VAR(p) with a constant. Returns the lag matrices, the covariance matrix of the errors and the residuals."""
    T, K = Y.shape
    X = np.column_stack([np.ones(T - p)] + [Y[p - j - 1:T - j - 1] for j in range(p)]); Z = Y[p:]
    B = np.linalg.lstsq(X, Z, rcond=None)[0]; U = Z - X @ B
    return [B[1 + j * K:1 + (j + 1) * K].T for j in range(p)], U.T @ U / (len(Z) - X.shape[1]), U


def tvp_var(Y, lam=0.99, kap=0.97, gam=0.1, train=156):
    """TVP-VAR(1), equation by equation, with the prior of Week 6, eq. (2.8): coefficients start at zero with variance gam * s_i^2 / s_j^2.

    The first `train` weeks give the scales and the starting covariance matrix (errors of AR(1) models) and are then filtered
    but not reported. Returns coefficients (n x K x K+1), covariances and the log predictive likelihood of each reported week."""
    T, K = Y.shape; Y0 = Y[:train]; s2 = Y0.var(0)
    E = np.column_stack([Y0[1:, i] - np.polyval(np.polyfit(Y0[:-1, i], Y0[1:, i], 1), Y0[:-1, i]) for i in range(K)]); S = E.T @ E / (train - 3)
    B = np.column_stack([Y0.mean(0), np.zeros((K, K))])
    P = np.stack([np.diag(np.r_[100 * s2[i], gam * s2[i] / s2]) for i in range(K)])
    X = np.column_stack([np.ones(T - 1), Y[:-1]]); Z = Y[1:]; n = T - 1
    Bs, Ss, ll = np.empty((n, K, K + 1)), np.empty((n, K, K)), np.empty(n)
    for t in range(n):
        x = X[t]; Pp = P / lam; v = Z[t] - B @ x
        Px = Pp @ x; q = Px @ x; f = q + np.diag(S)
        V = S + np.diag(q); ll[t] = -0.5 * (K * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + v @ np.linalg.solve(V, v))
        G = Px / f[:, None]; B = B + G * v[:, None]; P = Pp - G[:, :, None] * G[:, None, :] * f[:, None, None]
        S = kap * S + (1 - kap) * np.outer(v, v)
        Bs[t], Ss[t] = B, S
    return Bs[train:], Ss[train:], ll[train:]
