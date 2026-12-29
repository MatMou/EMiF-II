"""TVP-VAR(1) with forgetting factors, used to create the problem sheets. The notebook contains the same functions."""
import numpy as np

TRAIN = 156


def tvp_var(Y, lam, kap, train=TRAIN):
    """Filter for y_t = (I kron x_t') b_t + u_t with x_t = (1, y_{t-1}')'. Starts from OLS on the first `train` observations."""
    T, K = Y.shape
    X = np.column_stack([np.ones(T - 1), Y[:-1]]); Z = Y[1:]
    k = K + 1
    x0, z0 = X[:train], Z[:train]
    XX = np.linalg.inv(x0.T @ x0); B0 = XX @ x0.T @ z0
    U0 = z0 - x0 @ B0; S = U0.T @ U0 / (train - k)
    b, P = B0.T.ravel(), np.kron(S, XX)
    n = len(Z) - train
    out = {"b": np.empty((n, K * k)), "P": np.empty((n, K * k, K * k)), "S": np.empty((n, K, K)), "v": np.empty((n, K)), "ll": np.empty(n)}
    for i in range(n):
        H = np.kron(np.eye(K), X[train + i])
        Pp = P / lam
        v = Z[train + i] - H @ b
        V = H @ Pp @ H.T + S
        G = np.linalg.solve(V, H @ Pp).T
        out["ll"][i] = -0.5 * (K * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + v @ np.linalg.solve(V, v))
        b, P = b + G @ v, Pp - G @ V @ G.T
        P = (P + P.T) / 2                              # keeps P symmetric in spite of rounding
        S = kap * S + (1 - kap) * np.outer(v, v)
        out["b"][i], out["P"][i], out["S"][i], out["v"][i] = b, P, S, v
    out["A"] = out["b"].reshape(n, K, k)[:, :, 1:]
    return out
