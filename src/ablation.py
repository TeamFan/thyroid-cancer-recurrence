"""Matched ridge logistic fits with and without the treatment-response field."""
import numpy as np
import pandas as pd

PENALTIES = np.logspace(-5, -1, 9)


def auc_kernel(p, y):
    diff = p[y, None] - p[~y]
    return (diff > 0) + .5*(diff == 0)


def design(fit, other):
    """Use training levels and moments throughout, including inside each fold."""
    def encode(frame):
        return pd.get_dummies(frame.drop(columns=["Recurred", "Age"]), dtype=float)

    levels = encode(fit)
    age = fit.Age
    return tuple(np.column_stack((
        np.ones(len(frame)), (frame.Age - age.mean()) / age.std(ddof=0),
        encode(frame).reindex(columns=levels.columns, fill_value=0),
    )) for frame in (fit, other))


def fit_ridge(x, y, penalty):
    """Minimize mean logistic loss with a quadratic penalty on slopes."""
    n, width = x.shape
    diag = np.full(width, penalty)
    diag[0] = 0
    beta = np.zeros(width)

    def loss(b):
        z = x @ b
        return (np.logaddexp(0, z) - y*z).mean() + .5 * (b*diag) @ b

    for _ in range(60):
        p = np.exp(-np.logaddexp(0, -x @ beta))
        gradient = x.T @ (p-y)/n + diag*beta
        if np.max(np.abs(gradient)) < 1e-9:
            return beta
        curvature = x.T @ ((p*(1-p))[:, None]*x)/n + np.diag(diag)
        step = np.linalg.solve(curvature, gradient)
        scale = 1.
        while loss(beta-scale*step) > loss(beta) - 1e-4*scale*(gradient @ step):
            scale *= .5
            if scale < 1e-12:
                raise ArithmeticError("ridge line search stalled")
        beta -= scale*step
    raise ArithmeticError("ridge score equations did not converge")


def tuned_scores(fit, hold, groups=None):
    """Select the penalty by pooled log loss on stratified or supplied folds."""
    fit = fit.sort_index()
    y = fit.Recurred.eq("Yes").to_numpy(dtype=float)
    if groups is None:
        rng = np.random.default_rng(42)
        fold = np.empty(len(fit),dtype=int)
        for label in (0,1):
            ids = rng.permutation(np.flatnonzero(y==label))
            fold[ids] = np.arange(len(ids)) % 5
    else:
        fold = groups.loc[fit.index].to_numpy()
        if set(fold)!=set(range(5)):
            raise ValueError("expected five populated inner folds")
    losses = np.zeros(len(PENALTIES))
    for k in range(5):
        keep = fold != k
        x, v = design(fit.iloc[keep], fit.iloc[~keep])
        for i, penalty in enumerate(PENALTIES):
            z = v @ fit_ridge(x, y[keep], penalty)
            losses[i] += np.sum(np.logaddexp(0, z) - y[~keep]*z)
    penalty = PENALTIES[np.argmin(losses)]
    x, v = design(fit, hold)
    z = v @ fit_ridge(x, y, penalty)
    return np.exp(-np.logaddexp(0, -z)), dict(
        penalty=penalty, grid=PENALTIES.tolist(), cv_loss=(losses/len(y)).tolist())
