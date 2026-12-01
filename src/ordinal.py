"""Logit cumulativo (modelo de chances proporcionais) compatível com scikit-learn.

As classes têm ordem: Green (0) < Light (1) < Medium (2) < Dark (3). O modelo projeta
cada imagem num único eixo de "quão torrado", s(x) = w·x, e corta esse eixo em K-1
limiares ordenados θ_1 < θ_2 < ... < θ_{K-1}:

    P(y <= k | x) = σ(θ_k - w·x)          (σ = função logística)
    P(y  = k | x) = P(y <= k) - P(y <= k-1)

Treino: minimiza a log-verossimilhança negativa + (alpha/2)·||w||² com L-BFGS.
Os limiares são escritos como θ_1 e incrementos positivos (exp), então ficam sempre
em ordem e as probabilidades nunca ficam negativas.

Referência: McCullagh, P. Regression models for ordinal data. JRSS-B, 1980.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, check_X_y, check_array


class OrdinalLogistic(ClassifierMixin, BaseEstimator):
    """Logit cumulativo com penalidade L2 nos pesos."""

    def __init__(self, alpha: float = 1.0, max_iter: int = 1000):
        self.alpha = alpha
        self.max_iter = max_iter

    # ------------------------------------------------------------ parâmetros
    def _unpack(self, params, d):
        w = params[:d]
        theta1 = params[d]
        gaps = np.exp(params[d + 1:])
        theta = np.concatenate([[theta1], theta1 + np.cumsum(gaps)])
        return w, theta

    def _nll_grad(self, params, X, y, K):
        n, d = X.shape
        w, theta = self._unpack(params, d)
        s = X @ w
        # limites superior (a) e inferior (b) de cada amostra no eixo
        upper = np.where(y < K - 1, theta[np.minimum(y, K - 2)] - s, np.inf)
        lower = np.where(y > 0, theta[np.maximum(y - 1, 0)] - s, -np.inf)
        Fa, Fb = expit(upper), expit(lower)
        p = np.clip(Fa - Fb, 1e-12, None)
        fa = np.where(np.isfinite(upper), Fa * (1 - Fa), 0.0)
        fb = np.where(np.isfinite(lower), Fb * (1 - Fb), 0.0)

        nll = -np.log(p).sum() + 0.5 * self.alpha * w @ w
        # gradiente em w
        gw = X.T @ ((fa - fb) / p) + self.alpha * w
        # gradiente nos limiares θ_k
        gtheta = np.zeros(K - 1)
        np.add.at(gtheta, np.minimum(y, K - 2)[y < K - 1], -(fa / p)[y < K - 1])
        np.add.at(gtheta, np.maximum(y - 1, 0)[y > 0], (fb / p)[y > 0])
        # regra da cadeia para (θ_1, log-incrementos)
        g1 = gtheta.sum()
        gaps = np.exp(params[d + 1:])
        g_gaps = np.array([gtheta[m:].sum() * gaps[m - 1] for m in range(1, K - 1)])
        return nll, np.concatenate([gw, [g1], g_gaps])

    # ------------------------------------------------------------ API sklearn
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        if K < 2:
            raise ValueError("são necessárias ao menos 2 classes")
        yi = np.searchsorted(self.classes_, y)
        d = X.shape[1]
        # início: pesos zero, limiares nos quantis acumulados das classes
        cum = np.cumsum(np.bincount(yi, minlength=K))[:-1] / len(yi)
        theta0 = np.log(np.clip(cum, 1e-3, 1 - 1e-3) / (1 - np.clip(cum, 1e-3, 1 - 1e-3)))
        theta0 = np.maximum.accumulate(theta0 + np.arange(K - 1) * 1e-3)
        x0 = np.concatenate([np.zeros(d), [theta0[0]], np.log(np.maximum(np.diff(theta0), 1e-3))])
        res = minimize(self._nll_grad, x0, args=(X, yi, K), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter})
        self.coef_, self.thresholds_ = self._unpack(res.x, d)
        self.n_iter_ = res.nit
        return self

    def decision_function(self, X):
        """Posição de cada imagem no eixo de torra (s = w·x)."""
        check_is_fitted(self, "coef_")
        return check_array(X) @ self.coef_

    def predict_proba(self, X):
        s = self.decision_function(X)
        cdf = expit(self.thresholds_[None, :] - s[:, None])            # P(y <= k)
        cdf = np.hstack([np.zeros((len(s), 1)), cdf, np.ones((len(s), 1))])
        return np.clip(np.diff(cdf, axis=1), 0.0, 1.0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
