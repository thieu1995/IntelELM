"""Approximated Effective Non-Random Extreme Learning Machine (A-ENR-ELM)."""

from numbers import Integral

import numpy as np
from scipy.special import erf, erfinv
from scipy.sparse import issparse

from intelelm.model.standard_elm import ElmRegressor


class _EnrELM:
    def __init__(self, n_neurons):
        if n_neurons is not None and (
            not isinstance(n_neurons, Integral) or isinstance(n_neurons, bool) or n_neurons <= 0
        ):
            raise ValueError("n_neurons must be a positive integer or None.")
        self.n_neurons = n_neurons
        self.beta = None

    def fit(self, X, y):
        X = X.toarray() if issparse(X) else np.asarray(X, dtype=float)
        self.intercept = y.mean(axis=0)

        # Covariance of an infinite erf layer with Gaussian weights of variance 1/n_features.
        kernel = (X @ X.T) * (2 / X.shape[1])
        scales = np.sqrt(1 + kernel.diagonal())
        kernel /= scales[:, None]
        kernel /= scales[None, :]
        np.clip(kernel, -1, 1, out=kernel)
        np.arcsin(kernel, out=kernel)
        kernel *= 2 / np.pi

        eigenvalues, basis = np.linalg.eigh(kernel)
        tolerance = np.finfo(kernel.dtype).eps * len(X) * eigenvalues[-1]
        basis = basis[:, eigenvalues > tolerance]

        # Keep the eigenvectors with the strongest projections onto the centered targets.
        coefficients = basis.T @ (y - self.intercept)
        importance = np.abs(coefficients)
        if coefficients.ndim == 2:
            importance = np.linalg.norm(coefficients, axis=1)
        selected = np.argsort(-importance, kind="stable")[:self.n_neurons]
        target_features = basis[:, selected]
        limit = np.nextafter(1.0, 0.0)
        inverse_features = erfinv(np.clip(target_features, -limit, limit))
        self.weights = np.linalg.lstsq(X, inverse_features, rcond=None)[0]
        self.beta = coefficients[selected]
        return self

    def predict(self, X):
        return erf(X @ self.weights) @ self.beta + self.intercept

    def get_weights(self):
        return {"w": [self.weights], "b": [np.zeros(self.weights.shape[1])],
                "beta": self.beta, "intercept": self.intercept}


class EnrElmRegressor(ElmRegressor):
    """Approximate the A-ENR-ELM regressor of De Canditiis and Veglianti.

    Fit an explicit feature map from the leading target projections of an erf
    neural network Gaussian process kernel. The method is deterministic for fixed
    data and supports one or more continuous targets.

    Parameters
    ----------
    n_neurons : int or None, default=32
        Maximum hidden width, capped by the numerical rank of the training
        kernel. Pass None to use all components with positive eigenvalues above
        numerical tolerance.

    Attributes
    ----------
    n_neurons_ : int
        Number of retained components after fitting.
    """

    def __init__(self, n_neurons=32):
        self.n_neurons = n_neurons

    def _make_network(self):
        return _EnrELM(self.n_neurons)

    def fit(self, X, y):
        super().fit(X, y)
        self.n_neurons_ = self.network.weights.shape[1]
        return self
