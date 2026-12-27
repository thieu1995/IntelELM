"""Kernel Extreme Learning Machines for regression and classification."""

from numbers import Integral, Real

import numpy as np
from sklearn.kernel_ridge import KernelRidge

from intelelm.model.standard_elm import ElmClassifier, ElmRegressor


class _KernelELM:
    def __init__(self, kernel, alpha, gamma, degree, coef0):
        if kernel not in ("rbf", "linear", "polynomial", "laplacian", "cosine") and not callable(kernel):
            raise ValueError(f"Unknown kernel: {kernel!r}.")
        if not isinstance(alpha, Real) or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be a positive finite number.")
        if gamma is not None and (not isinstance(gamma, Real) or not np.isfinite(gamma) or gamma <= 0):
            raise ValueError("gamma must be None or a positive finite number.")
        if not isinstance(degree, Integral) or degree <= 0:
            raise ValueError("degree must be a positive integer.")
        if not isinstance(coef0, Real) or not np.isfinite(coef0) or coef0 < 0:
            raise ValueError("coef0 must be a nonnegative finite number.")
        self.readout = KernelRidge(kernel=kernel, alpha=alpha, gamma=gamma, degree=degree, coef0=coef0)
        self.beta = None

    def fit(self, X, y):
        self.readout.fit(X, y)
        self.beta = self.readout.dual_coef_
        return self

    def predict(self, X):
        return self.readout.predict(X)

    def get_weights(self):
        return {"beta": self.beta, "X_fit": self.readout.X_fit_}


class _KernelElmEstimator:
    def __init__(self, kernel="rbf", alpha=0.01, gamma=None, degree=3, coef0=1.0):
        self.kernel = kernel
        self.alpha = alpha
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0

    def _make_network(self):
        return _KernelELM(self.kernel, self.alpha, self.gamma, self.degree, self.coef0)


class KernelElmRegressor(_KernelElmEstimator, ElmRegressor):
    """Fit the regularized dual form of an ELM using a kernel Gram matrix.

    Parameters
    ----------
    kernel : str or callable, default="rbf"
        One of "rbf", "linear", "polynomial", "laplacian", "cosine", or a callable
        that takes two samples and returns a positive semidefinite kernel value.
    alpha : float, default=0.01
        Positive regularization added to the diagonal of the Gram matrix.
    gamma : float or None, default=None
        Kernel coefficient for RBF, polynomial, and Laplacian kernels. The
        default is the inverse of the number of input features.
    degree : int, default=3
        Degree of the polynomial kernel.
    coef0 : float, default=1.0
        Constant added inside the polynomial kernel.
    """


class KernelElmClassifier(_KernelElmEstimator, ElmClassifier):
    """Classify with a kernel ELM trained on one-hot targets.

    Parameters match :class:`KernelElmRegressor`. Probability columns follow
    ``classes_`` as in :class:`~intelelm.model.standard_elm.ElmClassifier`.
    """
