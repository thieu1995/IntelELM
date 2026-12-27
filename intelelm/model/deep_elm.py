"""Deep ELMs with layer-wise training using stacked ELM autoencoders."""

from numbers import Real

import numpy as np
from scipy.linalg import solve
from scipy.sparse import issparse

from intelelm.model.base_elm import MultiLayerELM
from intelelm.model.standard_elm import ElmClassifier, ElmRegressor


def _ridge_weights(hidden, targets, alpha):
    n_samples, n_features = hidden.shape
    if n_features <= n_samples:
        gram = hidden.T @ hidden
        gram.flat[::n_features + 1] += alpha
        return solve(gram, hidden.T @ targets, assume_a="pos")
    gram = hidden @ hidden.T
    gram.flat[::n_samples + 1] += alpha
    return hidden.T @ solve(gram, targets, assume_a="pos")


class _DeepELM(MultiLayerELM):
    def __init__(self, layer_sizes, act_name, seed, alpha, ae_alpha):
        super().__init__(layer_sizes, act_name, seed)
        for name, value in (("alpha", alpha), ("ae_alpha", ae_alpha)):
            if not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number.")
        self.alpha = alpha
        self.ae_alpha = ae_alpha

    def fit(self, X, y):
        self._reset_generator()
        self.input_size = X.shape[1]
        self.weights, self.biases = [], []
        features = X.toarray() if issparse(X) else np.asarray(X, dtype=float)
        for layer, width in enumerate(self.layer_sizes):
            mean = features.mean(axis=0)
            centered = features - mean
            n_features = features.shape[1]
            tall, short = max(n_features, width), min(n_features, width)
            projection, _ = np.linalg.qr(self.generator.standard_normal((tall, short)))
            if width > n_features:
                projection = projection.T
            random_bias = self.generator.standard_normal(width)
            hidden = self._activate(centered @ projection + random_bias, layer)
            decoder = _ridge_weights(hidden, centered, self.ae_alpha)
            encoder = decoder.T
            # Keep large reconstruction coefficients from saturating the next activation.
            encoder = encoder / np.maximum(1, (centered @ encoder).std(axis=0))
            bias = -(mean @ encoder)
            self.weights.append(encoder)
            self.biases.append(bias)
            features = self._activate(features @ encoder + bias, layer)
        feature_mean = features.mean(axis=0)
        target_mean = y.mean(axis=0)
        self.beta = _ridge_weights(features - feature_mean, y - target_mean, self.alpha)
        self.intercept = target_mean - feature_mean @ self.beta
        return self

    def predict(self, X):
        return super().predict(X) + self.intercept

    def get_weights(self):
        return {**super().get_weights(), "intercept": self.intercept}


class DeepElmRegressor(ElmRegressor):
    """Regress on features learned by a stack of ridge-regularized ELM autoencoders.

    Parameters
    ----------
    layer_sizes : int or sequence of int, default=(32, 16)
        Width of each learned hidden layer.
    act_name : str, default="tanh"
        Activation for the autoencoders and their learned projections.
    alpha : float, default=0.001
        Positive L2 regularization of the supervised output weights.
    ae_alpha : float, default=0.1
        Positive L2 regularization of the reconstruction weights in every layer.
    seed : int or None, default=None
        Seed for the random orthogonal autoencoder projections.
    """

    def __init__(self, layer_sizes=(32, 16), act_name="tanh", alpha=0.001, ae_alpha=0.1, seed=None):
        super().__init__(layer_sizes=layer_sizes, act_name=act_name, seed=seed)
        self.alpha = alpha
        self.ae_alpha = ae_alpha

    def _make_network(self):
        return _DeepELM(self.layer_sizes, self.act_name, self.seed, self.alpha, self.ae_alpha)


class DeepElmClassifier(ElmClassifier):
    """Classify with stacked ELM autoencoders and a regularized one-hot readout.

    Parameters match :class:`DeepElmRegressor`. Probability columns follow
    ``classes_`` as in :class:`~intelelm.model.standard_elm.ElmClassifier`.
    """

    def __init__(self, layer_sizes=(32, 16), act_name="tanh", alpha=0.001, ae_alpha=0.1, seed=None):
        super().__init__(layer_sizes=layer_sizes, act_name=act_name, seed=seed)
        self.alpha = alpha
        self.ae_alpha = ae_alpha

    def _make_network(self):
        return _DeepELM(self.layer_sizes, self.act_name, self.seed, self.alpha, self.ae_alpha)
