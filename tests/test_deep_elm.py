import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from intelelm import DeepElmClassifier, DeepElmRegressor


def test_deep_regressor_learns_each_hidden_layer_and_repeats_fit():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 3))
    y = np.column_stack((X[:, 0] + np.tanh(X[:, 1]), X[:, 2] - X[:, 0]))
    model = clone(DeepElmRegressor(layer_sizes=(12, 6), seed=0, alpha=0.01))
    model.fit(X, y)
    weights = model.get_weights()
    prediction = model.predict(X)

    assert [w.shape for w in weights["w"]] == [(3, 12), (12, 6)]
    assert prediction.shape == y.shape
    assert np.mean((prediction - y) ** 2) < 0.1
    model.fit(X, y)
    np.testing.assert_allclose(model.predict(X), prediction)
    model.fit(X * 2, y)
    assert not np.allclose(model.get_weights()["w"][0], weights["w"][0])


def test_deep_classifier_uses_original_labels_and_predicts_unseen_rows():
    iris = load_iris()
    labels = iris.target_names[iris.target]
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, labels, test_size=0.25, stratify=labels, random_state=0,
    )
    model = make_pipeline(StandardScaler(), DeepElmClassifier(layer_sizes=(24, 12), seed=7))
    model.fit(X_train, y_train)
    assert model.score(X_test, y_test) > 0.75
    assert model.predict(X_test[:1])[0] in labels
    np.testing.assert_allclose(model.predict_proba(X_test[:1]).sum(axis=1), 1)


def test_deep_regularization_validation():
    with pytest.raises(ValueError, match="ae_alpha"):
        DeepElmRegressor(ae_alpha=0).fit([[1], [2]], [1, 2])
