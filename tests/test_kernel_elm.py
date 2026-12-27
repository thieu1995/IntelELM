import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.datasets import make_moons
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, train_test_split

from intelelm import KernelElmClassifier, KernelElmRegressor


def test_kernel_regressor_matches_regularized_dual_solution_for_multiple_targets():
    X = np.array([[0.0], [1.0], [1.0], [3.0]])
    y = np.column_stack((X.ravel(), X.ravel() ** 2))
    test = np.array([[0.5], [2.0]])
    gamma, alpha = 0.4, 0.2
    model = clone(KernelElmRegressor(gamma=gamma, alpha=alpha)).fit(X, y)
    weights = np.linalg.solve(rbf_kernel(X, gamma=gamma) + alpha * np.eye(len(y)), y)

    np.testing.assert_allclose(model.get_weights()["beta"], weights)
    np.testing.assert_allclose(model.predict(test), rbf_kernel(test, X, gamma=gamma) @ weights)
    np.testing.assert_allclose(model.predict(csr_matrix(test)), model.predict(test))


def test_kernel_classifier_works_in_grid_search_with_nonconsecutive_labels():
    X, y = make_moons(n_samples=100, noise=0.1, random_state=0)
    y = np.where(y, "inner", "outer")
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, stratify=y)
    search = GridSearchCV(KernelElmClassifier(), {"gamma": [0.2, 1.0]}, cv=3, error_score="raise")
    search.fit(X_train, y_train)
    model = search.best_estimator_
    assert model.score(X_test, y_test) > 0.9
    probabilities = model.predict_proba(X_test)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(model.classes_[probabilities.argmax(axis=1)], model.predict(X_test))


@pytest.mark.parametrize("params", [{"kernel": "unknown"}, {"alpha": 0}, {"gamma": float("nan")}])
def test_kernel_regressor_validates_parameters(params):
    with pytest.raises(ValueError, match=next(iter(params))):
        KernelElmRegressor(**params).fit([[1], [2]], [1, 2])
