import numpy as np
import pytest
from scipy.special import erf
from sklearn.base import clone

from intelelm import EnrElmRegressor


def test_enr_fits_explicit_erf_feature_map_and_learns_selected_neurons():
    X = np.array([[-1.0], [1.0]])
    y = np.array([2.0, 4.0])
    model = clone(EnrElmRegressor(n_neurons=1)).fit(X, y)
    test = np.array([[-2.0], [0.0], [0.5]])
    np.testing.assert_allclose(model.predict(X), y)
    weights = model.get_weights()
    np.testing.assert_allclose(model.predict(test), erf(test @ weights["w"][0]) @ weights["beta"] + y.mean())
    assert model.n_neurons_ == 1
    assert model.predict(test)[1] == pytest.approx(3.0)


def test_enr_is_repeatable_with_duplicate_samples_and_multiple_outputs():
    grid = np.linspace(-2, 2, 41)
    X = np.column_stack((grid, grid**2))
    y = np.column_stack((2 - erf(grid), erf(grid**2)))
    model = EnrElmRegressor(n_neurons=6)
    model.fit(np.concatenate((X, X[:3])), np.concatenate((y, y[:3])))
    prediction = model.predict(X)

    assert model.n_neurons_ == 6
    assert prediction.shape == y.shape
    assert np.mean((prediction - y)**2) < 0.12
    model.fit(np.concatenate((X, X[:3])), np.concatenate((y, y[:3])))
    np.testing.assert_allclose(model.predict(X), prediction)


def test_enr_zero_rank_kernel_predicts_the_target_mean():
    model = EnrElmRegressor(n_neurons=None).fit(np.zeros((3, 2)), [1, 2, 6])
    assert model.n_neurons_ == 0
    np.testing.assert_allclose(model.predict([[2, 3], [4, 5]]), [3, 3])


def test_enr_rejects_nonpositive_width():
    with pytest.raises(ValueError, match="n_neurons"):
        EnrElmRegressor(n_neurons=0).fit([[1], [2]], [1, 2])
