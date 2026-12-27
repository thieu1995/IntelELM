import numpy as np
import pytest
from sklearn.base import clone

from intelelm import Data, DataTransformer, get_dataset
from intelelm.utils.activation import hard_shrink


@pytest.mark.parametrize("lmbda", [None, 0, 0.6, 2])
def test_yeo_johnson_round_trip_with_negative_values(lmbda):
    X = np.array([[-2.0], [-0.5], [0.0], [1.0], [5.0]])
    scaler = clone(DataTransformer("yeo-johnson", {"lmbda": lmbda}))
    transformed = scaler.fit_transform(X)
    np.testing.assert_allclose(scaler.inverse_transform(transformed), X)


def test_dataset_split_and_scaling_preserve_shapes():
    data = get_dataset("Iris")
    X_train, X_test, y_train, y_test = data.split_train_test(random_state=0, inplace=False)
    assert data.X_train is None
    assert len(X_train) == len(y_train) == 120
    assert len(X_test) == len(y_test) == 30
    X_scaled, _ = Data.scale([[1, 2, 3]])
    assert X_scaled.shape == (1, 3)
    with pytest.raises(ValueError, match="Unknown dataset"):
        get_dataset("unavailable")


def test_hard_shrink_zeroes_values_inside_threshold():
    np.testing.assert_array_equal(hard_shrink(np.array([-2, -0.5, 0, 0.5, 2])), [-2, 0, 0, 0, 2])
