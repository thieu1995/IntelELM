import numpy as np
import pandas as pd
import pytest
from mealpy import GA
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score

from intelelm import AutomatedMhaElmComparator, AutomatedMhaElmTuner, ElmClassifier, ElmRegressor, MhaElmClassifier, MhaElmRegressor
from intelelm.model.base_elm import MultiLayerELM


def test_seeded_multilayer_weights_round_trip_and_refit():
    X = np.random.default_rng(42).normal(size=(30, 2))
    y = X[:, 0] ** 2 + X[:, 1]
    original = MultiLayerELM((8, 3), "rrelu", seed=0).fit(X, y)
    weights = original.encode()
    decoded = MultiLayerELM((8, 3), "rrelu", seed=0)
    decoded.input_size = X.shape[1]
    decoded.decode(weights, X, y)

    np.testing.assert_array_equal(weights, decoded.encode())
    np.testing.assert_allclose(original.predict(X), decoded.predict(X))
    original.fit(X, y)
    np.testing.assert_array_equal(original.encode(), weights)
    assert not np.array_equal(MultiLayerELM((8, 3), "rrelu", seed=1).fit(X, y).encode(), weights)


def test_classifier_accepts_original_labels_and_returns_probabilities_for_one_row():
    X = [[-3], [-2], [-1], [1], [2], [3]]
    y = ["left"] * 3 + ["right"] * 3
    model = clone(ElmClassifier(layer_sizes=8, act_name="rrelu", seed=0))
    assert is_classifier(model)
    with pytest.raises(NotFittedError):
        model.predict(X)

    model.fit(pd.DataFrame(X, columns=["value"]), y)
    sample = pd.DataFrame([[2.5]], columns=["value"])
    proba = model.predict_proba(sample)
    assert proba.shape == (1, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    np.testing.assert_array_equal(model.predict(sample), ["right"])
    np.testing.assert_allclose(model.predict(sample, return_prob=True), proba)
    assert np.isfinite(model.score(sample, ["right"], method="CEL"))
    assert np.all(cross_val_score(model, X, y, scoring="accuracy", cv=3) == 1)


def test_threaded_mealpy_refit_is_reproducible_and_keeps_optimizer_template():
    X = np.linspace(-2, 2, 40).reshape(-1, 1)
    y = np.column_stack((X.ravel() ** 2, X.ravel() ** 3))
    options = {"name": "Custom GA", "epoch": 3}
    optimizer = GA.BaseGA(epoch=2, pop_size=10)
    model = MhaElmRegressor(layer_sizes=5, act_name="rrelu", optim=optimizer, optim_params=options,
                            seed=0, obj_weights=np.array([0.75, 0.25]), lb=np.array([-2.0]), ub=np.array([2.0]),
                            mode="thread", n_workers=2)
    model.fit(X, y)
    prediction = model.predict(X)
    loss = model.loss_train.copy()
    model.fit(X, y)

    np.testing.assert_allclose(prediction, model.predict(X))
    np.testing.assert_allclose(loss, model.loss_train)
    assert model.best_fit == pytest.approx(model.objective_function(model.solution) @ model.obj_weights)
    assert model.get_name() == "Custom GA-ELM"
    assert optimizer.epoch == 2
    assert options == {"name": "Custom GA", "epoch": 3}
    with pytest.raises(ValueError, match="lb must contain"):
        model.set_lb_ub([-2, -2], [2, 2], 3)


def test_mealpy_binary_probability_objective_matches_the_fitted_classifier():
    X = np.linspace(-2, 2, 20).reshape(-1, 1)
    y = np.where(X.ravel() < 0, "negative", "positive")
    model = MhaElmClassifier(obj_name="BSL", seed=42, optim_params={"epoch": 2, "pop_size": 10}).fit(X, y)
    assert model.best_fit == pytest.approx(model.score(X, y, method="BSL"))


def test_mealpy_multiclass_f1_accepts_pandas_string_targets():
    X = np.arange(30).reshape(-1, 1)
    y = pd.Series(np.repeat(["oak", "ash", "elm"], 10), dtype="string")
    model = MhaElmClassifier(obj_name="F1S", seed=0, optim_params={"epoch": 2, "pop_size": 10}).fit(X, y)
    assert model.best_fit == pytest.approx(model.score(X, y.to_numpy(dtype=object), method="F1S"))
    assert model.evaluate(y.to_numpy(dtype=object).reshape(-1, 1), model.predict(X), ["F1S"])["F1S"] > 0


def test_constant_classifier_has_zero_probability_and_hinge_losses():
    X, y = [[1], [2], [3]], ["same"] * 3
    model = ElmClassifier(seed=0).fit(X, y)
    assert model.scores(X, y, ["CEL", "BSL", "HGL"]) == {"CEL": 0.0, "BSL": 0.0, "HGL": 0.0}


def test_seeded_tuning_and_comparison_reuse_trial_seeds(tmp_path):
    X = np.linspace(-2, 2, 24).reshape(-1, 1)
    y = np.where(X.ravel() < 0, "left", "right")
    tuner = AutomatedMhaElmTuner(
        param_dict={"layer_sizes": [4, 6], "optim_params__epoch": [2], "optim_params__pop_size": [10]},
        search_method="randomsearch", scoring="F1S", cv=2, n_iter=1, seed=0, error_score="raise",
    )
    tuner.fit(X, y)
    params, prediction = tuner.best_params_, tuner.predict(X)
    tuner.fit(X, y)
    assert tuner.best_params_ == params
    np.testing.assert_array_equal(tuner.predict(X), prediction)

    optimizers = {key: {"epoch": 2, "pop_size": 10} for key in ("BaseGA", "OriginalPSO")}
    comparator = AutomatedMhaElmComparator(optim_dict=optimizers, layer_sizes=4, seed=0)
    first = comparator.compare_cross_val_score(X, y, cv=2, n_trials=2, to_csv=False, error_score="raise")
    second = comparator.compare_cross_val_score(X, y, cv=2, n_trials=2, saved_file_path=tmp_path / "summary")
    pd.testing.assert_frame_equal(first, second)
    assert set(first["model_name"]) == {"BaseGA-ELM", "OriginalPSO-ELM"}
    assert {type(model.optim).__name__ if not isinstance(model.optim, str) else model.optim
            for model in comparator.models} == set(optimizers)
    assert first.groupby("trial")["seed"].nunique().tolist() == [1, 1]
    assert first["seed"].nunique() == 2
    assert (tmp_path / "summary.csv").is_file()


def test_single_sample_multioutput_csv_and_model_round_trip(tmp_path):
    X = [[1], [2], [3], [4]]
    y = [[1, 2], [2, 4], [3, 6], [4, 8]]
    model = ElmRegressor(layer_sizes=3, seed=0).fit(X, y)
    model.save_y_predicted(X[:1], y[:1], save_path=tmp_path)
    frame = pd.read_csv(tmp_path / "y_predicted.csv")
    assert list(frame) == ["y_true_0", "y_pred_0", "y_true_1", "y_pred_1"]
    assert frame[["y_true_0", "y_true_1"]].values.tolist() == y[:1]
    model.save_model(tmp_path, "model")
    restored = ElmRegressor.load_model(tmp_path, "model")
    np.testing.assert_allclose(model.predict(X), restored.predict(X))


def test_loading_a_classifier_restores_missing_legacy_sklearn_metadata(tmp_path):
    model = ElmClassifier(seed=0).fit([[1], [2], [3], [4]], ["ash", "ash", "elm", "elm"])
    expected = model.predict_proba([[1], [4]])
    del model.n_features_in_
    del model.classes_
    model.save_model(tmp_path)

    restored = ElmClassifier.load_model(tmp_path)
    np.testing.assert_array_equal(restored.classes_, ["ash", "elm"])
    assert restored.n_features_in_ == 1
    np.testing.assert_allclose(restored.predict_proba([[1], [4]]), expected)
