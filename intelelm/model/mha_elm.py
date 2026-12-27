#!/usr/bin/env python
# Created by "Thieu" at 10:16 PM, 08/10/2024 --------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from permetrics import RegressionMetric
from sklearn.base import ClassifierMixin, RegressorMixin
from intelelm.model.base_elm import BaseMhaElm
from intelelm.utils.evaluator import PROBABILITY_METRICS, SCORE_METRICS


class MhaElmRegressor(RegressorMixin, BaseMhaElm):
    """
    MhaElmRegressor Class
    =====================
    A regression model based on the `BaseMhaElm` class, designed for optimization-based training
    using various optimizers and regression metrics. It supports flexible network creation and
    evaluation using the Permetrics library.

    Attributes
    ----------
    obj_weights : list, tuple, or np.ndarray, optional
        Weights for multiple objectives in multi-output regression.
    """

    def __init__(self, layer_sizes=(10, ), act_name="elu", obj_name="MSE",
                 optim="BaseGA", optim_params=None, seed=None, verbose=False, obj_weights=None,
                 lb=None, ub=None, mode='single', n_workers=None, termination=None):
        super().__init__(layer_sizes=layer_sizes, act_name=act_name, obj_name=obj_name,
                         optim=optim, optim_params=optim_params, seed=seed, verbose=verbose,
                         lb=lb, ub=ub, mode=mode, n_workers=n_workers, termination=termination)
        self.obj_weights = obj_weights

    def _objective_weights(self):
        size = self.y_temp.shape[1] if self.y_temp.ndim == 2 else 1
        if self.obj_weights is None:
            return np.full(size, 1 / size)
        weights = np.asarray(self.obj_weights, dtype=float)
        if weights.shape != (size,) or not np.isfinite(weights).all():
            raise ValueError(f"obj_weights must contain {size} finite weights.")
        return weights

    def objective_function(self, solution=None):
        """
        Evaluates the fitness function for regression metric

        Parameters
        ----------
        solution : np.ndarray, default=None

        Returns
        -------
        result: float
            The fitness value
        """
        y_pred = self._trial_predictions(solution)
        loss_train = RegressionMetric(self.y_temp, y_pred).get_metric_by_name(self.obj_name)[self.obj_name]
        return loss_train

    def score(self, X, y, method="RMSE"):
        """Return the metric of the prediction.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples. For some estimators this may be a precomputed kernel matrix or a list of generic objects instead with shape
            ``(n_samples, n_samples_fitted)``, where ``n_samples_fitted`` is the number of samples used in the fitting for the estimator.

        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True values for `X`.

        method : str, default="RMSE"
            You can get all of the metrics from Permetrics library: https://github.com/thieu1995/permetrics

        Returns
        -------
        result : float
            The result of selected metric
        """
        return self._BaseElm__score_reg(X, y, method)

    def scores(self, X, y, list_methods=("MSE", "MAE")):
        """Return the list of metrics of the prediction.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples. For some estimators this may be a precomputed kernel matrix or a list of generic objects instead with shape
            ``(n_samples, n_samples_fitted)``, where ``n_samples_fitted`` is the number of samples used in the fitting for the estimator.

        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True values for `X`.

        list_methods : list, default=("MSE", "MAE")
            You can get all of the metrics from Permetrics library: https://github.com/thieu1995/permetrics

        Returns
        -------
        results : dict
            The results of the list metrics
        """
        return self._BaseElm__scores_reg(X, y, list_methods)

    def evaluate(self, y_true, y_pred, list_metrics=("MSE", "MAE")):
        """Return the list of performance metrics of the prediction.

        Parameters
        ----------
        y_true : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True values for `X`.

        y_pred : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Predicted values for `X`.

        list_metrics : list, default=("MSE", "MAE")
            You can get metrics from Permetrics library: https://github.com/thieu1995/permetrics

        Returns
        -------
        results : dict
            The results of the list metrics
        """
        return self._BaseElm__evaluate_reg(y_true, y_pred, list_metrics)


class MhaElmClassifier(ClassifierMixin, BaseMhaElm):
    """
    MhaElmClassifier Class
    =======================
    A classification model based on the `BaseMhaElm` class, designed for optimization-based training
    using various optimizers and classification metrics. It supports flexible network creation and
    evaluation using the Permetrics library.

    Attributes
    ----------
    CLS_OBJ_LOSSES : list
        List of classification objective losses supported by the model.

    return_prob : bool
        Indicates whether the model should return probabilities for multi-class classification.
    """

    def __init__(self, layer_sizes=(10, ), act_name="elu", obj_name="F1S",
                 optim="BaseGA", optim_params=None, seed=None, verbose=False,
                 lb=None, ub=None, mode='single', n_workers=None, termination=None):
        super().__init__(layer_sizes=layer_sizes, act_name=act_name, obj_name=obj_name,
                         optim=optim, optim_params=optim_params, seed=seed, verbose=verbose,
                         lb=lb, ub=ub, mode=mode, n_workers=n_workers, termination=termination)

    @property
    def return_prob(self):
        """Whether the objective consumes probabilities or decision scores."""
        return self.obj_name in (PROBABILITY_METRICS | SCORE_METRICS)

    def predict_proba(self, X):
        """Return softmax-normalized scores in `classes_` order."""
        return self._predict_proba(X)

    def objective_function(self, solution=None):
        """
        Evaluates the fitness function for classification metric

        Parameters
        ----------
        solution : np.ndarray, default=None

        Returns
        -------
        result: float
            The fitness value
        """
        scores = self._trial_predictions(solution)
        y_true = self.network.obj_scaler.inverse_transform(self.y_temp)
        return self._classification_metric(y_true, scores, self.obj_name)

    def score(self, X, y, method="AS"):
        """
        Return the metric on the given test data and labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.

        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True labels for `X`.

        method : str, default="AS"
            You can get all of the metrics from Permetrics library: https://github.com/thieu1995/permetrics

        Returns
        -------
        result : float
            The result of selected metric
        """
        return self._BaseElm__score_cls(X, y, method)

    def scores(self, X, y, list_methods=("AS", "RS")):
        """
        Return the list of metrics on the given test data and labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.

        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True labels for `X`.

        list_methods : list, default=("AS", "RS")
            You can get all of the metrics from Permetrics library: https://github.com/thieu1995/permetrics

        Returns
        -------
        results : dict
            The results of the list metrics
        """
        return self._BaseElm__scores_cls(X, y, list_methods)

    def evaluate(self, y_true, y_pred, list_metrics=("AS", "RS")):
        """
        Return the list of performance metrics on the given test data and labels.

        Parameters
        ----------
        y_true : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True values for `X`.

        y_pred : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Predicted values for `X`.

        list_metrics : list, default=("AS", "RS")
            You can get metrics from Permetrics library: https://github.com/thieu1995/permetrics

        Returns
        -------
        results : dict
            The results of the list metrics
        """
        return self._BaseElm__evaluate_cls(y_true, y_pred, list_metrics)
