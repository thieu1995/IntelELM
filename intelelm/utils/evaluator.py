#!/usr/bin/env python
# Created by "Thieu" at 06:52, 10/08/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from functools import partial
import numpy as np
from permetrics.regression import RegressionMetric
from permetrics.classification import ClassificationMetric


PROBABILITY_METRICS = frozenset({"CEL", "KLDL", "BSL", "ECE", "MCE"})
RANKING_METRICS = frozenset({"ROC-AUC", "ROC", "AUC", "GINI"})
SCORE_METRICS = RANKING_METRICS | {"HGL", "APS", "TKAS"}
LABEL_AVERAGE_METRICS = frozenset({
    "PS", "NPV", "RS", "SS", "F1S", "F2S", "FBS", "MCC", "HML", "LS", "CKS", "JSI", "JSS", "GMS",
})


def _metric_array(values):
    values = np.asarray(values)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values.ravel()
    if values.dtype.kind in "OT":
        values = np.asarray(values.tolist())
    if values.dtype.kind == "S":
        return values.astype(str)
    if values.dtype.kind == "b":
        return values.astype(int)
    return values


def classification_metric(y_true, prediction, method, classes=None):
    """Evaluate a PerMetrics classification metric with the appropriate inputs."""
    y_true = _metric_array(y_true)
    prediction = _metric_array(prediction)
    params = {}
    if classes is not None and method in (SCORE_METRICS | PROBABILITY_METRICS):
        classes = _metric_array(classes)
        labels = y_true.ravel()
        targets = labels[:, None] == classes
        if not targets.any(axis=1).all():
            raise ValueError("y_true contains labels the classifier did not see during fit.")
        if len(classes) == 1 and method in {"CEL", "KLDL", "BSL", "HGL"}:
            return 0.0
        if method in {"CEL", "KLDL", "BSL"}:
            y_true = targets.astype(float)
        elif method == "HGL":
            best_other = np.max(np.where(targets, -np.inf, prediction), axis=1)
            correct = prediction[np.arange(len(labels)), np.argmax(targets, axis=1)]
            return float(np.mean(np.maximum(0, 1 + best_other - correct)))
        elif method in RANKING_METRICS:
            prediction = prediction[:, targets.any(axis=0)]
        else:
            params["labels"] = classes
    elif method in LABEL_AVERAGE_METRICS:
        true_labels = y_true.argmax(axis=1) if y_true.ndim == 2 else y_true
        predicted_labels = prediction.argmax(axis=1) if prediction.ndim == 2 else prediction
        labels = np.union1d(true_labels, predicted_labels)
        if len(labels) == 2:
            params["pos_label"] = labels[-1]
        else:
            params["average"] = "weighted"
    return ClassificationMetric(y_true, prediction).get_metric_by_name(method, params)[method]


def get_metrics(problem, y_true, y_pred, metrics=None, testcase="test"):
    """
    Calculates metrics for regression or classification tasks.

    This function takes the true labels (y_true), predicted labels (y_pred), problem type
    (regression or classification), a dictionary or list of metrics to calculate, and an
    optional test case name. It returns a dictionary containing the calculated metrics with
    descriptive names.

    Args:
        problem (str): The type of problem, either "regression" or "classification".
        y_true (array-like): The true labels.
        y_pred (array-like): The predicted labels.
        metrics (dict or list, optional): A dictionary or list of metrics to calculate. Defaults to None.
        testcase (str, optional): An optional test case name to prepend to the metric names. Defaults to "test".

    Returns:
        dict: A dictionary containing the calculated metrics with descriptive names.

    Raises:
        ValueError: If the `metrics` parameter is not a list or dictionary.
    """
    if metrics is None:
        metrics = ("MSE", "MAE") if problem == "regression" else ("AS", "F1S")
    if problem == "regression":
        evaluator = RegressionMetric(y_true, y_pred)
    else:
        evaluator = ClassificationMetric(_metric_array(y_true), _metric_array(y_pred))
    if type(metrics) is dict:
        result = evaluator.get_metrics_by_dict(metrics)     # Calculate metrics using a dictionary
    elif type(metrics) in (tuple, list):
        if problem == "regression":
            result = evaluator.get_metrics_by_list_names(metrics)
        else:
            result = {metric: classification_metric(y_true, y_pred, metric) for metric in metrics}
    else:
        raise ValueError("metrics parameter should be a list or dict")
    final_result = {}
    for key, value in result.items():
        if testcase is None or testcase == "":
            final_result[f"{key}"] = value              # Add metric name without test case prefix if not provided
        else:
            final_result[f"{key}_{testcase}"] = value   # Add metric name with test case prefix
    return final_result


def get_all_regression_metrics():
    """
    Gets a dictionary of all supported regression metrics.

    This function returns a dictionary where keys are metric names and values are their optimization types ("min" or "max").

    Returns:
        dict: A dictionary containing all supported regression metrics.
    """
    UNUSED_METRICS = ("RE", "RB", "AE", "SE", "SLE")        # List of unused metrics
    dict_results = {}
    for key, value in RegressionMetric.SUPPORT.items():
        if (key not in UNUSED_METRICS) and (value["type"] in ("min", "max")):
            dict_results[key] = value["type"]
    return dict_results


def get_all_classification_metrics():
    """
    Gets a dictionary of all supported classification metrics.

    This function returns a dictionary where keys are metric names and values are their optimization types ("min" or "max").

    Returns:
        dict: A dictionary containing all supported classification metrics.
    """
    dict_results = {}
    for key, value in ClassificationMetric.SUPPORT.items():
        if value["type"] in ("min", "max"):
            dict_results[key] = value["type"]   # Add supported metrics and their optimization types
    return dict_results


def _permetrics_scorer(estimator, X, y, *, task, method, sign):
    if task == "regression":
        value = RegressionMetric(y, estimator.predict(X)).get_metric_by_name(method)[method]
    else:
        if method in SCORE_METRICS and hasattr(estimator, "_predict_scores"):
            prediction = estimator._predict_scores(X)
        elif method in (SCORE_METRICS | PROBABILITY_METRICS):
            prediction = estimator.predict_proba(X)
        else:
            prediction = estimator.predict(X)
        value = classification_metric(y, prediction, method, getattr(estimator, "classes_", None))
    return sign * float(np.mean(value))


def get_metric_sklearn(task="classification", metric_names=None):
    """Build scikit-learn scorers for the selected PerMetrics names."""
    classification = task == "classification"
    metrics = get_all_classification_metrics() if classification else get_all_regression_metrics()
    if metric_names is None:
        metric_names = ("AS", "F1S") if classification else ("MSE", "MAE")
    return {
        name: partial(_permetrics_scorer, task=task, method=name.upper(), sign=-1 if metrics[name.upper()] == "min" else 1)
        for name in metric_names if name.upper() in metrics
    }
