#!/usr/bin/env python
# Created by "Thieu" at 10:42, 17/08/2024 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from numbers import Integral
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, cross_validate
from intelelm.model.mha_elm import MhaElmRegressor, MhaElmClassifier
from intelelm.utils.evaluator import get_metric_sklearn


class AutomatedMhaElmComparator:
    """
    AutomatedMhaElmComparator Class
    ===============================
    A utility class for comparing different `MhaElm` models based on optimizer configurations.
    It supports cross-validation and train-test split evaluation for both classification and regression tasks.

    Attributes
    ----------
    optim_dict : dict
        Dictionary containing optimizer names and their parameters.

    task : str
        Type of task, either 'classification' or 'regression'.

    layer_sizes : int, list, or tuple
        Number of nodes in each hidden layer.

    act_name : str
        Name of the activation function.

    obj_name : str
        Name of the objective function.

    verbose : bool
        Whether to print verbose output.

    seed : int
        Random seed for reproducibility.

    obj_weights : array-like, optional
        Weights for the objective function in regression tasks.

    lb : list, tuple, np.ndarray, int, or float
        Lower bounds for optimization variables.

    ub : list, tuple, np.ndarray, int, or float
        Upper bounds for optimization variables.

    mode : str
        Optimization mode, e.g., 'single' or 'swarm', 'thread, or 'process'.

    n_workers : int
        Number of workers for parallel optimization.

    termination : object
        Termination criteria for the optimization process.

    models : list
        List of `MhaElmClassifier` or `MhaElmRegressor` models.

    The latest result tables are available as ``result_cross_val_scores_`` and
    ``result_train_test_``.
    """

    def __init__(self, optim_dict=None, task="classification", layer_sizes=(10, ), act_name="elu",
                 obj_name=None, verbose=False, seed=None, obj_weights=None,
                 lb=None, ub=None, mode='single', n_workers=None, termination=None):
        self.optim_dict = self._set_optimizer_dict(optim_dict)
        self.layer_sizes = layer_sizes
        self.act_name = act_name
        self.obj_name = obj_name
        self.verbose = verbose
        self.obj_weights = obj_weights
        self.seed = seed
        self.lb = lb
        self.ub = ub
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
        self.task = task
        if task not in ("classification", "regression"):
            raise ValueError(f"Unknown comparison task: {task!r}.")
        if self.task == "classification":
            self.models = [MhaElmClassifier(layer_sizes=layer_sizes, act_name=act_name, obj_name=obj_name or "F1S",
                                            optim=optimizer, optim_params=params,
                                            verbose=verbose, seed=seed, lb=lb, ub=ub, mode=mode, n_workers=n_workers,
                                            termination=termination) for optimizer, params in self.optim_dict.items()]
        else:
            self.models = [MhaElmRegressor(layer_sizes=layer_sizes, act_name=act_name, obj_name=obj_name or "MSE",
                                           optim=optimizer, optim_params=params,
                                           verbose=verbose, seed=seed, obj_weights=obj_weights,
                                           lb=lb, ub=ub, mode=mode, n_workers=n_workers,
                                           termination=termination) for optimizer, params in self.optim_dict.items()]
        self.best_estimator_ = None
        self.best_params_ = None
        self.result_cross_val_scores_ = None
        self.result_train_test_ = None

    def _set_optimizer_dict(self, opt_dict):
        """Validates the optimizer dictionary."""
        if type(opt_dict) is not dict:
            raise TypeError(f"Support optim_dict hyper-parameter as dict only: {type(opt_dict)}")
        return opt_dict

    def _filter_metric_results(self, results, metric_names=None, return_train_score=False):
        """Filters and formats metric results."""
        list_metrics = []
        for idx, metric in enumerate(metric_names):
            list_metrics.append(f"test_{metric}")
            if return_train_score:
                list_metrics.append(f"train_{metric}")
        final_results = {}
        for idx, metric in enumerate(list_metrics):
            final_results[f"mean_{metric}"] = np.mean(results[metric])
            final_results[f"std_{metric}"] = np.std(results[metric])
        return final_results

    def _rename_metrics(self, results: dict, suffix="train"):
        """Renames metric keys with a specified suffix."""
        res = {}
        for metric_name, metric_value in results.items():
            res[f"{metric_name}_{suffix}"] = metric_value
        return res

    def _results_to_csv(self, to_csv=False, results=None, saved_file_path="history/results.csv"):
        """Saves results to a CSV file."""
        df = pd.DataFrame(results)
        if to_csv:
            path = Path(saved_file_path)
            if path.suffix.lower() != ".csv":
                path = Path(f"{path}.csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)
        return df

    def _trial_seeds(self, n_trials):
        if not isinstance(n_trials, Integral) or isinstance(n_trials, bool) or not 1 <= n_trials <= 2**32:
            raise ValueError("n_trials must be a positive integer no greater than 2**32.")
        return [int(seed) for seed in np.random.default_rng(self.seed).choice(2**32, n_trials, replace=False)]

    def _scoring(self, metrics):
        scoring = get_metric_sklearn(task=self.task, metric_names=metrics)
        if not scoring or (metrics is not None and set(metrics) != scoring.keys()):
            raise ValueError("Provide PerMetrics metric names supported by the comparison task.")
        return scoring

    def compare_cross_validate(self, X, y, metrics=None, cv=5, return_train_score=True, n_trials=10,
                               to_csv=True, saved_file_path="history/results_cross_validate.csv", **kwargs):
        """Performs cross-validation for model comparison.

        Compares different MhaElm models using cross-validation.

        Args:
            X (array-like): The feature matrix.
            y (array-like): The target vector.
            metrics (list, optional): A list of metric names. Defaults to None.
            cv (int, optional): The number of cross-validation folds. Defaults to 5.
            return_train_score (bool, optional): Whether to return train scores. Defaults to True.
            n_trials (int, optional): The number of trials. Defaults to 10.
            to_csv (bool, optional): Whether to save results to a CSV file. Defaults to True.
            saved_file_path (str, optional): The path to save the CSV file. Defaults to 'history/results_cross_validate.csv'.
            **kwargs: Additional keyword arguments for cross_validate.

        Returns:
            pandas.DataFrame: The comparison results.
        """
        list_seeds = self._trial_seeds(n_trials)
        scoring = self._scoring(metrics)
        results = []
        for model in self.models:
            for trial, seed in enumerate(list_seeds):
                model.set_seed(seed)
                res = cross_validate(model, X, y, scoring=scoring, cv=cv, return_train_score=return_train_score, **kwargs)
                final_res = self._filter_metric_results(res, list(scoring.keys()), return_train_score)
                temp = {"model_name": model.get_name(), "trial": trial, "seed": seed, **final_res}
                results.append(temp)
        self.result_cross_val_scores_ = self._results_to_csv(to_csv, results=results, saved_file_path=saved_file_path)
        return self.result_cross_val_scores_

    def compare_cross_val_score(self, X, y, metric=None, cv=5, n_trials=10, to_csv=True,
                                saved_file_path="history/results_cross_val_score.csv", **kwargs):
        """Performs cross-validation with a single metric.

        Compares different MhaElm models using cross-validation with a single metric.

        Args:
            X (array-like): The feature matrix.
            y (array-like): The target vector.
            metric (str, optional): The metric to evaluate. Defaults to None.
            cv (int, optional): The number of cross-validation folds. Defaults to 5.
            n_trials (int, optional): The number of trials. Defaults to 10.
            to_csv (bool, optional): Whether to save results to a CSV file. Defaults to True.
            saved_file_path (str, optional): The path to save the CSV file. Defaults to 'history/results_cross_val_score.csv'.
            **kwargs: Additional keyword arguments for cross_val_score.

        Returns:
            pandas.DataFrame: The comparison results.
        """
        list_seeds = self._trial_seeds(n_trials)
        metric = metric or ("AS" if self.task == "classification" else "MSE")
        scoring = self._scoring([metric])[metric]
        results = []
        for model in self.models:
            for trial, seed in enumerate(list_seeds):
                model.set_seed(seed)
                res = cross_val_score(model, X, y, scoring=scoring, cv=cv, **kwargs)
                final_res = {"model_name": model.get_name(), "trial": trial, "seed": seed,
                             f"mean_{metric}": np.mean(res), f"std_{metric}": np.std(res)}
                results.append(final_res)
        self.result_cross_val_scores_ = self._results_to_csv(to_csv, results=results, saved_file_path=saved_file_path)
        return self.result_cross_val_scores_

    def compare_train_test(self, X_train, y_train, X_test, y_test, metrics=None, n_trials=10,
                           to_csv=True, saved_file_path="history/results_train_test.csv"):
        """Compares models using train-test split.

        Compares different MhaElm models using train-test split evaluation.

        Args:
            X_train (array-like): The training feature matrix.
            y_train (array-like): The training target vector.
            X_test (array-like): The testing feature matrix.
            y_test (array-like): The testing target vector.
            metrics (list, optional): A list of metric names. Defaults to None.
            n_trials (int, optional): The number of trials. Defaults to 10.
            to_csv (bool, optional): Whether to save results to a CSV file. Defaults to True.
            saved_file_path (str, optional): The path to save the CSV file. Defaults to 'history/results_train_test.csv'.

        Returns:
            pandas.DataFrame: The comparison results.
        """
        list_seeds = self._trial_seeds(n_trials)
        metrics = tuple(name.upper() for name in self._scoring(metrics))
        results = []
        for model in self.models:
            for trial, seed in enumerate(list_seeds):
                model.set_seed(seed)
                model.fit(X_train, y_train)
                model_name = model.get_name()
                res1 = model.scores(X_train, y_train, list_methods=metrics)
                res2 = model.scores(X_test, y_test, list_methods=metrics)
                res1 = self._rename_metrics(res1, suffix="train")
                res2 = self._rename_metrics(res2, suffix="test")
                if self.verbose:
                    temp = {**res1, **res2}
                    print(f"{model_name} model is trained and evaluated with score: {temp}")
                results.append({"model": model_name, "trial": trial, "seed": seed, **res1, **res2})
        self.result_train_test_ = self._results_to_csv(to_csv, results=results, saved_file_path=saved_file_path)
        return self.result_train_test_
