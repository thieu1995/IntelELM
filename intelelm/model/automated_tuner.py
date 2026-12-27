#!/usr/bin/env python
# Created by "Thieu" at 18:32, 16/08/2024 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from sklearn.exceptions import NotFittedError
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from intelelm.model.mha_elm import MhaElmRegressor, MhaElmClassifier
from intelelm.utils.evaluator import get_metric_sklearn


class AutomatedMhaElmTuner:
    """
    Automated hyperparameter tuner for MhaElm models.

    Performs hyperparameter tuning for MhaElm models using either GridSearchCV or RandomizedSearchCV.
    Provides an interface for fitting and predicting using the best found model.

    Attributes:
        model_class (class): The MhaElm model class (MhaElmRegressor or MhaElmClassifier).
        param_grid (dict): The parameter grid for hyperparameter tuning.
        search_method (str): The optimization method ('gridsearch' or 'randomsearch').
        kwargs (dict): Additional keyword arguments for the search method.
        searcher (GridSearchCV or RandomizedSearchCV): The searcher
        best_estimator_ (sklearn.base.BaseEstimator): The best estimator found during tuning.
        best_params_ (dict): The best hyperparameters found during tuning.
    """

    def __init__(self, task="classification", param_dict=None, search_method="gridsearch", scoring=None, cv=3, seed=None, **kwargs):
        """
        Initializes the tuner

        Args:
            task (str): The task to be tuned (e.g., classification or regression).
            param_dict (dict): The parameter grid or distributions for hyperparameter tuning.
            search_method (str): The search method ('gridsearch' or 'randomsearch').
            seed (int, optional): Default ELM seed and random-search seed. A search
                `random_state` or a `seed` in the parameter grid can override them.
            **kwargs: Additional arguments for search, such as n_iter or n_jobs.
        """
        self.task = task
        if task not in ("classification", "regression"):
            raise ValueError(f"Invalid task type: {task}. Supported tasks are 'classification' and 'regression'.")
        self.model_class = MhaElmClassifier if task == "classification" else MhaElmRegressor
        self.param_dict = param_dict
        self.search_method = search_method.lower()
        self.scoring = scoring
        self.cv = cv
        self.seed = seed
        self.kwargs = kwargs
        self.searcher = None
        self.best_estimator_ = None
        self.best_params_ = None

    def _get_search_object(self):
        """
        Returns an instance of GridSearchCV or RandomizedSearchCV based on the chosen search method.

        Raises:
            ValueError: If an unsupported search method is specified or if a parameter grid is missing for RandomizedSearchCV.
        """
        if self.param_dict is None:
            raise ValueError("Provide param_dict with the parameters to search.")
        scoring = self.scoring
        if scoring is None:
            scoring = "accuracy" if self.task == "classification" else "r2"
        elif isinstance(scoring, str):
            scoring = get_metric_sklearn(task=self.task, metric_names=[scoring]).get(scoring, scoring)
        estimator = self.model_class(seed=self.seed)
        if self.search_method == "gridsearch":
            return GridSearchCV(estimator=estimator, param_grid=self.param_dict,
                                scoring=scoring, cv=self.cv, **self.kwargs)
        elif self.search_method == "randomsearch":
            kwargs = {"random_state": self.seed, **self.kwargs}
            return RandomizedSearchCV(estimator=estimator, param_distributions=self.param_dict,
                                      scoring=scoring, cv=self.cv, **kwargs)
        else:
            raise ValueError(f"Unsupported searching method: {self.search_method}")

    def fit(self, X, y):
        """
        Fits the tuner to the data and tunes the hyperparameters.

        Args:
            X (array-like): Training features.
            y (array-like): Training target values.

        Returns:
            self: Fitted tuner object.
        """
        self.searcher = self._get_search_object()
        self.searcher.fit(X, y)
        self.best_estimator_ = getattr(self.searcher, "best_estimator_", None)
        self.best_params_ = getattr(self.searcher, "best_params_", None)
        return self

    def predict(self, X):
        """
        Predicts using the best estimator found during tuning.

        Args:
            X (array-like): Data to predict.

        Returns:
            array-like: Predicted values.
        """
        if self.best_estimator_ is None:
            raise NotFittedError("Call fit with refit enabled before using the tuner to predict.")

        return self.best_estimator_.predict(X)
