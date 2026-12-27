#!/usr/bin/env python
# Created by "Thieu" at 9:23 PM, 08/10/2024 --------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%
import numbers
import pickle
from copy import copy, deepcopy
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.base import BaseEstimator, is_classifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted
try:
    from sklearn.utils.validation import validate_data
except ImportError:  # scikit-learn 1.2–1.5
    def validate_data(estimator, *args, **kwargs):
        return estimator._validate_data(*args, **kwargs)

from permetrics import RegressionMetric
from mealpy import get_optimizer_by_class, Optimizer, get_all_optimizers, FloatVar
from intelelm.utils import activation, validator
from intelelm.utils.encoder import ObjectiveScaler
from intelelm.utils.evaluator import (
    PROBABILITY_METRICS, SCORE_METRICS, classification_metric, get_all_regression_metrics,
    get_all_classification_metrics,
)


class MultiLayerELM:
    """
    Initializes the Multi-Layer ELM model.

    Parameters
    ----------
    layer_sizes : list of int
        List of integers, where each integer represents the number of neurons in the respective hidden layers.
    act_name : str, optional
        Activation function to be used in the hidden layers ("relu", "leaky_relu", "celu", "prelu", "gelu",
        "elu", "selu", "rrelu", "tanh", "hard_tanh", "sigmoid", "hard_sigmoid", "log_sigmoid", "silu",
        "swish", "hard_swish", "soft_plus", "mish", "soft_sign", "tanh_shrink", "soft_shrink",
        "hard_shrink", "softmin", "softmax", "log_softmax"). Default is 'relu'.
    seed : int, optional
        Seed for random number generator. Default is None.
    """
    def __init__(self, layer_sizes=(10, ), act_name='relu', seed=None):
        """
        Initializes the Multi-Layer ELM model.

        Parameters:
        - layer_sizes: List of integers, where each integer represents the number of neurons in the respective hidden layers. Default is (10, )
        - act_name: Activation function to be used in the hidden layers. Default is 'relu'.
        """
        if isinstance(layer_sizes, numbers.Integral):
            layer_sizes = (layer_sizes,)
        if (
            not isinstance(layer_sizes, (list, tuple, np.ndarray))
            or np.ndim(layer_sizes) != 1
            or len(layer_sizes) == 0
            or any(not isinstance(size, numbers.Integral) or isinstance(size, bool) or size <= 0 for size in layer_sizes)
        ):
            raise ValueError("layer_sizes must contain one or more positive integers.")
        if act_name not in activation.SUPPORTED_ACTIVATIONS:
            raise ValueError(f"Unknown activation function: {act_name!r}.")
        self.layer_sizes = tuple(layer_sizes)
        self.act_name = act_name
        self.act_func = getattr(activation, act_name)
        self.seed = seed
        self._reset_generator()
        self.weights = []
        self.biases = []
        self.beta = None
        self.input_size, self.obj_scaler = None, None

    def _reset_generator(self):
        self.generator = np.random.default_rng(self.seed)
        if self.act_name == "rrelu":
            self.activation_slopes = self.generator.uniform(1 / 8, 1 / 3, size=len(self.layer_sizes))

    def _activate(self, X, layer):
        if self.act_name == "rrelu" and hasattr(self, "activation_slopes"):
            return self.act_func(X, slope=self.activation_slopes[layer])
        return self.act_func(X)

    def _initialize_weights(self, input_size):
        self.weights = []
        self.biases = []
        for size in self.layer_sizes:
            weight = self.generator.standard_normal(size=(input_size, size))
            bias = self.generator.standard_normal(size)
            self.weights.append(weight)
            self.biases.append(bias)
            input_size = size

    def _forward(self, X):
        for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            X = self._activate(X @ weight + bias, i)
        return X

    def fit(self, X, y):
        """Fit the model to data matrix X and target(s) y.

        Parameters
        ----------
        X : ndarray or sparse matrix of shape (n_samples, n_features)
            The input data.

        y : ndarray of shape (n_samples,) or (n_samples, n_outputs)
            The target values (class labels in classification, real numbers in regression).

        Returns
        -------
        self : object
            Returns a trained ELM model.
        """

        if hasattr(self, "seed"):
            self._reset_generator()
        self.input_size = X.shape[1]
        self._initialize_weights(input_size=self.input_size)
        # Forward pass to compute hidden layer output
        H = self._forward(X)
        # Compute output weights (beta) using Moore-Penrose pseudoinverse
        self.beta = np.dot(np.linalg.pinv(H), y)
        return self

    def predict(self, X):
        """Predict using the Extreme Learning Machine model.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The input data.

        Returns
        -------
        y : ndarray of shape (n_samples, n_outputs)
            The predicted values.
        """
        H = self._forward(X)
        return np.dot(H, self.beta)

    def encode(self):
        """
        Encode the current weights and biases into a 1-D vector (solution vector).

        Returns:
        - A 1-D numpy array containing all the weights and biases of the network.
        """
        return np.concatenate([array.ravel() for layer in zip(self.weights, self.biases) for array in layer])

    def decode(self, solution_vector, X, y):
        """
        Decode a 1-D solution vector into the weights and biases of the network.

        Parameters:
        - solution_vector: 1-D numpy array containing the flattened weights and biases.
        """
        solution_vector = np.asarray(solution_vector)
        if solution_vector.shape != (self.get_ndim(),):
            raise ValueError(f"solution_vector must contain {self.get_ndim()} parameters.")
        start = 0
        input_size = self.input_size
        self.weights = []
        self.biases = []

        # Decode weights and biases for each layer
        for i, size in enumerate(self.layer_sizes):
            weight_size = input_size * size
            bias_size = size

            # Extract the weights and reshape them to the correct matrix shape
            weight = solution_vector[start:start + weight_size].reshape((input_size, size))
            self.weights.append(weight)
            start += weight_size

            # Extract the biases
            bias = solution_vector[start:start + bias_size]
            self.biases.append(bias)
            start += bias_size

            input_size = size

        # Update beta
        H = self._forward(X)
        self.beta = np.dot(np.linalg.pinv(H), y)

    def get_ndim(self):
        """
        Get the total number of dimensions (weights + biases) in the network.

        Returns:
        - An integer representing the total number of parameters (weights + biases).
        """
        total_params = 0
        input_size = self.input_size
        for i, size in enumerate(self.layer_sizes):
            total_params += input_size * size  # Add weights
            total_params += size  # Add biases
            input_size = size
        return total_params

    def get_weights(self):
        return {
            "w": self.weights,
            "b": self.biases,
            "beta": self.beta
        }


class BaseElm(BaseEstimator):
    """
    Base class for Extreme Learning Machine classifiers and regressors.

    Attributes
    ----------
    layer_sizes : list
        List containing the sizes of each layer in the network.

    act_name : str
        The name of the activation function to be used.

    network : object
        The ELM network object.

    loss_train : list
        List of loss values recorded during training.

    n_labels : int
        Number of labels in the dataset.
    """

    SUPPORTED_CLS_METRICS = get_all_classification_metrics()
    SUPPORTED_REG_METRICS = get_all_regression_metrics()
    CLS_OBJ_LOSSES = ("CEL", "HGL", "KLDL", "BSL")
    network = loss_train = n_labels = input_size = None

    def __init__(self, layer_sizes=(10, ), act_name='relu'):
        super().__init__()
        self.layer_sizes = layer_sizes
        self.act_name = act_name

    @staticmethod
    def _check_method(method=None, list_supported_methods=None):
        if type(method) is str:
            return validator.check_str("method", method, list_supported_methods)
        else:
            raise ValueError(f"method should be a string and belongs to {list_supported_methods}")

    def get_weights(self):
        """
        Retrieves the current weights of the neural network.

        Returns
        -------
        dict
            Learned parameters of the network.
        """
        check_is_fitted(self)
        return self.network.get_weights()

    def __sklearn_is_fitted__(self):
        return self.network is not None and self.network.beta is not None

    def __setstate__(self, state):
        super().__setstate__(state)
        if self.__sklearn_is_fitted__():
            if "n_features_in_" not in state:
                self.n_features_in_ = self.network.input_size
            if is_classifier(self) and "classes_" not in state:
                self.classes_ = self.network.obj_scaler.ohe_scaler.categories_[0]

    def _make_network(self):
        return MultiLayerELM(layer_sizes=self.layer_sizes, act_name=self.act_name, seed=self.seed)

    def create_network(self, X, y):
        """
        Parameters
        ----------
        X : ndarray
            Input data used to train the network.
        y : ndarray
            Target values corresponding to the input data X.

        Returns
        -------
        network : MultiLayerELM
            Network with the target encoder for this estimator.
        """
        network = self._make_network()
        network.input_size = X.shape[1]
        self.input_size = network.input_size
        if is_classifier(self):
            check_classification_targets(y)
            encoder = OneHotEncoder(sparse_output=False).fit(np.asarray(y).reshape(-1, 1))
            self.classes_ = encoder.categories_[0]
            self.n_labels = len(self.classes_)
            network.obj_scaler = ObjectiveScaler(obj_name="softmax", ohe_scaler=encoder)
        else:
            network.obj_scaler = ObjectiveScaler(obj_name="self")
        return network

    def _validate_training_data(self, X, y):
        regression = not is_classifier(self)
        return validate_data(self, X, y, dtype="numeric", accept_sparse="csr", multi_output=regression, y_numeric=regression)

    def fit(self, X, y):
        """
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.

        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Target values.
        """
        X, y = self._validate_training_data(X, y)
        network = self.create_network(X, y)
        self.network = network.fit(X, network.obj_scaler.transform(y))
        return self

    def _predict_scores(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, dtype="numeric", accept_sparse="csr", reset=False)
        return self.network.predict(X)

    def _predict_proba(self, X):
        return activation.softmax(self._predict_scores(X))

    def predict(self, X, return_prob=False):
        """
        Inherit the predict function from BaseElm class, with 1 more parameter `return_prob`.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, n_features)
            The input data.

        return_prob : bool, default=False
            It is used for classification problem:

            - If True, the returned results are the probability for each sample
            - If False, the returned results are the predicted labels
        """
        pred = self._predict_scores(X)
        if return_prob and is_classifier(self):
            return activation.softmax(pred)
        return self.network.obj_scaler.inverse_transform(pred)

    def __evaluate_reg(self, y_true, y_pred, list_metrics=("MSE", "MAE")):
        """
        Parameters
        ----------
        y_true : array-like
            Ground truth (correct) target values.
        y_pred : array-like
            Estimated target values.
        list_metrics : tuple/list of str, optional
            List of metric names to evaluate. Default is ("MSE", "MAE").
        """
        rm = RegressionMetric(y_true=y_true, y_pred=y_pred)
        return rm.get_metrics_by_list_names(list_metrics)

    def __evaluate_cls(self, y_true, y_pred, list_metrics=("AS", "RS")):
        """
        Parameters
        ----------
        y_true : array-like of shape (n_samples,)
            True class labels.
        y_pred : array-like of shape (n_samples,)
            Predicted class labels by the classifier.
        list_metrics : tuple/list of str, optional
            List of metric names to evaluate, by default ("AS", "RS").
        """
        return {method: classification_metric(y_true, y_pred, method) for method in list_metrics}

    def __score_reg(self, X, y, method="RMSE"):
        """
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples used for prediction.

        y : array-like of shape (n_samples,)
            The true target values.

        method : str, optional, default="RMSE"
            The regression metric to be used for scoring. Must be one of the supported metrics in SUPPORTED_REG_METRICS.

        Returns
        -------
        float
            The calculated regression metric based on the method provided.

        """
        method = self._check_method(method, list(self.SUPPORTED_REG_METRICS.keys()))
        y_pred = self.predict(X)
        return RegressionMetric(y, y_pred).get_metric_by_name(method)[method]

    def __scores_reg(self, X, y, list_methods=("MSE", "MAE")):
        """
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input data.

        y : array-like of shape (n_samples,)
            True values for X.

        list_methods : tuple of str, optional
            List of evaluation metrics to be used. Default is ("MSE", "MAE").
        """
        y_pred = self.predict(X)
        return self.__evaluate_reg(y_true=y, y_pred=y_pred, list_metrics=list_methods)

    def __score_cls(self, X, y, method="AS"):
        """
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples to score.

        y : array-like of shape (n_samples,)
            True labels for X.

        method : str, default="AS"
            Scoring method to use. Supported methods are determined by the keys in self.SUPPORTED_CLS_METRICS.

        Returns
        -------
        float
            Computed score based on the specified method.
        """
        method = self._check_method(method, list(self.SUPPORTED_CLS_METRICS.keys()))
        return self._classification_scores(X, y, (method,))[method]

    def __scores_cls(self, X, y, list_methods=("AS", "RS")):
        """
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix for the samples for which predictions are to be made.

        y : array-like of shape (n_samples,)
            True labels for the samples.

        list_methods : tuple of str, optional
            List of method names to evaluate. Possible values include 'AS', 'RS', etc. Default is ('AS', 'RS').

        Returns
        -------
        dict
            A dictionary with the performance metrics from the selected methods listed in `list_methods`.
        """
        methods = [method for method in list_methods if method in self.SUPPORTED_CLS_METRICS]
        return self._classification_scores(X, y, methods)

    def _classification_scores(self, X, y, methods):
        scores = self._predict_scores(X)
        return {method: self._classification_metric(y, scores, method) for method in methods}

    def _classification_metric(self, y, scores, method):
        scaler = self.network.obj_scaler
        if method in PROBABILITY_METRICS:
            prediction = activation.softmax(scores)
        elif method in SCORE_METRICS:
            prediction = scores
        else:
            prediction = scaler.inverse_transform(scores)
        return classification_metric(y, prediction, method, scaler.ohe_scaler.categories_[0])

    def evaluate(self, y_true, y_pred, list_metrics=None):
        """Return the list of performance metrics of the prediction.

        Parameters
        ----------
        y_true : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True values for `X`.

        y_pred : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Predicted values for `X`.

        list_metrics : list
            You can get metrics from Permetrics library: https://github.com/thieu1995/permetrics

        Returns
        -------
        results : dict
            The results of the list metrics
        """
        pass

    def score(self, X, y, method=None):
        """Return the metric of the prediction.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples. For some estimators this may be a precomputed kernel matrix or a list of generic objects instead with shape
            ``(n_samples, n_samples_fitted)``, where ``n_samples_fitted`` is the number of samples used in the fitting for the estimator.

        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True values for `X`.

        method : str, default="RMSE"
            You can get metrics from Permetrics library: https://github.com/thieu1995/permetrics

        Returns
        -------
        result : float
            The result of selected metric
        """
        pass

    def scores(self, X, y, list_methods=None):
        """Return the list of metrics of the prediction.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples. For some estimators this may be a precomputed kernel matrix or a list of generic objects instead with shape
            ``(n_samples, n_samples_fitted)``, where ``n_samples_fitted`` is the number of samples used in the fitting for the estimator.

        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True values for `X`.

        list_methods : list, default=("MSE", "MAE")
            You can get metrics from Permetrics library: https://github.com/thieu1995/permetrics

        Returns
        -------
        results : dict
            The results of the list metrics
        """
        pass

    def save_loss_train(self, save_path="history", filename="loss.csv"):
        """
        Save the loss (convergence) during the training process to csv file.

        Parameters
        ----------
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".csv" extension
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if self.loss_train is None:
            print(f"{self.__class__.__name__} model doesn't have training loss!")
        else:
            data = {"epoch": list(range(1, len(self.loss_train) + 1)), "loss": self.loss_train}
            pd.DataFrame(data).to_csv(f"{save_path}/{filename}", index=False)

    def save_metrics(self, y_true, y_pred, list_metrics=("RMSE", "MAE"), save_path="history", filename="metrics.csv"):
        """
        Save evaluation metrics to csv file

        Parameters
        ----------
        y_true : ground truth data
        y_pred : predicted output
        list_metrics : list of evaluation metrics
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".csv" extension
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        results = self.evaluate(y_true, y_pred, list_metrics)
        df = pd.DataFrame.from_dict(results, orient='index').T
        df.to_csv(f"{save_path}/{filename}", index=False)

    def save_y_predicted(self, X, y_true, save_path="history", filename="y_predicted.csv"):
        """
        Save the predicted results to csv file

        Parameters
        ----------
        X : The features data, nd.ndarray
        y_true : The ground truth data
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".csv" extension
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        y_pred = np.asarray(self.predict(X))
        y_true = np.asarray(y_true)
        if y_true.shape[0] != len(y_pred):
            raise ValueError("y_true must have the same number of samples as the predictions.")
        y_true = y_true.reshape(len(y_pred), -1)
        y_pred = y_pred.reshape(len(y_pred), -1)
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true must have the same number of outputs as the predictions.")
        data = {}
        for i in range(y_pred.shape[1]):
            suffix = "" if y_pred.shape[1] == 1 else f"_{i}"
            data[f"y_true{suffix}"] = y_true[:, i]
            data[f"y_pred{suffix}"] = y_pred[:, i]
        pd.DataFrame(data).to_csv(Path(save_path) / filename, index=False)

    def save_model(self, save_path="history", filename="model.pkl"):
        """
        Save model to pickle file

        Parameters
        ----------
        save_path : saved path (relative path, consider from current executed script path)
        filename : name of the file, needs to have ".pkl" extension
        """
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if filename[-4:] != ".pkl":
            filename += ".pkl"
        with (Path(save_path) / filename).open("wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load_model(load_path="history", filename="model.pkl"):
        """
        Parameters
        ----------
        load_path : str, optional
            Directory path where the model file is located. Defaults to "history".
        filename : str
            Name of the file to be loaded. If the filename doesn't end with ".pkl", the extension is automatically added.

        Returns
        -------
        object
            The model loaded from the specified pickle file.
        """
        if filename[-4:] != ".pkl":
            filename += ".pkl"
        with (Path(load_path) / filename).open("rb") as file:
            return pickle.load(file)


class BaseMhaElm(BaseElm):
    """
    BaseMhaElm Class
    ================
    An optimization-based extension of the `BaseElm` class, designed for flexible optimization and parameter tuning
    of networks utilizing various optimizers from the Mealpy library. It supports different activation functions,
    objectives, and optimization strategies.

    Attributes
    ----------
    SUPPORTED_OPTIMIZERS : list
        List of supported optimizers, obtained from the Mealpy library.

    SUPPORTED_CLS_OBJECTIVES : dict
        Dictionary of supported classification objectives.

    SUPPORTED_REG_OBJECTIVES : dict
        Dictionary of supported regression objectives.

    obj_name : str
        Name of the objective function used for optimization.

    optim : str or Optimizer
        Name or instance of the optimizer used for optimization.

    optim_params : dict
        Parameters for configuring the optimizer.

    verbose : bool
        Whether to display optimization logs.

    seed : int
        Seed for random number generation.

    lb : list, tuple, np.ndarray, int, or float
        Lower bounds for optimization variables.

    ub : list, tuple, np.ndarray, int, or float
        Upper bounds for optimization variables.

    mode : str
        Mealpy evaluation mode, such as 'single', 'swarm', 'thread', or 'process'.

    n_workers : int
        Number of workers for parallel optimization.

    termination : object
        Termination criteria for the optimization process.
    """

    SUPPORTED_OPTIMIZERS = list(get_all_optimizers(verbose=False).keys())
    SUPPORTED_CLS_OBJECTIVES = get_all_classification_metrics()
    SUPPORTED_REG_OBJECTIVES = get_all_regression_metrics()

    def __init__(self, layer_sizes=(10, ), act_name="elu",
                 obj_name=None, optim="BaseGA", optim_params=None, seed=None, verbose=True,
                 lb=None, ub=None, mode='single', n_workers=None, termination=None):
        super().__init__(layer_sizes=layer_sizes, act_name=act_name)
        self.obj_name = obj_name
        self.optim = optim
        self.optim_params = optim_params
        self.verbose = verbose
        self.seed = seed
        self.lb = lb
        self.ub = ub
        self.mode = mode
        self.n_workers = n_workers
        self.termination = termination
    obj_weights = None

    def get_name(self):
        name = self.optim if isinstance(self.optim, str) else self.optim.name
        return f"{(self.optim_params or {}).get('name', name)}-ELM"

    def set_params(self, **params):
        optimizer_params = {}
        for key in list(params):
            prefix, _, name = key.partition("__")
            if name and prefix in ("optim_params", "optim_paras"):
                optimizer_params[name] = params.pop(key)
        super().set_params(**params)
        if optimizer_params:
            self.optim_params = {**(self.optim_params or {}), **optimizer_params}
        return self

    def set_optimizer(self, optim):
        self.optim = optim

    def set_optim_paras(self, optim_params):
        self.optim_params = optim_params

    def set_optimizer_object(self, optim=None, optim_params=None):
        """
        Validates the real optimizer based on the provided `optim` and `optim_pras`.

        Parameters
        ----------
        optim : str or Optimizer
            The optimizer name or instance to be set.
        optim_params : dict, optional
            Parameters to configure the optimizer.

        Returns
        -------
        Optimizer
            An instance of the selected optimizer.

        Raises
        ------
        TypeError
            If the provided optimizer is neither a string nor an instance of Optimizer.
        """
        params = dict(optim_params or {})
        if isinstance(optim, str):
            opt_class = get_optimizer_by_class(optim)
            if optim_params is None:
                params = {"epoch": 300, "pop_size": 30}
            return opt_class(**params)
        if isinstance(optim, Optimizer):
            optimizer = deepcopy(optim)
            name = params.pop("name", optimizer.name)
            if params:
                optimizer.set_parameters(params)
            optimizer.name = name
            return optimizer
        raise TypeError("optim must be a Mealpy optimizer name or instance.")

    def set_seed(self, seed):
        """
        Parameters
        ----------
        seed : int
            The seed value to initialize the random number generator.
        """
        self.seed = seed

    def objective_function(self, solution=None):
        """
        Evaluates the fitness function for classification metrics based on the provided solution.

        Parameters
        ----------
        solution : np.ndarray, default=None
            The proposed solution to evaluate.

        Returns
        -------
        result : float
            The fitness value, representing the loss for the current solution.
        """
        pass

    def _trial_predictions(self, solution):
        # A candidate owns its weights and beta even when Mealpy evaluates it in a worker thread.
        network = copy(self.network)
        network.decode(solution, self.X_temp, self.y_temp)
        return network.predict(self.X_temp)

    @staticmethod
    def set_lb_ub(lb=None, ub=None, n_dims=None):
        """
        Validates and sets the lower and upper bounds for optimization.

        Parameters
        ----------
        lb : list, tuple, np.ndarray, int, or float, optional
            The lower bounds for weights and biases in network.
        ub : list, tuple, np.ndarray, int, or float, optional
            The upper bounds for weights and biases in network.
        n_dims : int
            The number of dimensions.

        Returns
        -------
        tuple
            A tuple containing validated lower and upper bounds.

        Raises
        ------
        ValueError
            If the bounds are not valid.
        """
        def expand(bound, default, name):
            bound = np.asarray(default if bound is None else bound, dtype=float).ravel()
            if bound.size == 1:
                bound = np.full(n_dims, bound[0])
            if bound.size != n_dims or not np.isfinite(bound).all():
                raise ValueError(f"{name} must contain 1 or {n_dims} finite values.")
            return bound

        lower = expand(lb, -10.0, "lb")
        upper = expand(ub, 10.0, "ub")
        if np.any(lower > upper):
            raise ValueError("Each lower bound must be less than or equal to its upper bound.")
        return lower, upper

    def fit(self, X, y):
        """
        Parameters
        ----------
        X : The features data, np.ndarray
        y : The ground truth data
        """
        objectives = self.SUPPORTED_CLS_OBJECTIVES if is_classifier(self) else self.SUPPORTED_REG_OBJECTIVES
        if self.obj_name not in objectives:
            raise ValueError(f"Unsupported objective for {type(self).__name__}: {self.obj_name!r}.")

        X, y = self._validate_training_data(X, y)
        self.network = self.create_network(X, y)
        self.X_temp, self.y_temp = X, self.network.obj_scaler.transform(y)
        problem_size = self.network.get_ndim()
        lb, ub = self.set_lb_ub(self.lb, self.ub, problem_size)
        log_to = "console" if self.verbose else "None"
        problem = {
            "obj_func": self.objective_function,
            "bounds": FloatVar(lb=lb, ub=ub),
            "minmax": objectives[self.obj_name],
            "log_to": log_to,
            "obj_weights": self._objective_weights()
        }
        optimizer = self.set_optimizer_object(self.optim, self.optim_params)
        seed = int(self.seed) if isinstance(self.seed, numbers.Integral) else self.seed
        g_best = optimizer.solve(problem, mode=self.mode, n_workers=self.n_workers, termination=self.termination, seed=seed)
        self.solution, self.best_fit = g_best.solution, g_best.target.fitness
        self.network.decode(self.solution, self.X_temp, self.y_temp)
        self.optimizer = optimizer
        self.loss_train = np.array(self.optimizer.history.list_global_best_fit)
        return self

    def _objective_weights(self):
        return None
