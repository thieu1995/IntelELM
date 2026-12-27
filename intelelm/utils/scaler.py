#!/usr/bin/env python
# Created by "Thieu" at 12:36, 17/09/2023 ----------%                                                                               
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

import numpy as np
from scipy.stats import boxcox, yeojohnson
from scipy.special import inv_boxcox
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler
from sklearn.utils.validation import check_is_fitted


class TimeSeriesDifferencer:

    def __init__(self, interval=1):
        if interval < 1:
            raise ValueError("Interval for differencing must be at least 1.")
        self.interval = interval
        self.original_data = None

    def difference(self, X):
        self.original_data = np.array(X, copy=True)
        return self.original_data[self.interval:] - self.original_data[:-self.interval]

    def inverse_difference(self, diff_data):
        if self.original_data is None:
            raise ValueError("Original data is required for inversion.")
        diff_data = np.asarray(diff_data)
        if diff_data.shape != self.original_data[self.interval:].shape:
            raise ValueError("diff_data must have the same shape as the differenced data.")
        return diff_data + self.original_data[:-self.interval]


class FeatureEngineering:
    def __init__(self):
        """
        Initialize the FeatureEngineering class
        """
        # Check if the threshold is a valid number
        pass

    def create_threshold_binary_features(self, X, threshold):
        """
        Perform feature engineering to add binary indicator columns for values below the threshold.
        Add each new column right after the corresponding original column.

        Args:
        X (numpy.ndarray): The input 2D matrix of shape (n_samples, n_features).
        threshold (float): The threshold value for identifying low values.

        Returns:
        numpy.ndarray: The updated 2D matrix with binary indicator columns.
        """
        # Check if X is a NumPy array
        if not isinstance(X, np.ndarray):
            raise ValueError("Input X should be a NumPy array.")
        # Check if the threshold is a valid number
        if not (isinstance(threshold, int) or isinstance(threshold, float)):
            raise ValueError("Threshold should be a numeric value.")

        # Create a new matrix to hold the original and new columns
        X_new = np.zeros((X.shape[0], X.shape[1] * 2))
        # Iterate over each column in X
        for idx in range(X.shape[1]):
            feature_values = X[:, idx]
            # Create a binary indicator column for values below the threshold
            indicator_column = (feature_values < threshold).astype(int)
            # Add the original column and indicator column to the new matrix
            X_new[:, idx * 2] = feature_values
            X_new[:, idx * 2 + 1] = indicator_column
        return X_new


class Log1pScaler(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        # LogETransformer doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the natural logarithm to each element of the input data
        return np.log1p(X)

    def inverse_transform(self, X):
        # Apply the exponential function to reverse the logarithmic transformation
        return np.expm1(X)


class LogeScaler(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        # LogETransformer doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the natural logarithm (base e) to each element of the input data
        return np.log(X)

    def inverse_transform(self, X):
        # Apply the exponential function to reverse the logarithmic transformation
        return np.exp(X)


class SqrtScaler(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        # SqrtScaler doesn't require fitting, so we simply return self.
        return self

    def transform(self, X):
        # Apply the square root transformation to each element of the input data
        return np.sqrt(X)

    def inverse_transform(self, X):
        # Apply the square of each element to reverse the square root transformation
        return X ** 2


class BoxCoxScaler(BaseEstimator, TransformerMixin):

    def __init__(self, lmbda=None):
        self.lmbda = lmbda

    def fit(self, X, y=None):
        self.lmbda_ = boxcox(np.asarray(X).ravel())[1] if self.lmbda is None else self.lmbda
        return self

    def transform(self, X):
        # Apply the Box-Cox transformation to the data
        X = np.asarray(X)
        return boxcox(X.ravel(), lmbda=getattr(self, "lmbda_", self.lmbda)).reshape(X.shape)

    def inverse_transform(self, X):
        # Inverse transform using the original lambda parameter
        return inv_boxcox(X, getattr(self, "lmbda_", self.lmbda))


class YeoJohnsonScaler(BaseEstimator, TransformerMixin):

    def __init__(self, lmbda=None):
        self.lmbda = lmbda

    def fit(self, X, y=None):
        self.lmbda_ = yeojohnson(np.asarray(X).ravel())[1] if self.lmbda is None else self.lmbda
        return self

    def transform(self, X):
        # Apply the Yeo-Johnson transformation to the data
        return yeojohnson(np.asarray(X), lmbda=getattr(self, "lmbda_", self.lmbda))

    def inverse_transform(self, X):
        X = np.asarray(X, dtype=float)
        lmbda = getattr(self, "lmbda_", self.lmbda)
        positive = X >= 0
        result = np.empty_like(X)
        result[positive] = inv_boxcox(X[positive], lmbda) - 1
        result[~positive] = 1 - inv_boxcox(-X[~positive], 2 - lmbda)
        return result


class SinhArcSinhScaler(BaseEstimator, TransformerMixin):
    # https://stats.stackexchange.com/questions/43482/transformation-to-increase-kurtosis-and-skewness-of-normal-r-v
    def __init__(self, epsilon=0.1, delta=1.0):
        self.epsilon = epsilon
        self.delta = delta

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.sinh(self.delta * np.arcsinh(X) - self.epsilon)

    def inverse_transform(self, X):
        return np.sinh((np.arcsinh(X) + self.epsilon) / self.delta)


class DataTransformer(TransformerMixin, BaseEstimator):
    """
    Applies a sequence of scaling transformations to data.

    This transformer enables applying multiple scaling techniques sequentially.
    It supports a variety of scaling methods, including standardization, normalization,
    logarithmic transformations, and more.

    Args:
        scaling_methods (str, tuple, list, or np.ndarray): The names of scaling methods to apply.
        list_dict_paras (list of dict, optional): A list of dictionaries containing parameters for each scaling method.

    Attributes:
        scalers (list): A list of scaler instances.
    """

    SUPPORTED_SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "max-abs": MaxAbsScaler,
                         "log1p": Log1pScaler, "loge": LogeScaler, "sqrt": SqrtScaler,
                         "sinh-arc-sinh": SinhArcSinhScaler, "robust": RobustScaler,
                         "box-cox": BoxCoxScaler, "yeo-johnson": YeoJohnsonScaler}

    def __init__(self, scaling_methods=('standard', ), list_dict_paras=None):
        self.scaling_methods = scaling_methods
        self.list_dict_paras = list_dict_paras

    def __sklearn_is_fitted__(self):
        return hasattr(self, "scalers")

    def _get_scaler(self, technique, paras):
        if technique in self.SUPPORTED_SCALERS:
            if type(paras) is not dict:
                paras = {}
            return self.SUPPORTED_SCALERS[technique](**paras)
        else:
            raise ValueError(f"Unknown scaling technique {technique!r}. Supported techniques are {list(self.SUPPORTED_SCALERS)}.")

    def fit(self, X, y=None):
        methods = (self.scaling_methods,) if isinstance(self.scaling_methods, str) else self.scaling_methods
        if not isinstance(methods, (tuple, list, np.ndarray)):
            raise TypeError("scaling_methods must be a scaler name or a sequence of names.")
        params = self.list_dict_paras
        if params is None:
            params = [{}] * len(methods)
        elif isinstance(params, dict) and len(methods) == 1:
            params = [params]
        if not isinstance(params, (tuple, list, np.ndarray)) or len(params) != len(methods):
            raise ValueError("Provide one parameter dictionary per scaling method.")
        scalers = [self._get_scaler(method, kwargs) for method, kwargs in zip(methods, params)]
        for scaler in scalers:
            X = scaler.fit_transform(X)
        self.scalers = scalers
        return self

    def transform(self, X):
        check_is_fitted(self)
        for scaler in self.scalers:
            X = scaler.transform(X)
        return X

    def inverse_transform(self, X):
        check_is_fitted(self)
        for scaler in reversed(self.scalers):
            X = scaler.inverse_transform(X)
        return X
