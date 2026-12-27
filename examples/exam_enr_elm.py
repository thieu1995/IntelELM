"""Fit an approximated non-random ELM to a smooth regression target."""

import numpy as np
from sklearn.model_selection import train_test_split

from intelelm import EnrElmRegressor


def main():
    X = np.linspace(-2, 2, 150).reshape(-1, 1)
    y = 2 + np.sin(X[:, 0])
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model = EnrElmRegressor(n_neurons=8).fit(X_train, y_train)
    print(f"Test RMSE = {model.score(X_test, y_test):.3f}")


if __name__ == "__main__":
    main()
