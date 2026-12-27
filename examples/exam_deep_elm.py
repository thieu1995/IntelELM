"""Classify Iris with two trained autoencoder layers."""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from intelelm import DeepElmClassifier


def main():
    iris = load_iris()
    labels = iris.target_names[iris.target]
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, labels, test_size=0.25, random_state=42, stratify=labels,
    )
    model = make_pipeline(StandardScaler(), DeepElmClassifier(layer_sizes=(24, 12), seed=42))
    model.fit(X_train, y_train)
    print(f"Test accuracy = {model.score(X_test, y_test):.3f}")


if __name__ == "__main__":
    main()
