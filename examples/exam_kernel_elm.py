"""Classify two interleaving moons using Kernel ELM."""

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from intelelm import KernelElmClassifier


def main():
    X, y = make_moons(n_samples=200, noise=0.15, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    model = KernelElmClassifier(kernel="rbf", gamma=1.5, alpha=0.01)
    model.fit(X_train, y_train)
    print(f"Test accuracy = {model.score(X_test, y_test):.3f}")


if __name__ == "__main__":
    main()
