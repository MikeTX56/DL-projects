import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def load_iris_splits(random_state=42):
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=random_state
    )

    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True) + 1e-8

    return {
        "X_train": (X_train - mu) / sd,
        "y_train": y_train,
        "X_val": (X_val - mu) / sd,
        "y_val": y_val,
        "X_test": (X_test - mu) / sd,
        "y_test": y_test,
        "mu": mu,
        "sd": sd,
        "target_names": iris.target_names,
    }
