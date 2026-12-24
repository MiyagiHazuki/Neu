"""Public scikit-learn estimators for Neu."""

__all__ = ["NeuClassifier", "NeuRegressor"]


def __getattr__(name: str):
    # Keep the PyTorch model and checkpoint utilities independent of sklearn.
    if name == "NeuClassifier":
        from .classifier import NeuClassifier

        return NeuClassifier
    if name == "NeuRegressor":
        from .regressor import NeuRegressor

        return NeuRegressor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
