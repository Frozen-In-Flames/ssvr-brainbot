"""Model definitions for SSVR BrainBot.

Regression and classification run in parallel on the same feature frame
and the same train/test split. Defaults match the article: linear
regression for regression, logistic regression for classification.
Neural network (MLP) and support vector machine (SVM) variants are
available for both, with their hyperparameters recorded here and in
every run log, since the article does not specify them.

Recorded defaults (open question 4 of the name sheet):
- MLP regressor/classifier: one hidden layer of 100 units, ReLU, Adam,
  max 1000 iterations, fixed random state from the run seed.
- SVR: RBF kernel, C 1.0, epsilon 0.1.
- SVC: RBF kernel, C 1.0.
- Logistic regression: max 1000 iterations.
- All models train on features standardized with StandardScaler, fitted
  on the training split only.
"""

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

REGRESSION_MODELS = ("linear", "mlp", "svm")
CLASSIFICATION_MODELS = ("logistic", "mlp", "svm")

MODEL_DEFAULTS = {
    "regression_mlp": {
        "hidden_layer_sizes": (100,),
        "activation": "relu",
        "solver": "adam",
        "max_iter": 1000,
    },
    "classification_mlp": {
        "hidden_layer_sizes": (100,),
        "activation": "relu",
        "solver": "adam",
        "max_iter": 1000,
    },
    "regression_svm": {"kernel": "rbf", "C": 1.0, "epsilon": 0.1},
    "classification_svm": {"kernel": "rbf", "C": 1.0},
    "logistic": {"max_iter": 1000},
}


def make_regression_model(kind, seed):
    """Build a regression estimator of the requested kind."""
    if kind == "linear":
        return make_pipeline(StandardScaler(), LinearRegression())
    if kind == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(random_state=seed, **MODEL_DEFAULTS["regression_mlp"]),
        )
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVR(**MODEL_DEFAULTS["regression_svm"]))
    raise ValueError(f"Unknown regression model: {kind}")


def make_classification_model(kind, seed):
    """Build a classification estimator of the requested kind."""
    if kind == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(**MODEL_DEFAULTS["logistic"]),
        )
    if kind == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(random_state=seed, **MODEL_DEFAULTS["classification_mlp"]),
        )
    if kind == "svm":
        return make_pipeline(
            StandardScaler(), SVC(**MODEL_DEFAULTS["classification_svm"])
        )
    raise ValueError(f"Unknown classification model: {kind}")
