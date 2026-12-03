"""Preprocessing, the four model families and the nested cross-validation.

Everything that learns from the data (imputation, scaling, encoding, feature selection and
the model) sits inside one scikit-learn ``Pipeline``. The pipeline is refitted on the
training folds only, so nothing about the held-out patients leaks into the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401  (enables HalvingGridSearchCV)
from sklearn.feature_selection import RFECV
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import HalvingGridSearchCV, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from .data import column_types

#: Fixed so every run gives the same splits and the same models.
SEED = 42

#: The two imputers tried for numeric attributes. The search keeps whichever scores better.
IMPUTERS = [SimpleImputer(strategy="median"), KNNImputer(n_neighbors=5)]

#: The four model families, each with its hyperparameter grid. Class weights are balanced
#: where the model supports it, so missing a progressor costs more than a false alarm.
ALGORITHMS = {
    "LogisticRegression": (
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        {"preprocess__PN__impute": IMPUTERS, "classifier__C": [0.1, 1, 10]},
    ),
    "RandomForest": (
        RandomForestClassifier(class_weight="balanced", random_state=SEED),
        {"preprocess__PN__impute": IMPUTERS, "classifier__max_depth": [3, None],
         "classifier__min_samples_leaf": [1, 5]},
    ),
    "GradientBoosting": (
        GradientBoostingClassifier(random_state=SEED),
        {"preprocess__PN__impute": IMPUTERS, "classifier__max_depth": [2, 3],
         "classifier__learning_rate": [0.05, 0.1]},
    ),
    "MLP": (
        MLPClassifier(max_iter=2000, random_state=SEED),
        {"preprocess__PN__impute": IMPUTERS, "classifier__hidden_layer_sizes": [(50,), (100,)],
         "classifier__alpha": [1e-3, 1e-2]},
    ),
}

#: Inner folds choose the imputer and hyperparameters; outer folds measure the chosen setup
#: on patients the search never saw. Both are stratified so every fold has progressors.
INNER = StratifiedKFold(9, shuffle=True, random_state=SEED)
OUTER = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)

#: Reported for every model. F1 drives the search, because a progressor missed is the costly error.
SCORING = ["precision", "recall", "f1", "roc_auc", "average_precision", "balanced_accuracy", "matthews_corrcoef"]


def make_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    """A different preparation for each column type.

    * numeric: median imputation (or KNN, chosen by the search), then scaled to 0..1;
    * ordinal: most frequent value, then scaled to 0..1;
    * nominal: most frequent value, then one-hot encoded. A two-level attribute keeps one
      column, and a category not seen in training becomes all zeros instead of an error.
    """
    nominal, ordinal, numeric = column_types(x)
    return ColumnTransformer([
        ("PN", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", MinMaxScaler())]), numeric),
        ("PCO", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("scale", MinMaxScaler())]), ordinal),
        ("PCN", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                                   sparse_output=False))]), nominal),
    ])


def make_search(x: pd.DataFrame, algorithm: str) -> HalvingGridSearchCV:
    """The inner loop: successive halving over the algorithm's grid, scored by F1 on 9 folds.

    Halving tries every setting on a small share of the data, then gives the better half
    more data, so the computing goes to the settings that look promising.
    """
    classifier, grid = ALGORITHMS[algorithm]
    pipe = Pipeline([("preprocess", make_preprocessor(x)), ("classifier", classifier)])
    return HalvingGridSearchCV(pipe, grid, cv=INNER, scoring="f1", random_state=SEED, n_jobs=-1)


def evaluate(x: pd.DataFrame, y: pd.Series, algorithm: str, outer=None) -> dict[str, float]:
    """Nested cross-validation: mean and standard deviation of every metric over the outer folds.

    ``outer`` defaults to :data:`OUTER`, the 5-fold split used in the dissertation.
    """
    cv = cross_validate(make_search(x, algorithm), x, y, cv=OUTER if outer is None else outer, scoring=SCORING)
    out: dict[str, float] = {}
    for metric in SCORING:
        folds = cv["test_" + metric]
        out[metric] = folds.mean()
        out[metric + "_sd"] = folds.std()
    return out


def plain_pipeline(x: pd.DataFrame, algorithm: str) -> Pipeline:
    """The winning model with default settings and no feature selection, for comparison."""
    classifier, _ = ALGORITHMS[algorithm]
    return Pipeline([("preprocess", make_preprocessor(x)), ("classifier", classifier)])


def selection_pipeline(x: pd.DataFrame, algorithm: str) -> Pipeline:
    """As :func:`plain_pipeline`, with recursive feature elimination before the model.

    RFECV ranks attributes with gradient boosting, removes the weakest in steps and uses its
    own 5-fold F1 to decide how many to keep (at least 5).
    """
    classifier, _ = ALGORITHMS[algorithm]
    step = 10 if x.shape[1] > 120 else 5
    selector = RFECV(GradientBoostingClassifier(random_state=SEED),
                     cv=StratifiedKFold(5, shuffle=True, random_state=SEED + 2),
                     scoring="f1", step=step, min_features_to_select=5, n_jobs=1)
    return Pipeline([("preprocess", make_preprocessor(x)), ("select", selector), ("classifier", classifier)])


def bootstrap_ci(fold_scores, n_resamples: int = 2000, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of the outer-fold scores.

    It resamples the five fold scores, not individual patients, so it is a rough guide to how
    much the mean would move with different folds.
    """
    from sklearn.utils import resample

    means = [resample(np.asarray(fold_scores), random_state=i).mean() for i in range(n_resamples)]
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)
