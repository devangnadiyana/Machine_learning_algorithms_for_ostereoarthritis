import numpy as np
import pandas as pd
import pytest
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingGridSearchCV

from oa_progression.data import load
from oa_progression.pipeline import (ALGORITHMS, INNER, OUTER, SCORING, bootstrap_ci, evaluate, make_preprocessor,
                                     make_search, plain_pipeline, selection_pipeline)


@pytest.fixture(scope="module")
def clinical(data_dir):
    return load(["clinical"], data_dir)


def test_preprocessing_fills_every_gap_and_scales_to_zero_one(clinical):
    x, _, _ = clinical
    assert x.isna().any().any(), "the synthetic data has missing values to fill"

    out = make_preprocessor(x).fit_transform(x)

    assert not np.isnan(out).any()
    assert out.min() >= 0 and out.max() <= 1


def test_two_level_attributes_keep_one_column_and_unseen_categories_do_not_crash():
    x = pd.DataFrame({
        "sex": pd.Series(["F", "M", "F", "M"], dtype="category"),
        "site": pd.Series(["a", "b", "c", "a"], dtype="category"),
        "grade": pd.Series([0, 1, 2, 3], dtype="Int64"),
        "age": [50.0, 60.0, np.nan, 70.0],
    })
    pre = make_preprocessor(x).fit(x)

    names = list(pre.get_feature_names_out())
    assert sum(name.startswith("PCN__sex") for name in names) == 1
    assert sum(name.startswith("PCN__site") for name in names) == 3

    unseen = x.head(1).copy()
    unseen["site"] = pd.Categorical(["z"], categories=["a", "b", "c", "z"])
    row = pre.transform(unseen)
    assert row[0, [i for i, n in enumerate(names) if n.startswith("PCN__site")]].sum() == 0


def test_four_model_families_each_tune_the_imputer():
    assert set(ALGORITHMS) == {"LogisticRegression", "RandomForest", "GradientBoosting", "MLP"}
    for _, grid in ALGORITHMS.values():
        assert len(grid["preprocess__PN__impute"]) == 2


def test_the_search_wraps_preprocessing_so_it_is_refitted_inside_every_fold(clinical):
    x, _, _ = clinical
    search = make_search(x, "RandomForest")

    assert isinstance(search, HalvingGridSearchCV)
    assert list(search.estimator.named_steps) == ["preprocess", "classifier"]
    assert search.cv is INNER and search.scoring == "f1"
    assert INNER.get_n_splits() == 9 and OUTER.get_n_splits() == 5


def test_nested_cross_validation_reports_every_metric_and_is_reproducible(clinical):
    x, y_pain, _ = clinical

    first = evaluate(x, y_pain, "LogisticRegression")
    second = evaluate(x, y_pain, "LogisticRegression")

    assert set(first) == set(SCORING) | {m + "_sd" for m in SCORING}
    assert first == second
    assert 0 <= first["f1"] <= 1 and 0 <= first["roc_auc"] <= 1
    assert first["roc_auc"] > 0.6, "the planted signal should be found"


def test_feature_selection_keeps_at_least_five_attributes(clinical):
    x, y_pain, _ = clinical

    fitted = selection_pipeline(x, "LogisticRegression").fit(x, y_pain)

    # Selection runs after encoding, so it chooses among the encoded features.
    encoded = len(fitted.named_steps["preprocess"].get_feature_names_out())
    assert 5 <= fitted.named_steps["select"].n_features_ <= encoded
    assert list(plain_pipeline(x, "MLP").named_steps) == ["preprocess", "classifier"]


def test_bootstrap_interval_contains_the_mean_of_the_folds():
    folds = np.array([0.706, 0.647, 0.552, 0.706, 0.867])

    low, high = bootstrap_ci(folds)

    assert low < folds.mean() < high
    assert folds.min() <= low and high <= folds.max()
