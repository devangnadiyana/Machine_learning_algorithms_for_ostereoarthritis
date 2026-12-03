import numpy as np
import pandas as pd
import pytest

from oa_progression import data
from oa_progression.data import SOURCES, column_types, load, load_filtered, missingness


def test_all_five_sources_give_223_labelled_patients_and_396_attributes(data_dir):
    x, y_pain, y_structural = load(SOURCES, data_dir)

    assert x.shape == (223, 396)
    assert list(x.index) == list(y_pain.index) == list(y_structural.index)
    assert set(y_pain.unique()) <= {0, 1} and set(y_structural.unique()) <= {0, 1}


def test_patients_are_matched_on_the_last_three_digits_of_their_id(data_dir):
    raw = data.read_subset("clinical", data_dir)
    x, _, _ = load(["clinical"], data_dir)

    assert raw.index.min() > 999            # the feature files use a long ID
    assert x.index.max() <= 297             # the label file uses the patient number
    patient = x.index[0]
    raw_row = raw.loc[[i for i in raw.index if str(i).endswith(f"{patient:03d}")][0]]
    pd.testing.assert_series_equal(x.loc[patient], raw_row, check_names=False)


def test_patients_without_a_label_are_left_out(data_dir):
    labels = data.read_labels(data_dir)
    x, _, _ = load(["clinical"], data_dir)

    assert len(data.read_subset("clinical", data_dir)) == 297
    assert set(x.index) == set(labels.index)


def test_a_patient_missing_from_a_later_source_keeps_their_row(data_dir):
    biomarkers = data.read_subset("biomarkers", data_dir)
    x, _, _ = load(["clinical", "biomarkers"], data_dir)

    assert len(biomarkers) == 295
    biomarker_columns = list(biomarkers.columns)
    rows_without_biomarkers = x[biomarker_columns].isna().all(axis=1)
    labelled_without = {int(str(i)[-3:]) for i in set(range(9_000_001, 9_000_298)) - set(biomarkers.index)} & set(x.index)
    assert set(x.index[rows_without_biomarkers]) == labelled_without


def test_duplicate_patient_numbers_after_matching_are_rejected(tmp_path, data_dir):
    processed = tmp_path / "processed"
    processed.mkdir()
    clinical = data.read_subset("clinical", data_dir).head(3).copy()
    clinical.index = [1_000_007, 2_000_007, 3_000_008]  # two IDs end in 007
    clinical.to_pickle(processed / "clinical.pkl.bz2")
    pd.DataFrame({"ID": [7, 8], "P": [0, 1], "S": [0, 0]}).to_csv(tmp_path / "progression.csv.bz2", index=False)

    with pytest.raises(ValueError, match="not unique"):
        load(["clinical"], tmp_path)


def test_column_types_cover_every_column(data_dir):
    x, _, _ = load(SOURCES, data_dir)
    nominal, ordinal, numeric = column_types(x)

    assert (len(nominal), len(ordinal), len(numeric)) == (50, 280, 66)
    assert set(nominal) | set(ordinal) | set(numeric) == set(x.columns)


def test_a_column_of_an_unexpected_type_is_caught_not_dropped():
    x = pd.DataFrame({"age": [60.0, 70.0], "flag": [True, False]})

    with pytest.raises(AssertionError, match="column missed"):
        column_types(x)


def test_missingness_filter_keeps_only_columns_under_the_threshold(data_dir):
    x, _, _ = load(["clinical", "xray"], data_dir)
    filtered, _, _ = load_filtered(["clinical", "xray"], 0.015, data_dir)

    assert (filtered.isna().mean() <= 0.015).all()
    assert set(filtered.columns) == set(x.columns[x.isna().mean() <= 0.015])
    assert load_filtered(["clinical", "xray"], 1.0, data_dir)[0].shape == x.shape


def test_missingness_table_flags_tomography(data_dir):
    table = missingness(data_dir)

    assert table.loc["tomography", "median_missing_pct"] > 25
    assert (table.drop("tomography")["median_missing_pct"] < 5).all()
    assert table.loc["biomarkers", "patients"] == 295


def test_the_data_folder_can_come_from_the_environment(monkeypatch, data_dir):
    monkeypatch.setenv("OA_DATA_DIR", str(data_dir))

    x, _, _ = load(["xray"])

    assert x.shape[1] == 24
