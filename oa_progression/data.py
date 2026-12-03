"""Loading the IMI APPROACH data and matching patients across sources.

The data is not part of the repository. By default it is read from the repository's ``data/``
folder; set ``OA_DATA_DIR`` or pass ``data_dir`` to use another folder. The expected files are
listed in ``data/README.md``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import pandas as pd

#: The five sources the analysis uses. Tomography is left out because so much of it is
#: missing (22.6% on average, 32.7% for the median attribute); see :func:`missingness`.
SOURCES = ("clinical", "biomarkers", "xray", "mri", "questionnaires")


#: ``data/`` next to the package, so the notebook finds it whatever folder it runs from.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """The folder that holds ``processed/`` and ``progression.csv.bz2``."""
    return Path(data_dir or os.environ.get("OA_DATA_DIR") or DEFAULT_DATA_DIR)


def read_subset(name: str, data_dir: str | Path | None = None) -> pd.DataFrame:
    """One source (for example ``"xray"``): one row per patient, one column per attribute."""
    return pd.read_pickle(resolve_data_dir(data_dir) / "processed" / f"{name}.pkl.bz2")


def read_labels(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Progression labels by patient number: ``P`` for pain and ``S`` for structural, 1 = progressed."""
    return pd.read_csv(resolve_data_dir(data_dir) / "progression.csv.bz2").set_index("ID")


def get_samples(names: Sequence[str], data_dir: str | Path | None = None) -> pd.DataFrame:
    """Joins the sources side by side on the first source's patients.

    A left join, so a patient missing from a later source (two patients have no biomarker
    results) keeps their row with missing values instead of being dropped.
    """
    subsets = [read_subset(name, data_dir) for name in names]
    return subsets[0].join(subsets[1:])


def load(sources: Sequence[str], data_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Features and both outcomes for every patient who has a progression label.

    The feature files and the label file write patient IDs differently: the feature files
    use a longer ID whose last three digits are the patient number in the label file. Those
    three digits become the index, then only patients with a label are kept, since a
    supervised model cannot learn from patients without an outcome.

    Returns ``(x, y_pain, y_structural)``, all indexed by patient number in the same order.
    """
    labels = read_labels(data_dir)
    x = get_samples(sources, data_dir)
    x.index = [int(str(patient)[-3:]) for patient in x.index]
    if x.index.has_duplicates:
        duplicated = sorted(set(x.index[x.index.duplicated()]))
        raise ValueError(f"Patient numbers are not unique after matching on the last three digits: {duplicated[:10]}")
    common = x.index.intersection(labels.index)
    return x.loc[common], labels.loc[common, "P"], labels.loc[common, "S"]


def load_filtered(sources: Sequence[str], threshold: float,
                  data_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Like :func:`load`, but drops attributes with more than ``threshold`` (a fraction) missing."""
    x, y_pain, y_structural = load(sources, data_dir)
    return x.loc[:, x.isna().mean() <= threshold], y_pain, y_structural


def column_types(x: pd.DataFrame) -> tuple[pd.Index, pd.Index, pd.Index]:
    """Splits the columns into nominal (category), ordinal (Int64) and numeric (float or int).

    Each type is preprocessed differently. The check makes sure no column falls outside
    the three types, which would silently drop it from the model.
    """
    nominal = x.columns[x.dtypes == "category"]
    ordinal = x.columns[x.dtypes == "Int64"]
    numeric = x.columns[(x.dtypes == "float64") | (x.dtypes == "int64")]
    assert len(nominal) + len(ordinal) + len(numeric) == x.shape[1], "column missed"
    return nominal, ordinal, numeric


def missingness(data_dir: str | Path | None = None) -> pd.DataFrame:
    """Patients, attributes and the mean and median percentage of missing values per source."""
    rows = []
    for path in sorted((resolve_data_dir(data_dir) / "processed").glob("*.pkl.bz2")):
        name = path.name.removesuffix(".pkl.bz2")
        subset = read_subset(name, data_dir)
        missing = subset.isna().mean() * 100
        rows.append({"source": name, "patients": subset.shape[0], "attributes": subset.shape[1],
                     "mean_missing_pct": missing.mean(), "median_missing_pct": missing.median()})
    return pd.DataFrame(rows).set_index("source")
