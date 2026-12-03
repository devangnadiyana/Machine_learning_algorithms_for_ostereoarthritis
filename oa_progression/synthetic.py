"""A synthetic stand-in for the IMI APPROACH files, for tests and for trying the code.

The real data cannot be shared, so this writes random data with the same layout:

* one file per source in ``processed/``, with the same number of patients and attributes
  and the same three column types (category, Int64, float) as the real sources;
* a long patient ID in the feature files whose last three digits are the patient number in
  the label file, as in the real data, so the ID matching in
  :func:`oa_progression.data.load` is exercised;
* ``progression.csv.bz2`` with pain (``P``) and structural (``S``) labels for 223 of the
  297 patients, at roughly the real progression rates.

The values are random. Nothing in this file comes from patient data, and results on it
mean nothing. A weak signal is planted in a few columns so the models have something to find.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: Attributes per source as in the real data, split into (nominal, ordinal, numeric).
SOURCE_SHAPES: dict[str, tuple[int, int, int]] = {
    "clinical": (10, 18, 10),
    "biomarkers": (0, 0, 16),
    "xray": (2, 14, 8),
    "mri": (6, 107, 20),
    "questionnaires": (32, 141, 12),
    "tomography": (0, 0, 168),
}

N_PATIENTS = 297
N_LABELLED = 223
#: Two patients have no biomarker results in the real data.
N_WITHOUT_BIOMARKERS = 2

# The feature files use a long ID; its last three digits are the patient number in the label file.
_ID_PREFIX = 9_000_000
_MISSING_RATE = {"tomography": 0.30}
_DEFAULT_MISSING_RATE = 0.02


def _source_frame(name: str, patients: np.ndarray, signal: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    n_nominal, n_ordinal, n_numeric = SOURCE_SHAPES[name]
    n = len(patients)
    columns: dict[str, pd.Series] = {}

    for i in range(n_nominal):
        values = rng.choice(["a", "b"] if i % 2 == 0 else ["a", "b", "c"], size=n)
        columns[f"{name}_nominal_{i:03d}"] = pd.Series(values, dtype="category")

    for i in range(n_ordinal):
        values = rng.integers(0, 5, size=n)
        if i < 3:  # a few ordinal items follow the planted signal, like questionnaire scores
            values = np.clip(np.round(2 + signal[patients] + rng.normal(0, 1, n)), 0, 4).astype(int)
        columns[f"{name}_ordinal_{i:03d}"] = pd.Series(values, dtype="Int64")

    for i in range(n_numeric):
        values = rng.normal(0, 1, n)
        if i < 2:
            values = values + 0.8 * signal[patients]
        columns[f"{name}_numeric_{i:03d}"] = pd.Series(values, dtype="float64")

    if name == "clinical":
        # The analysis script looks at mean heart rate by name, so the synthetic clinical data has it too.
        columns["BP_HR_mean"] = pd.Series(rng.normal(72, 8, n), dtype="float64")
        columns.pop(f"{name}_numeric_{n_numeric - 1:03d}")

    frame = pd.DataFrame(columns)
    rate = _MISSING_RATE.get(name, _DEFAULT_MISSING_RATE)
    for column in frame.columns:
        frame.loc[rng.random(n) < rate, column] = pd.NA if frame[column].dtype == "Int64" else np.nan
    frame.index = [_ID_PREFIX + int(p) for p in patients]
    return frame


def write_synthetic_dataset(directory: str | Path, seed: int = 0) -> Path:
    """Writes the synthetic files under ``directory`` and returns it. Safe to call repeatedly."""
    directory = Path(directory)
    (directory / "processed").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    patient_numbers = np.arange(1, N_PATIENTS + 1)
    signal = np.zeros(N_PATIENTS + 1)
    signal[patient_numbers] = rng.normal(0, 1, N_PATIENTS)

    for name in SOURCE_SHAPES:
        patients = patient_numbers
        if name == "biomarkers":
            patients = np.sort(rng.choice(patient_numbers, N_PATIENTS - N_WITHOUT_BIOMARKERS, replace=False))
        _source_frame(name, patients, signal, rng).to_pickle(directory / "processed" / f"{name}.pkl.bz2")

    labelled = np.sort(rng.choice(patient_numbers, N_LABELLED, replace=False))
    pain = (signal[labelled] + rng.normal(0, 1, N_LABELLED) > 0.55).astype(int)       # about 35%
    structural = (signal[labelled] + rng.normal(0, 1.5, N_LABELLED) > 1.65).astype(int)  # about 18%
    pd.DataFrame({"ID": labelled, "P": pain, "S": structural}).to_csv(
        directory / "progression.csv.bz2", index=False)
    return directory


if __name__ == "__main__":
    import sys

    from .data import DEFAULT_DATA_DIR

    target = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA_DIR
    print(f"Synthetic data written to {write_synthetic_dataset(target)}")
    print("The values are random: results on this data mean nothing.")
