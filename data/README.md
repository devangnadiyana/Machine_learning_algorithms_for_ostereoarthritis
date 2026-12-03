# Data (not included)

The analysis uses baseline data from **IMI APPROACH**, a European knee osteoarthritis research
cohort. It is not public and is shared with researchers under the consortium's data access
terms, so none of it is in this repository. Git ignores everything in this folder except this file.

The code expects these files here (or in the folder named by the `OA_DATA_DIR` environment variable):

| File | Contents |
|------|----------|
| `processed/clinical.pkl.bz2` | Clinical examination, 297 patients × 38 attributes |
| `processed/biomarkers.pkl.bz2` | Blood and urine biomarkers, 295 patients × 16 |
| `processed/xray.pkl.bz2` | X-ray measurements, 297 × 24 |
| `processed/mri.pkl.bz2` | MRI measurements, 297 × 133 |
| `processed/questionnaires.pkl.bz2` | Questionnaires such as KOOS and SF-36, 297 × 185 |
| `processed/tomography.pkl.bz2` | CT measurements, 297 × 168 (only used in the missingness check) |
| `progression.csv.bz2` | `ID`, `P` (pain progression, 0/1), `S` (structural progression, 0/1) for 223 patients |

Each `processed/` file is a pandas DataFrame with one row per patient. Columns are `category`
(nominal), `Int64` (ordinal) or `float64` (numeric). The feature files use a longer patient ID
whose last three digits are the `ID` in `progression.csv.bz2`.

## No access? Use synthetic data

```bash
python -m oa_progression.synthetic
```

This writes random data with the same files, shapes, column types and ID format to this folder,
so the analysis script and the tests run end to end. The values are random and the results mean nothing.
