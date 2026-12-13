# Training pipeline (hardened on Day 20)

Day 20 changed no model, no champion and no selection rule. It added safeguards to the existing scripts in `src/training/`. They sit in the two functions every trainer already shares (`load_training_data` and `time_split`), so they don't duplicate any code.

## 1. Flow

```
weather_features (Hopsworks or data/features_cache.csv)
  -> prepare_features            add <metric>_lag_24h by time
  -> drop_placeholder_rows       Day 20: drop hours with all 7 core metrics imputed, and rows whose 24 h target is one
  -> build_training_frame        add 24 h targets (by time)
  -> dropna(feature columns)
  -> validate_training_frame     Day 20: raise TrainingDataError if the frame is unusable
  -> time_split (80/20, 24 h gap)
       -> check_time_split       Day 20: raise if any training target reaches the validation period
  -> train_classical / train_sarimax / train_lstm
  -> select_best                 champion rule unchanged; Day 20 adds compatibility checks, registry read-back and reports
```

## 2. Safeguards

| Function (`src/training/`) | What it checks | When it fails |
|---|---|---|
| `data.drop_placeholder_rows` | A placeholder hour (all 7 `<core>_imputed` flags true, written by `run_pipeline` when no data existed) carries no observation. A row whose 24 h target is a placeholder would learn from an imputed value. | It drops both kinds of row and reports the count. |
| `data.validate_training_frame` | All 41 feature columns and 10 target columns are present. No missing or infinite values. A UTC index, no duplicate timestamps, sorted. At least 1,000 rows. Gaps longer than 6 h are reported. | Raises `TrainingDataError` that lists **every** problem. |
| `data.check_time_split` | Neither part is empty, the periods do not overlap, and the last training row's 24 h target is before validation starts. | Raises `TrainingDataError`. `time_split` always calls it. |
| `data.training_manifest` | Records the training and validation rows and time ranges, the feature and target lists, SHA-256 hashes of the training and validation data, the Python, numpy, pandas and scikit-learn versions, and the seed (42). | — |
| `select_best` (candidate check) | A model file trained on a different number of features is skipped, with a warning, instead of crashing during prediction. | Warning; the candidate is skipped. |
| `select_best.missing_features` | A champion that needs features the data no longer has is **named** in the reason. The outcome is the same as before: a champion that cannot be scored is replaced. | — |
| `select_best.verify_registration` | After a registration, reads the registry back: the newest version must be the one just registered, and its predictions on 48 validation rows must equal the candidate's. | Prints `[ERROR]`; the report shows `Verified: NO` and the reason. |

**Champion rule (unchanged):** the best of Ridge and Random Forest replaces the champion only when it scores better on the same validation data. `beats_naive` is stored, and the forecast uses the naive fallback when it is false.

## 3. Reports
- `select_best --report PATH` (default `docs/registry_decisions.md`) writes a table and a `.json` copy with the decisions and the manifest. The table includes "Beats naive" and "Verified".
- Every bundle carries `info["manifest"]`, so the registry knows exactly what each model version was trained on.
- `train_classical` writes `models/training_manifest.json` and adds the seed, data hash and versions to `docs/training_results.md`.

## 4. Reproducibility
- Random Forest and the LSTM use seed 42 (`data.SEED`); Ridge and logistic regression are deterministic.
- With `n_jobs=-1`, Random Forest sums the trees' outputs in a varying order. The fitted trees are identical, but predictions can differ by about 1e-16 (measured: 3.3e-16). The tests therefore require identical trees and predictions equal to within 1e-12.
- Same data gives the same hash. A change of 1e-9 in one value changes it.

## 5. Commands

```
python -m src.training.training_test     # offline: validation, placeholders, leakage, reproducibility
python -m src.training.registry_test     # offline: selection rule, registry read-back, compatibility, report
python -m src.training.select_best --offline --dry-run --report <path>   # compare candidates with the registered champions, register nothing
python -m src.training.train_classical --offline   # retrains and OVERWRITES models/*.joblib (needs approval)
python -m src.training.select_best --offline       # may REGISTER new versions in Hopsworks (needs approval)
```

## 6. Verification on real data (2026-12-13, dry run, nothing registered)
- Training data: 17,697 rows (2024-12-05 → 2026-12-12 08:00), 0 placeholder rows, longest gap 1 h. Training: 14,133 rows to 2026-07-16 20:00. Validation: 3,540 rows from 2026-07-17. Training data hash `1701e944c2ee4804…`. scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6.
- All 8 candidates scored **exactly** the RMSE of their registered Hopsworks champions (v1) on the same validation data. So the downloaded champions are the same models as the local candidate files: a read-only check that the existing uploads are intact.
- All 8 beat the naive baseline. Every action was "kept current champion".
- A **live** registration (and so `verify_registration` against Hopsworks) has not been run. It needs approval, and today there is nothing to register.
