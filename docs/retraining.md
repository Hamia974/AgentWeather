# Controlled retraining (Day 21)

Module: `src/training/retrain.py`. Tests: `src/training/retrain_test.py`.

## Why it exists

The Drift Agent can tell that the models have drifted, but it only **requests** retraining. It writes `retrain_requested` in `drift_log` and `retrain=true` to `GITHUB_OUTPUT`. Something has to decide whether that request may turn into a real training run, run it safely, and keep only models that are really better. That is this module's job.

Automatic retraining is **disabled** until two things are true:
- enough genuine live data exists;
- the project owner sets `RETRAIN_ENABLED=true`.

## The five stages

| Stage | What happens | Writes |
|---|---|---|
| 1. gather | It reads the newest drift request, earlier retraining runs, the champions and the validated training data. It counts the genuine live hours after the champions' data ended. | nothing |
| 2. check | `check_eligibility` lists every check (see below). Any failed *required* check stops the run. | nothing |
| 3. train | `train_classical.main(models_dir=models/candidates/<run_id>/, …)` trains Ridge and RF for every metric. | only the run folder |
| 4. compare | `select_best.run(models_dir=…, dry_run=not register)` re-scores each champion on the same validation data. The **selection rule is unchanged**: replace only if strictly better (and better by `--min-gain`). A registration is read back by `verify_registration`. | the registry, only with `--register` |
| 5. record | One record per run: checks, decisions, versions, manifest, status and error. | `logs/retrain_log.jsonl`, `<run folder>/retrain_record.json`; the Hopsworks table `retrain_log` only with `--register` |

The run folder keeps candidate runs apart from production. `models/`, `docs/training_results.md`, `docs/registry_decisions.md` and `data/predictions/` are never overwritten by a retraining run.

## Eligibility checks

| Check | Drift trigger | Manual trigger |
|---|---|---|
| `enabled`: `RETRAIN_ENABLED=true` | required | not checked |
| `drift_request`: a request from the last 24 h, newer than the last training run | required | not checked |
| `cooldown`: no training run in the last 24 h; an unreadable history blocks | required | required |
| `training_data`: `load_training_data` validation (Day 20) | required | required |
| `champions`: the registry can be read | required | required |
| `new_live_data`: ≥ 168 genuine live hours after the champions' data | required | advisory (warning) |

"Genuine live hours" use the Day 17 definition: `raw_observations` has `aqicn_aqi` or `ow_temp`. Backfilled and recovered (CAMS/Open-Meteo) hours do not count.

## Modes and commands

```
python -m src.training.retrain                                          # plan, drift trigger (default)
python -m src.training.retrain --trigger manual --offline               # plan
python -m src.training.retrain --trigger manual --execute               # train + compare, register nothing
python -m src.training.retrain --trigger manual --execute --register --min-gain 0.001   # needs approval
```

| Status | Meaning |
|---|---|
| `not_eligible` | A required check failed. Nothing was trained. |
| `eligible_plan_only` | Every check passed; plan mode trains nothing. |
| `candidates_compared` | Trained and compared, nothing registered (`--execute`). |
| `registered` | At least one winner was registered and verified. |
| `no_improvement` | No candidate beat its champion; every champion was kept. |
| `verification_failed` | A registration could not be read back correctly (exit code 1). |
| `failed` | An error stopped the run; `stage` and `error` say where (exit code 1). Nothing is registered after a failure. |

The status is also written to `GITHUB_OUTPUT` as `retrain_status=…`, for the Day 22 workflow.

## Float-noise "improvements"

Random Forest uses every CPU core, so two identical fits can differ in the last digit (Day 20). When a model is retrained on the same data, the strict rule may then register a copy that is "better" by about 1e-16. The rule itself was kept as it is. Use `--min-gain 0.001` (0.1 %) for retraining runs; the test shows that it keeps every champion in that case.

## Verify

- `python -m src.training.retrain_test` runs 15 check groups, including a real train-and-compare on synthetic data with a temporary local registry.
- `python -m src.training.retrain` gives the plan on real data. On 2026-12-13 it returned `not_eligible`: the switch is off, the newest request is from 2026-12-06, and there are 2 live hours since the champions' data (need 168).
