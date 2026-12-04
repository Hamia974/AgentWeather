# Backfill data quality report

- Hourly rows saved as features: 17527
- Date range (UTC): 2024-12-04 00:00:00+00:00 to 2026-12-04 06:00:00+00:00
- Hours with no data at all before imputation: 0

| Metric | Missing before imputation (%) | Imputed (%) | Min | Max |
|---|---|---|---|---|
| temp | 0.00 | 0.00 | 3.30 | 46.50 |
| humidity | 0.00 | 0.00 | 5.00 | 100.00 |
| wind_speed | 0.00 | 0.00 | 0.00 | 7.95 |
| wind_dir | 0.00 | 0.00 | 1.00 | 360.00 |
| precip | 0.00 | 0.00 | 0.00 | 17.10 |
| uv_index | 0.00 | 0.00 | 0.00 | 10.60 |
| aqi | 0.00 | 0.00 | 56.00 | 542.00 |

## Sanity checks
- WARNING: aqi outside expected range 0..500: min=56.00, max=542.00
