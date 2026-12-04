# Day 7 results: naive baseline vs classical ML

Training rows: 3406 (2026-06-07 to 2026-10-26). Validation rows: 858 (2026-10-27 to 2026-12-02). A 24-hour gap separates them.

RMSE and MAE use each metric's own unit (wind direction in degrees, rain_prob as a probability). 'RMSE vs naive' is the improvement over the baseline: positive is better.

| Metric | Model | RMSE | MAE | R2 | RMSE vs naive |
|---|---|---|---|---|---|
| aqi | naive (best) | 33.065 | 25.380 | 0.539 | +0.0% |
| aqi | ridge | 59.946 | 46.861 | -0.515 | -81.3% |
| aqi | random_forest | 68.619 | 49.807 | -0.985 | -107.5% |
| temp | naive (best) | 0.720 | 0.525 | 0.973 | +0.0% |
| temp | ridge | 1.441 | 1.175 | 0.891 | -100.1% |
| temp | random_forest | 2.269 | 1.538 | 0.731 | -215.1% |
| precip | naive (best) | 0.015 | 0.001 | -1.004 | +0.0% |
| precip | ridge | 0.043 | 0.013 | -15.000 | -182.6% |
| precip | random_forest | 0.101 | 0.058 | -85.875 | -558.5% |
| rain_prob | naive | 0.048 | 0.002 | -1.002 | +0.0% |
| rain_prob | ridge (best) | 0.035 | 0.007 | -0.052 | +27.5% |
| rain_prob | random_forest | 0.085 | 0.072 | -5.243 | -76.6% |
| humidity | naive (best) | 5.411 | 4.059 | 0.870 | +0.0% |
| humidity | ridge | 8.459 | 6.723 | 0.683 | -56.3% |
| humidity | random_forest | 5.590 | 4.491 | 0.862 | -3.3% |
| uv_index | naive (best) | 0.167 | 0.067 | 0.980 | +0.0% |
| uv_index | ridge | 0.394 | 0.303 | 0.891 | -135.9% |
| uv_index | random_forest | 0.277 | 0.123 | 0.946 | -65.9% |
| wind_speed | naive | 0.711 | 0.564 | -0.663 | +0.0% |
| wind_speed | ridge (best) | 0.575 | 0.457 | -0.087 | +19.2% |
| wind_speed | random_forest | 0.688 | 0.556 | -0.554 | +3.3% |
| wind_dir | naive (best) | 78.578 | 60.385 | -0.335 | +0.0% |
| wind_dir | ridge | 84.789 | 65.255 | -0.197 | -7.9% |
| wind_dir | random_forest | 78.861 | 60.658 | 0.040 | -0.4% |

## Rain probability AUC (0.5 = guessing, 1.0 = perfect)

- naive: 0.499
- ridge: 0.881
- random_forest: 0.938

## Random Forest: top 10 features for AQI

- aqi: 0.313
- wind_speed_roll_24h: 0.129
- temp_roll_24h: 0.124
- uv_index_roll_24h: 0.067
- aqi_diff_3h: 0.051
- aqi_roll_24h: 0.041
- precip_roll_24h: 0.040
- humidity_roll_24h: 0.038
- aqi_lag_24h: 0.036
- wind_speed_roll_3h: 0.024
