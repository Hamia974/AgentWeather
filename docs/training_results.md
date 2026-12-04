# Day 7 results: naive baseline vs classical ML

Training rows: 13959 (2024-12-05 to 2026-07-09). Validation rows: 3496 (2026-07-10 to 2026-12-03). A 24-hour gap separates them. Ridge and Random Forest predict the change from the current value.

RMSE and MAE use each metric's own unit (wind direction in degrees, rain_prob as a probability). 'RMSE vs naive' is the improvement over the baseline: positive is better.

| Metric | Model | RMSE | MAE | R2 | RMSE vs naive |
|---|---|---|---|---|---|
| aqi | naive | 26.541 | 19.030 | 0.583 | +0.0% |
| aqi | ridge (best) | 25.033 | 18.667 | 0.629 | +5.7% |
| aqi | random_forest | 25.621 | 19.020 | 0.611 | +3.5% |
| temp | naive | 1.516 | 1.076 | 0.926 | +0.0% |
| temp | ridge (best) | 1.442 | 1.052 | 0.933 | +4.9% |
| temp | random_forest | 1.530 | 1.092 | 0.925 | -0.9% |
| precip | naive | 0.978 | 0.196 | -0.723 | +0.0% |
| precip | ridge | 0.727 | 0.234 | 0.048 | +25.7% |
| precip | random_forest (best) | 0.716 | 0.189 | 0.075 | +26.7% |
| rain_prob | naive | 0.328 | 0.108 | -0.562 | +0.0% |
| rain_prob | ridge (best) | 0.246 | 0.126 | 0.123 | +25.1% |
| rain_prob | random_forest | 0.247 | 0.122 | 0.112 | +24.6% |
| humidity | naive | 7.291 | 5.396 | 0.777 | +0.0% |
| humidity | ridge (best) | 6.966 | 5.209 | 0.797 | +4.5% |
| humidity | random_forest | 7.054 | 5.271 | 0.791 | +3.2% |
| uv_index | naive | 0.552 | 0.196 | 0.923 | +0.0% |
| uv_index | ridge | 0.518 | 0.225 | 0.932 | +6.0% |
| uv_index | random_forest (best) | 0.517 | 0.196 | 0.932 | +6.2% |
| wind_speed | naive | 0.930 | 0.689 | -0.444 | +0.0% |
| wind_speed | ridge (best) | 0.747 | 0.586 | 0.067 | +19.6% |
| wind_speed | random_forest | 0.765 | 0.590 | 0.021 | +17.7% |
| wind_dir | naive | 76.091 | 58.948 | -0.242 | +0.0% |
| wind_dir | ridge (best) | 70.427 | 53.772 | 0.208 | +7.4% |
| wind_dir | random_forest | 71.068 | 54.052 | 0.209 | +6.6% |

## Rain probability AUC (0.5 = guessing, 1.0 = perfect)

- naive: 0.611
- ridge: 0.805
- random_forest: 0.792

## Random Forest: top 10 features for the AQI change

- aqi_roll_3h: 0.231
- temp_roll_24h: 0.128
- wind_speed_roll_24h: 0.113
- aqi: 0.072
- uv_index_roll_24h: 0.061
- humidity_roll_24h: 0.060
- aqi_roll_24h: 0.047
- aqi_diff_1h: 0.044
- precip_roll_24h: 0.034
- aqi_lag_24h: 0.027
