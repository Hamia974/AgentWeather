# Explainability summary (auto-generated)

Models predict the CHANGE over 24 hours, so effects describe that change. Wind direction is explained through its sin (east-west) and cos (north-south) parts.

## aqi: ridge (registry version 1)

Most important features overall (share of total SHAP effect):

- aqi: 18%
- aqi_roll_3h: 12%
- aqi_roll_24h: 8%
- uv_index: 7%
- aqi_lag_24h: 6%

LIME, strongest reasons for the newest forecast:

- aqi > 183.00 (-95.918)
- aqi_roll_3h > 178.00 (+62.179)
- aqi_roll_24h > 175.60 (-29.110)

## temp: ridge (registry version 1)

Most important features overall (share of total SHAP effect):

- temp: 20%
- temp_lag_24h: 11%
- uv_index_roll_24h: 6%
- uv_index_roll_3h: 6%
- hour_cos: 6%

LIME, strongest reasons for the newest forecast:

- uv_index_roll_24h <= 0.74 (-1.549)
- temp_roll_24h <= 16.70 (-1.424)
- aqi > 183.00 (+1.307)

## precip: random_forest (registry version 1)

Most important features overall (share of total SHAP effect):

- precip: 34%
- precip_roll_24h: 12%
- hour_cos: 5%
- humidity_lag_24h: 5%
- wind_dir_cos: 4%

LIME, strongest reasons for the newest forecast:

- precip <= 0.00 (+1.410)
- precip_diff_3h <= 0.00 (+0.215)
- wind_dir_cos <= -0.58 (+0.160)

## rain_prob: ridge (registry version 1)

Most important features overall (share of total SHAP effect):

- humidity_lag_24h: 10%
- temp_lag_24h: 9%
- hour_cos: 8%
- hour_sin: 8%
- uv_index_roll_24h: 5%

LIME, strongest reasons for the newest forecast:

- aqi_roll_24h > 175.60 (+0.040)
- hour_sin > 0.71 (+0.036)
- uv_index_roll_24h <= 0.74 (+0.035)

## humidity: ridge (registry version 1)

Most important features overall (share of total SHAP effect):

- humidity: 21%
- temp: 6%
- aqi: 6%
- hour_cos: 6%
- aqi_roll_3h: 6%

LIME, strongest reasons for the newest forecast:

- aqi > 183.00 (-9.847)
- aqi_roll_3h > 178.00 (+9.240)
- 57.00 < humidity <= 78.25 (-6.651)

## uv_index: random_forest (registry version 1)

Most important features overall (share of total SHAP effect):

- uv_index: 28%
- uv_index_lag_24h: 17%
- hour_sin: 8%
- precip_roll_3h: 7%
- precip_roll_24h: 6%

LIME, strongest reasons for the newest forecast:

- 0.08 < uv_index_lag_24h <= 2.41 (-0.316)
- precip_roll_3h <= 0.00 (-0.278)
- 0.08 < uv_index <= 2.40 (+0.258)

## wind_speed: ridge (registry version 1)

Most important features overall (share of total SHAP effect):

- wind_speed: 17%
- temp_roll_3h: 11%
- temp: 8%
- temp_roll_24h: 8%
- temp_lag_24h: 6%

LIME, strongest reasons for the newest forecast:

- wind_speed <= 1.02 (+1.300)
- temp_roll_24h <= 16.70 (+0.725)
- aqi_roll_3h > 178.00 (+0.714)

## wind_dir: ridge (registry version 1)

Most important features overall (share of total SHAP effect):

- wind_dir_cos: 13%
- wind_dir_sin: 13%
- temp: 9%
- aqi_roll_3h: 8%
- aqi: 7%

LIME, strongest reasons for the newest forecast:

- aqi_roll_3h > 178.00 (+1.056)
- aqi > 183.00 (-0.905)
- 0.06 < wind_dir_sin <= 0.88 (-0.458)

