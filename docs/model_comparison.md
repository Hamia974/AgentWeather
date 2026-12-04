# Model comparison: naive vs Ridge vs Random Forest vs SARIMAX vs LSTM

Compared on 1166 forecast origins in the validation period 2026-07-10 to 2026-12-03. LSTM: 57481 parameters, 12 epochs, best stop-set loss 1.055.

RMSE and MAE use each metric's own unit (wind direction in degrees, rain_prob as a probability). 'RMSE vs naive' is the improvement over the baseline: positive is better.

| Metric | Model | RMSE | MAE | R2 | RMSE vs naive |
|---|---|---|---|---|---|
| aqi | naive | 26.487 | 19.008 | 0.584 | +0.0% |
| aqi | ridge (best) | 24.919 | 18.606 | 0.632 | +5.9% |
| aqi | random_forest | 25.506 | 18.952 | 0.614 | +3.7% |
| aqi | sarimax | 25.613 | 18.648 | 0.611 | +3.3% |
| aqi | lstm | 26.397 | 19.600 | 0.587 | +0.3% |
| temp | naive | 1.540 | 1.089 | 0.923 | +0.0% |
| temp | ridge (best) | 1.455 | 1.074 | 0.932 | +5.5% |
| temp | random_forest | 1.553 | 1.101 | 0.922 | -0.8% |
| temp | sarimax | 1.728 | 1.324 | 0.903 | -12.2% |
| temp | lstm | 1.611 | 1.196 | 0.916 | -4.6% |
| precip | naive | 1.012 | 0.208 | -0.664 | +0.0% |
| precip | ridge | 0.763 | 0.248 | 0.053 | +24.5% |
| precip | random_forest (best) | 0.761 | 0.201 | 0.057 | +24.7% |
| precip | sarimax | 0.776 | 0.231 | 0.021 | +23.3% |
| precip | lstm | 0.781 | 0.203 | 0.010 | +22.9% |
| rain_prob | naive | 0.334 | 0.111 | -0.581 | +0.0% |
| rain_prob | ridge (best) | 0.251 | 0.126 | 0.110 | +25.0% |
| rain_prob | random_forest | 0.252 | 0.125 | 0.098 | +24.5% |
| rain_prob | lstm | 0.256 | 0.118 | 0.068 | +23.2% |
| humidity | naive | 7.398 | 5.484 | 0.767 | +0.0% |
| humidity | ridge (best) | 6.961 | 5.270 | 0.794 | +5.9% |
| humidity | random_forest | 7.179 | 5.386 | 0.781 | +3.0% |
| humidity | sarimax | 7.314 | 5.439 | 0.773 | +1.1% |
| humidity | lstm | 7.789 | 5.948 | 0.742 | -5.3% |
| uv_index | naive | 0.548 | 0.201 | 0.924 | +0.0% |
| uv_index | ridge | 0.510 | 0.224 | 0.934 | +6.8% |
| uv_index | random_forest | 0.494 | 0.192 | 0.938 | +9.8% |
| uv_index | sarimax (best) | 0.476 | 0.188 | 0.943 | +13.2% |
| uv_index | lstm | 0.543 | 0.228 | 0.925 | +0.8% |
| wind_speed | naive | 0.979 | 0.715 | -0.491 | +0.0% |
| wind_speed | ridge (best) | 0.773 | 0.603 | 0.071 | +21.1% |
| wind_speed | random_forest | 0.796 | 0.610 | 0.015 | +18.7% |
| wind_speed | sarimax | 0.782 | 0.607 | 0.048 | +20.1% |
| wind_speed | lstm | 0.843 | 0.632 | -0.106 | +13.9% |
| wind_dir | naive | 77.633 | 60.533 | -0.290 | +0.0% |
| wind_dir | ridge (best) | 71.438 | 54.750 | 0.192 | +8.0% |
| wind_dir | random_forest | 72.780 | 55.387 | 0.195 | +6.3% |
| wind_dir | sarimax | 82.406 | 66.477 | 0.097 | -6.1% |
| wind_dir | lstm | 75.382 | 58.575 | 0.111 | +2.9% |

## Rain probability AUC (0.5 = guessing, 1.0 = perfect)

- naive: 0.605
- ridge: 0.798
- random_forest: 0.779
- lstm: 0.760

## Number of metrics where each model has the lowest RMSE

- naive: 0
- ridge: 6
- random_forest: 1
- sarimax: 1
- lstm: 0
