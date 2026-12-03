# EDA summary (auto-generated)

Data: 4336 hourly rows, 2026-06-06 to 2026-12-03 (UTC). Hour-of-day results use Pakistan time (UTC+5).

## Statistics and the naive baseline (value from 24 hours ago)

| Metric | Mean | Std | Min | Median | Max | Imputed % | Extreme outliers | ADF p-value | Naive RMSE | Naive MAE | Naive R2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Temperature (°C) | 28.02 | 5.80 | 11.10 | 28.60 | 43.60 | 0.00 | 0 | 0.5909 | 1.87 | 1.29 | 0.90 |
| Humidity (%) | 67.87 | 17.51 | 13.00 | 70.00 | 100.00 | 0.00 | 0 | 0.0003 | 8.66 | 6.22 | 0.75 |
| Precipitation (mm per hour) | 0.12 | 0.74 | 0.00 | 0.00 | 14.50 | 0.00 | None | 0.0000 | 0.99 | 0.20 | -0.78 |
| Wind speed (m/s) | 1.46 | 0.85 | 0.00 | 1.32 | 7.49 | 0.00 | 13 | 0.0000 | 1.02 | 0.75 | -0.42 |
| Wind direction (degrees) | 163.51 | 99.19 | 1.00 | 132.00 | 360.00 | 0.00 | n/a | 0.0000 | 77.23 | 60.17 | n/a |
| UV index (index) | 1.41 | 2.19 | 0.00 | 0.00 | 10.00 | 0.00 | 4 | 0.0084 | 0.55 | 0.21 | 0.94 |
| AQI (US) (index) | 163.91 | 40.38 | 74.00 | 160.00 | 357.00 | 0.00 | 94 | 0.0000 | 31.73 | 21.13 | 0.38 |

ADF p-value below 0.05 suggests the series is stationary. Naive R2 can be negative: that means 'same as yesterday' is worse than predicting the average.

## Quick findings

- Temperature: highest on average at 14:00 and lowest at 6:00 (Pakistan time); highest month = 6, lowest month = 12.
- Humidity: highest on average at 6:00 and lowest at 14:00 (Pakistan time); highest month = 12, lowest month = 6.
- Precipitation: highest on average at 5:00 and lowest at 23:00 (Pakistan time); highest month = 7, lowest month = 12.
- Wind speed: highest on average at 17:00 and lowest at 21:00 (Pakistan time); highest month = 7, lowest month = 12.
- UV index: highest on average at 12:00 and lowest at 0:00 (Pakistan time); highest month = 6, lowest month = 12.
- AQI (US): highest on average at 18:00 and lowest at 0:00 (Pakistan time); highest month = 12, lowest month = 6.
- Rain: only 7.4% of hours have rain above 0.1 mm, so the rain-probability target is imbalanced.
- AQI: 69.2% of hours are Unhealthy or worse (AQI above 150); 96.6% are above 100.
