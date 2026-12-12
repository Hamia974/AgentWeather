# Forecast correctness: the "next 24 hours" curve (Day 16)

## The problem

Each model predicts one value 24 hours after its **origin** (the hour its input data comes from). To get a curve of the next 24 hours, the Alert and Report agents need forecasts from the last 24 origins.

Before Day 16, they took the last 24 feature **rows**: `make_forecast(features, n_origins=24)`. That is only correct when no hour is missing and the newest row is the current hour.

- **With a gap**, the last 24 rows reach back to before the gap, so many "forecasts" target hours that have already passed. On 2026-12-06, 23 of the 24 origins were from 2026-12-03/04, so most alerts described past hours.
- **When the data stops updating**, the agents kept publishing alerts and reports from old data. The "Now:" line in the report showed the last row, however old.

## The fix: `forecast.future_curve(features, champions, now)`

1. **Freshness.** If the newest feature row is more than **3 hours** old (`MAX_AGE_HOURS`), it returns `stale_data` and an empty curve.
2. **Origins by time.** It uses every feature hour in `(now − 24h, now]`. A row stamped after `now` (clock skew) is never used.
3. **Future targets only.** Each origin forecasts origin + 24h. Rows with `target_time <= now` are dropped, so every remaining target is in `(now, now + 24h]`.
4. **Coverage.** It counts the distinct future target hours. Fewer than **18 of 24** (`MIN_FUTURE_HOURS`) returns `low_coverage`.
5. It returns `(curve, status)`. `status` holds `ok`, `reason`, `age_hours`, `future_hours` and the limits.

## How the agents use it

- `alert_agent.curve_usable(status, logger, agent)`:
  - logs `forecast_curve_ok`, `skipped_stale_data` or `skipped_low_coverage` to the decision log;
  - prints a clear warning;
  - when the curve is not usable, the agent **publishes nothing** (no alerts, no report) and only flushes its logs.
- **Alert Agent** (`main`): the rules run on the future-only curve.
- **Report Agent** (`main`):
  - The current-weather line comes from `forecast.current_conditions(features, now)`. That is the newest row within 3 hours whose reported values (temp, humidity, AQI, wind, UV) were **not imputed**. The line says when the data is from: `Now (latest data, Fri 22:00 Pakistan time): ...`. If no such row exists, the line is left out.
  - When coverage is below 24 hours, the facts say "The forecast covers N of the next 24 hours (some hours are missing)." That number is part of the facts, so the LLM may use it and the number check still passes.
- `weather_reports` and `alerts` keep their existing columns. No feature group schema or version changed.

## Why these limits

- **3 hours of freshness:** this matches the existing staleness warning in `run_forecast.py`. It also tolerates one or two missed hourly runs, which the `fill_gaps` step in the hourly workflow (Day 22) repairs.
- **18 of 24 hours of coverage:** a curve with up to 6 missing hours still shows the day's shape (the morning AQI peak, the afternoon temperature maximum). With fewer hours, the "worst hour" rules could miss a hazard.

## Tests (`python -m src.forecast.forecast_test`, `alert_test`, `report_test`)

- Fresh data gives 24 future hours, all after `now`, from now + 1h to now + 24h.
- **A regression check for the old bug:** with a 20-hour gap, `make_forecast(n_origins=24)` produces past targets. `future_curve` produces none and reports `low_coverage` (10 hours).
- Stale data (4 h old) gives `stale_data` and an empty curve. Exactly 3 h is still fresh, with 21 future hours.
- A future-stamped row is not used as an origin.
- `current_conditions` skips an imputed newest row, and returns `None` when the data is too old.
- `curve_usable` logs the three decisions. The report facts carry the observation time and the coverage note.
