"""Exploratory data analysis (EDA) for the forecast metrics.

Run:  python -m src.eda.run_eda
Output: charts in docs/eda/ and a summary in docs/eda_summary.md
Hour-of-day charts use Pakistan time (UTC+5).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, adfuller

from src.features.targets import RAIN_THRESHOLD_MM

OUT = Path("docs/eda")
LOCAL_TZ = "Asia/Karachi"

METRICS = {
    "temp": ("Temperature", "°C"),
    "humidity": ("Humidity", "%"),
    "precip": ("Precipitation", "mm per hour"),
    "wind_speed": ("Wind speed", "m/s"),
    "wind_dir": ("Wind direction", "degrees"),
    "uv_index": ("UV index", "index"),
    "aqi": ("AQI (US)", "index"),
}

AQI_LABELS = ["Good", "Moderate", "Unhealthy (sensitive)", "Unhealthy", "Very unhealthy", "Hazardous"]
AQI_EDGES = [-1, 50, 100, 150, 200, 300, 1000]


# ---------- loading ----------
def load_data():
    try:
        from src.features.targets import load_features
        df = load_features()
        print(f"[INFO] Loaded {len(df)} rows from Hopsworks")
    except Exception as error:
        print(f"[WARNING] Hopsworks read failed ({error}). Using data/backfill_features.csv")
        df = pd.read_csv("data/backfill_features.csv", index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    local = df.index.tz_convert(LOCAL_TZ)
    df["local_hour"] = local.hour
    df["local_month"] = local.month
    return df


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=110)
    plt.close(fig)
    print(f"[OK] saved docs/eda/{name}.png")


# ---------- charts ----------
def plot_overview(df, col, title, unit):
    s = df[col]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))

    ax[0, 0].plot(s.index, s, lw=0.4, alpha=0.6, label="hourly")
    ax[0, 0].plot(s.index, s.rolling(24 * 7, min_periods=24).mean(), lw=1.5, color="red", label="7-day mean")
    ax[0, 0].set_title(f"{title} over time")
    ax[0, 0].set_ylabel(unit)
    ax[0, 0].legend()

    ax[0, 1].hist(s.dropna(), bins=50)
    ax[0, 1].set_title(f"{title}: distribution")
    ax[0, 1].set_xlabel(unit)

    g = s.groupby(df["local_hour"])
    mean = g.mean()
    ax[1, 0].plot(mean.index, mean.values, marker="o")
    ax[1, 0].fill_between(mean.index, g.quantile(0.25), g.quantile(0.75), alpha=0.25)
    ax[1, 0].set_title("Average by hour of day (Pakistan time, band = middle 50%)")
    ax[1, 0].set_xlabel("hour")

    months = sorted(df["local_month"].unique())
    ax[1, 1].boxplot([s[df["local_month"] == m].dropna() for m in months], showfliers=False)
    ax[1, 1].set_xticklabels(months)
    ax[1, 1].set_title("By month")
    ax[1, 1].set_xlabel("month number")

    save(fig, f"eda_{col}_overview")


def plot_precip(df):
    s = df["precip"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))

    daily = s.resample("D").sum()
    ax[0, 0].bar(daily.index, daily.values, width=1.0)
    ax[0, 0].set_title("Daily rainfall total")
    ax[0, 0].set_ylabel("mm per day")

    wet = s[s > RAIN_THRESHOLD_MM]
    ax[0, 1].hist(wet, bins=40)
    ax[0, 1].set_yscale("log")
    ax[0, 1].set_title("Hourly amount, rainy hours only (log scale)")
    ax[0, 1].set_xlabel("mm per hour")

    by_hour = (s > RAIN_THRESHOLD_MM).astype(float).groupby(df["local_hour"]).mean() * 100
    ax[1, 0].bar(by_hour.index, by_hour.values)
    ax[1, 0].set_title("Share of hours with rain, by hour of day (Pakistan time)")
    ax[1, 0].set_ylabel("%")

    monthly = s.groupby(df["local_month"]).sum()
    ax[1, 1].bar(monthly.index.astype(str), monthly.values)
    ax[1, 1].set_title("Total rainfall by month")
    ax[1, 1].set_ylabel("mm")

    save(fig, "eda_precip_overview")


def plot_wind_dir(df):
    fig = plt.figure(figsize=(13, 5))

    rose = fig.add_subplot(121, projection="polar")
    counts, edges = np.histogram(np.deg2rad(df["wind_dir"].dropna()), bins=np.linspace(0, 2 * np.pi, 17))
    rose.bar(edges[:-1], counts, width=2 * np.pi / 16, align="edge")
    rose.set_theta_zero_location("N")
    rose.set_theta_direction(-1)
    rose.set_title("Wind rose (where wind comes from)")

    ax = fig.add_subplot(122)
    sin_mean = df["wind_dir_sin"].groupby(df["local_hour"]).mean()
    cos_mean = df["wind_dir_cos"].groupby(df["local_hour"]).mean()
    direction = np.degrees(np.arctan2(sin_mean, cos_mean)) % 360
    ax.plot(direction.index, direction.values, marker="o")
    ax.set_title("Typical direction by hour of day (Pakistan time)")
    ax.set_ylabel("degrees (0 = north, 90 = east)")
    ax.set_xlabel("hour")

    save(fig, "eda_wind_dir_overview")


def plot_autocorr(s, title, name):
    s = s.dropna()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))

    values = acf(s, nlags=72, fft=True)
    ax[0].bar(range(len(values)), values)
    ax[0].axvline(24, color="red", ls="--", label="24 hours")
    ax[0].set_title(f"{title}: autocorrelation")
    ax[0].set_xlabel("lag (hours)")
    ax[0].legend()

    lagged = s.shift(24, freq="h").reindex(s.index)
    ok = lagged.notna()
    sample = s[ok].sample(min(2000, int(ok.sum())), random_state=0)
    ax[1].scatter(lagged[sample.index], sample, s=5, alpha=0.4)
    r = np.corrcoef(lagged[ok], s[ok])[0, 1]
    ax[1].set_title(f"{title}: now vs 24 hours earlier (correlation {r:.2f})")
    ax[1].set_xlabel("value 24 hours earlier")
    ax[1].set_ylabel("value now")

    save(fig, f"eda_{name}_autocorr")


def plot_correlation(df):
    cols = ["temp", "humidity", "precip", "wind_speed", "wind_dir_sin", "wind_dir_cos", "uv_index", "aqi"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    ax.set_title("Correlation between metrics")
    save(fig, "eda_correlation")


def aqi_shares(s):
    return pd.cut(s.dropna(), AQI_EDGES, labels=AQI_LABELS).value_counts(normalize=True).reindex(AQI_LABELS) * 100


def plot_aqi_categories(df):
    shares = aqi_shares(df["aqi"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(range(len(shares)), shares.values)
    ax.set_xticks(range(len(shares)))
    ax.set_xticklabels(shares.index, rotation=25, ha="right")
    ax.set_ylabel("% of hours")
    ax.set_title("How often each AQI health category happens")
    save(fig, "eda_aqi_categories")


# ---------- numbers ----------
def naive_scores(s, circular=False):
    """Baseline: predict the value from 24 hours ago."""
    pred = s.shift(24, freq="h").reindex(s.index)
    ok = pred.notna() & s.notna()
    y, p = s[ok], pred[ok]
    err = y - p
    if circular:
        err = (err + 180) % 360 - 180
    r2 = None if circular else float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return float(np.sqrt((err ** 2).mean())), float(err.abs().mean()), r2


def adf_p(s):
    try:
        return float(adfuller(s.dropna(), maxlag=24, autolag="AIC")[1])
    except Exception:
        return None


def extreme_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    if iqr == 0:
        return None  # mostly-zero series (rain): the rule does not apply
    return int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum())


def fmt(x, digits=2):
    return "n/a" if x is None else f"{x:.{digits}f}"


def write_summary(df):
    lines = [
        "# EDA summary (auto-generated)", "",
        f"Data: {len(df)} hourly rows, {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d} (UTC). "
        "Hour-of-day results use Pakistan time (UTC+5).", "",
        "## Statistics and the naive baseline (value from 24 hours ago)", "",
        "| Metric | Mean | Std | Min | Median | Max | Imputed % | Extreme outliers | ADF p-value | Naive RMSE | Naive MAE | Naive R2 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    findings = []
    for col, (title, unit) in METRICS.items():
        s = df[col]
        circular = col == "wind_dir"
        rmse, mae, r2 = naive_scores(s, circular=circular)
        p = adf_p(df["wind_dir_sin"] if circular else s)
        lines.append(
            f"| {title} ({unit}) | {fmt(s.mean())} | {fmt(s.std())} | {fmt(s.min())} | {fmt(s.median())} | "
            f"{fmt(s.max())} | {fmt(df[f'{col}_imputed'].mean() * 100)} | {extreme_outliers(s) if not circular else 'n/a'} | "
            f"{fmt(p, 4)} | {fmt(rmse)} | {fmt(mae)} | {fmt(r2)} |"
        )
        if not circular:
            by_hour = s.groupby(df["local_hour"]).mean()
            by_month = s.groupby(df["local_month"]).mean()
            findings.append(
                f"- {title}: highest on average at {by_hour.idxmax()}:00 and lowest at {by_hour.idxmin()}:00 "
                f"(Pakistan time); highest month = {by_month.idxmax()}, lowest month = {by_month.idxmin()}."
            )

    rain_share = (df["precip"] > RAIN_THRESHOLD_MM).mean() * 100
    shares = aqi_shares(df["aqi"])
    findings += [
        f"- Rain: only {rain_share:.1f}% of hours have rain above {RAIN_THRESHOLD_MM} mm, so the rain-probability target is imbalanced.",
        f"- AQI: {shares[['Unhealthy', 'Very unhealthy', 'Hazardous']].sum():.1f}% of hours are Unhealthy or worse (AQI above 150); "
        f"{shares[['Unhealthy (sensitive)', 'Unhealthy', 'Very unhealthy', 'Hazardous']].sum():.1f}% are above 100.",
    ]
    lines += ["", "ADF p-value below 0.05 suggests the series is stationary. Naive R2 can be negative: that means "
              "'same as yesterday' is worse than predicting the average.",
              "", "## Quick findings", ""] + findings
    Path("docs").mkdir(exist_ok=True)
    Path("docs/eda_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    df = load_data()
    for col, (title, unit) in METRICS.items():
        if col == "precip":
            plot_precip(df)
        elif col == "wind_dir":
            plot_wind_dir(df)
        else:
            plot_overview(df, col, title, unit)
        series = df["wind_dir_sin"] if col == "wind_dir" else df[col]
        plot_autocorr(series, title if col != "wind_dir" else "Wind direction (north-south part)", col)
    plot_correlation(df)
    plot_aqi_categories(df)
    write_summary(df)


if __name__ == "__main__":
    main()