"""Day 9: LSTM (deep learning model family), built with PyTorch.

One multi-output LSTM reads the last SEQ_LEN hours and predicts, 24 hours ahead:
- the CHANGE from the current value for temp, humidity, wind speed, precipitation,
  UV, AQI and wind direction (sin and cos). Forecast = current value + change.
- the rain probability (a classification output).

Early stopping uses the LAST part of the training data, never the validation
period, so the validation score stays honest.

Run:  python -m src.training.train_lstm --offline
"""
import argparse
import copy
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.data import CORE_METRICS, load_training_data, time_split
from src.training.scoring import (
    METRIC_ORDER, clip_predictions, load_predictions, save_predictions, score_all, write_results,
)

SEQ_LEN = 48                                  # hours of history the LSTM sees
HIDDEN, LAYERS, DROPOUT = 64, 2, 0.2
LEVEL_NAMES = CORE_METRICS + ["wind_dir_sin", "wind_dir_cos"]
N_LEVELS = len(LEVEL_NAMES)
SEQ_FEATURES = CORE_METRICS + ["wind_dir_sin", "wind_dir_cos", "hour_sin", "hour_cos"]
TARGET_COLS = [f"target_{name}_24h" for name in LEVEL_NAMES]
MODELS_DIR = Path("models")


# ---------- data preparation ----------
def build_windows(features, seq_len):
    """features: (N, F) array of consecutive hourly rows (NaN = missing hour).
    Returns windows (N-seq_len+1, seq_len, F) and a flag telling which windows are complete.
    Window k covers rows k .. k+seq_len-1, so its forecast origin is row k+seq_len-1."""
    from numpy.lib.stride_tricks import sliding_window_view

    windows = sliding_window_view(features, seq_len, axis=0).transpose(0, 2, 1)
    complete = ~np.isnan(windows).any(axis=(1, 2))
    return windows, complete


def make_set(frame, windows, complete, grid_index, seq_len):
    """Pick the windows for the origins in `frame` and compute the targets."""
    now = frame[LEVEL_NAMES].to_numpy(float)
    delta = frame[TARGET_COLS].to_numpy(float) - now          # change over the next 24h
    rain = frame["target_rain_24h"].to_numpy(float)

    k = grid_index.get_indexer(frame.index) - (seq_len - 1)   # window number of each origin
    ok = k >= 0
    ok &= complete[np.where(ok, k, 0)]
    ok &= ~np.isnan(delta).any(axis=1) & ~np.isnan(rain)

    X = windows[k[ok]].astype(np.float32)
    return frame.index[ok], X, now[ok], delta[ok], rain[ok]


# ---------- model ----------
class LSTMForecaster(nn.Module):
    def __init__(self, n_features, n_outputs, hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, n_outputs))

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :])  # use the last hour's summary


def loss_fn(pred, y):
    """Scaled changes -> mean squared error. Rain -> binary cross-entropy."""
    mse = nn.functional.mse_loss(pred[:, :N_LEVELS], y[:, :N_LEVELS])
    bce = nn.functional.binary_cross_entropy_with_logits(pred[:, N_LEVELS], y[:, N_LEVELS])
    return mse + bce


def predict_raw(model, X, batch_size=1024):
    model.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            parts.append(model(torch.from_numpy(X[i:i + batch_size])).numpy())
    return np.concatenate(parts)


def stop_loss(model, X, Y):
    raw = torch.from_numpy(predict_raw(model, X))
    return float(loss_fn(raw, torch.from_numpy(Y)))


def fit(X_fit, Y_fit, X_stop, Y_stop, epochs=40, patience=6, batch_size=128, lr=1e-3):
    model = LSTMForecaster(X_fit.shape[2], Y_fit.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(Y_fit)),
                        batch_size=batch_size, shuffle=True)
    best_loss, best_state, bad_epochs, history = float("inf"), None, 0, []

    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(xb)
        train_loss = total / len(X_fit)
        val_loss = stop_loss(model, X_stop, Y_stop)
        history.append((train_loss, val_loss))
        print(f"epoch {epoch:02d} | train loss {train_loss:.4f} | stop-set loss {val_loss:.4f} "
              f"| {time.time() - started:.0f}s")

        if val_loss < best_loss - 1e-4:
            best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[INFO] Early stopping: no improvement for {patience} epochs")
                break

    model.load_state_dict(best_state)
    return model, history, best_loss


def to_predictions(raw, now, delta_mean, delta_std, index):
    """Network output -> forecasts in real units."""
    levels = now + raw[:, :N_LEVELS] * delta_std + delta_mean
    pred = pd.DataFrame(levels, index=index, columns=LEVEL_NAMES)
    pred["rain_prob"] = 1 / (1 + np.exp(-raw[:, N_LEVELS]))
    return clip_predictions(pred)


# ---------- comparison ----------
def compare_all(val, lstm_pred, info_extra=""):
    origins = lstm_pred.index
    try:
        origins = load_predictions("sarimax").index  # same origins as SARIMAX = fair comparison
    except FileNotFoundError:
        print("[WARNING] No SARIMAX predictions found. Comparing on all LSTM origins.")
    origins = origins.intersection(val.index)

    results = {}
    for name in ("naive", "ridge", "random_forest", "sarimax"):
        try:
            results[name] = score_all(val, load_predictions(name).reindex(origins))
        except FileNotFoundError:
            print(f"[WARNING] No predictions for '{name}', skipping it.")
    results["lstm"] = score_all(val, lstm_pred.reindex(origins))

    wins = {name: 0 for name in results}
    for metric in METRIC_ORDER:
        have = {k: v[metric]["rmse"] for k, v in results.items() if metric in v}
        if have:
            wins[min(have, key=have.get)] += 1
    extra = ["", "## Number of metrics where each model has the lowest RMSE", ""]
    extra += [f"- {name}: {count}" for name, count in wins.items()]
    info = (f"Compared on {len(origins)} forecast origins in the validation period "
            f"{val.index.min():%Y-%m-%d} to {val.index.max():%Y-%m-%d}. {info_extra}")
    write_results(results, "docs/model_comparison.md",
                  "Model comparison: naive vs Ridge vs Random Forest vs SARIMAX vs LSTM", info, extra)
    return results


def save_curve(history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([h[0] for h in history], label="training loss")
    ax.plot([h[1] for h in history], label="stop-set loss (end of training period)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("LSTM training curve")
    ax.legend()
    fig.tight_layout()
    Path("docs").mkdir(exist_ok=True)
    fig.savefig("docs/lstm_training_curve.png", dpi=110)
    plt.close(fig)


def main(offline=False, epochs=40, seq_len=SEQ_LEN, patience=6):
    torch.manual_seed(42)
    np.random.seed(42)

    data = load_training_data(offline)
    train, val = time_split(data)
    grid = data.asfreq("h")  # complete hourly grid, NaN where an hour is missing

    # Scale inputs with statistics from the training period only
    mean = train[SEQ_FEATURES].mean()
    std = train[SEQ_FEATURES].std().replace(0, 1.0)
    scaled = ((grid[SEQ_FEATURES] - mean) / std).to_numpy(dtype=np.float32)
    windows, complete = build_windows(scaled, seq_len)

    _, X_tr, now_tr, delta_tr, rain_tr = make_set(train, windows, complete, grid.index, seq_len)
    val_index, X_va, now_va, _, _ = make_set(val, windows, complete, grid.index, seq_len)

    delta_mean = delta_tr.mean(axis=0)
    delta_std = np.where(delta_tr.std(axis=0) == 0, 1.0, delta_tr.std(axis=0))
    Y_tr = np.hstack([(delta_tr - delta_mean) / delta_std, rain_tr[:, None]]).astype(np.float32)

    # Early-stopping set = the last 15% of training windows (with a 24h gap before it)
    n = len(X_tr)
    cut = n - max(int(n * 0.15), 1)
    X_fit, Y_fit = X_tr[:cut - 24], Y_tr[:cut - 24]
    X_stop, Y_stop = X_tr[cut:], Y_tr[cut:]
    print(f"[INFO] windows: train {len(X_fit)}, early-stopping {len(X_stop)}, validation {len(X_va)} "
          f"(each {seq_len}h x {len(SEQ_FEATURES)} features)")

    model, history, best_loss = fit(X_fit, Y_fit, X_stop, Y_stop, epochs=epochs, patience=patience)

    pred = to_predictions(predict_raw(model, X_va), now_va, delta_mean, delta_std, val_index)
    save_predictions("lstm", pred)

    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / "lstm_weights.pt")
    joblib.dump({
        "seq_len": seq_len, "features": SEQ_FEATURES, "level_names": LEVEL_NAMES,
        "feature_mean": mean.tolist(), "feature_std": std.tolist(),
        "delta_mean": delta_mean.tolist(), "delta_std": delta_std.tolist(),
        "hidden": HIDDEN, "layers": LAYERS, "dropout": DROPOUT,
    }, MODELS_DIR / "lstm_meta.joblib")

    save_curve(history)
    n_params = sum(p.numel() for p in model.parameters())
    compare_all(val, pred, f"LSTM: {n_params} parameters, {len(history)} epochs, best stop-set loss {best_loss:.3f}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="use cached local data")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--patience", type=int, default=6)
    args = parser.parse_args()
    main(args.offline, args.epochs, args.seq_len, args.patience)