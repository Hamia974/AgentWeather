"""Checks for the LSTM: window alignment, gaps, output shape, and that it can learn."""
import numpy as np
import torch

from src.training.train_lstm import LSTMForecaster, N_LEVELS, build_windows, fit

# Windows end exactly at the forecast origin
values = np.arange(100, dtype=np.float32)[:, None]
windows, complete = build_windows(values, 48)
assert windows.shape == (53, 48, 1)
assert windows[0, 0, 0] == 0 and windows[0, -1, 0] == 47
assert windows[10, -1, 0] == 57

# A missing hour invalidates every window that contains it
gap = values.copy()
gap[60] = np.nan
_, complete = build_windows(gap, 48)
assert complete[12] and not complete[13] and not complete[52]

# Output shape: 8 changes + 1 rain logit
model = LSTMForecaster(5, N_LEVELS + 1)
assert model(torch.zeros(4, 48, 5)).shape == (4, N_LEVELS + 1)

# The network can learn a simple rule (loss goes down)
rng = np.random.default_rng(0)
X = rng.normal(size=(600, 48, 5)).astype(np.float32)
Y = np.zeros((600, N_LEVELS + 1), dtype=np.float32)
Y[:, :N_LEVELS] = X[:, -1, :1]
Y[:, N_LEVELS] = (X[:, -1, 0] > 0).astype(np.float32)
_, history, _ = fit(X[:450], Y[:450], X[450:], Y[450:], epochs=8, patience=8)
assert history[-1][0] < history[0][0], "training loss did not go down"

print("All LSTM checks passed.")