"""Deep baseline: a 2-layer MC-Dropout LSTM with a direct multi-output head.

Predicts all H=36 months in one forward pass from a linear head over the
final LSTM hidden state, rather than rolling the model forward one step at a
time and feeding each prediction back in -- the standard fix for
autoregressive compounding error on a short series. The tradeoff: the model
can't condition month 20's forecast on its own month 19 forecast, only on
the fixed 36-month input window.

Input channels per time step: z-scored ppm (using the training set's own
mean/std) plus sin/cos-of-month-of-year -- the seasonal cycle handed to the
model explicitly as two extra input channels, on top of whatever the LSTM
itself can learn from the raw sequence. That's a deliberate crutch: with
~380-400 overlapping 36-month training windows carved from one ~466-month
series, there usually isn't enough data for a small LSTM to discover a
reliable 12-month periodicity unaided, so the seasonal signal is fed in
directly rather than hoped for.

Uncertainty comes from MC-Dropout (Gal & Ghahramani 2016): dropout is left
*active* at inference (the model stays in `.train()` mode, never `.eval()`,
during the MC forward passes) and T=200 stochastic forward passes are
sampled per forecast call, giving a distribution over predictions instead of
one point estimate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

WINDOW = 36
HORIZON = 36
HIDDEN_SIZE = 32
NUM_LAYERS = 2
DROPOUT = 0.2
MC_PASSES = 200


class _LSTMNet(nn.Module):
    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        horizon: int = HORIZON,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True,
        )
        # a second, explicit dropout after the LSTM's own final hidden state:
        # with num_layers=2, nn.LSTM's internal dropout only fires once (on
        # the single inter-layer connection), which gives MC-Dropout fairly
        # little stochasticity to sample from at inference; this adds more.
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]  # (batch, hidden_size), final layer's final step
        last_hidden = self.dropout(last_hidden)
        return self.head(last_hidden)  # (batch, horizon)


def _month_sin_cos(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    month = index.month.values.astype(float)
    return np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)


def _make_windows(
    z: np.ndarray, sin: np.ndarray, cos: np.ndarray, window: int, horizon: int
) -> tuple[np.ndarray, np.ndarray]:
    n = len(z)
    n_windows = n - window - horizon + 1
    if n_windows < 1:
        raise ValueError(
            f"series of length {n} is too short for window={window} + horizon={horizon}"
        )
    X = np.zeros((n_windows, window, 3), dtype=np.float32)
    y = np.zeros((n_windows, horizon), dtype=np.float32)
    for i in range(n_windows):
        X[i, :, 0] = z[i : i + window]
        X[i, :, 1] = sin[i : i + window]
        X[i, :, 2] = cos[i : i + window]
        y[i, :] = z[i + window : i + window + horizon]
    return X, y


class LSTMForecaster:
    """A 2-layer MC-Dropout LSTM forecasting H=36 months directly."""

    def __init__(
        self,
        window: int = WINDOW,
        horizon: int = HORIZON,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        lr: float = 1e-3,
        max_epochs: int = 2000,
        patience: int = 150,
        val_frac: float = 0.15,
        mc_passes: int = MC_PASSES,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.window = window
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_frac = val_frac
        self.mc_passes = mc_passes
        self.seed = seed
        self.device = torch.device(device)

        self.model: _LSTMNet | None = None
        self.z_mean: float | None = None
        self.z_std: float | None = None
        self.tail_values: np.ndarray | None = None
        self.tail_index: pd.DatetimeIndex | None = None
        self.n_train_windows: int | None = None
        self.epochs_trained: int | None = None
        self.final_train_loss: float | None = None
        self.final_val_loss: float | None = None

    def fit(self, train: pd.Series) -> "LSTMForecaster":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        values = train.values.astype(float)
        self.z_mean = float(values.mean())
        self.z_std = float(values.std())
        z = (values - self.z_mean) / self.z_std
        sin, cos = _month_sin_cos(train.index)

        X, y = _make_windows(z, sin, cos, self.window, self.horizon)
        self.n_train_windows = len(X)

        n_val = max(1, int(len(X) * self.val_frac))
        X_train, y_train = X[:-n_val], y[:-n_val]
        X_val, y_val = X[-n_val:], y[-n_val:]

        Xt = torch.tensor(X_train, device=self.device)
        yt = torch.tensor(y_train, device=self.device)
        Xv = torch.tensor(X_val, device=self.device)
        yv = torch.tensor(y_val, device=self.device)

        self.model = _LSTMNet(
            input_size=3,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            horizon=self.horizon,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        epochs_no_improve = 0

        for epoch in range(self.max_epochs):
            self.model.train()
            optimizer.zero_grad()
            pred = self.model(Xt)
            train_loss = loss_fn(pred, yt)
            train_loss.backward()
            optimizer.step()

            self.model.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model(Xv), yv).item()

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= self.patience:
                self.epochs_trained = epoch + 1
                break
        else:
            self.epochs_trained = self.max_epochs

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.final_train_loss = float(train_loss.item())
        self.final_val_loss = float(best_val)

        # tail needed to build the input window for forecasting from the
        # point training data ends
        self.tail_values = values[-self.window :]
        self.tail_index = train.index[-self.window :]
        return self

    def forecast(self, horizon: int | None = None, mc_passes: int | None = None) -> pd.DataFrame:
        """Return point/lower_90/upper_90 from the 5th/95th percentile of
        T MC-Dropout forward passes (dropout left active at inference).
        `horizon` must be <= the model's trained horizon (36); this model
        cannot extrapolate past that without retraining.
        """
        if self.model is None:
            raise RuntimeError("call fit() before forecast()")
        horizon = horizon or self.horizon
        if horizon > self.horizon:
            raise ValueError(
                f"requested horizon {horizon} exceeds trained horizon {self.horizon}"
            )
        mc_passes = mc_passes or self.mc_passes

        z_tail = (self.tail_values - self.z_mean) / self.z_std
        sin, cos = _month_sin_cos(self.tail_index)
        x = np.stack([z_tail, sin, cos], axis=-1).astype(np.float32)
        x_t = torch.tensor(x[None, :, :], device=self.device)

        torch.manual_seed(self.seed)
        self.model.train()  # keep dropout active -- this is MC-Dropout's whole trick
        samples = np.zeros((mc_passes, self.horizon), dtype=np.float64)
        with torch.no_grad():
            for i in range(mc_passes):
                pred_z = self.model(x_t).cpu().numpy()[0]
                samples[i] = pred_z * self.z_std + self.z_mean

        samples = samples[:, :horizon]
        future_dates = pd.date_range(
            self.tail_index[-1] + pd.DateOffset(months=1), periods=horizon, freq="MS"
        )
        out = pd.DataFrame(
            {
                "point": samples.mean(axis=0),
                "lower_90": np.quantile(samples, 0.05, axis=0),
                "upper_90": np.quantile(samples, 0.95, axis=0),
                # separate 10th/50th/90th percentiles of the same MC-Dropout
                # samples, for pinball loss -- not reused from lower_90/upper_90
                "q10": np.quantile(samples, 0.10, axis=0),
                "q50": np.quantile(samples, 0.50, axis=0),
                "q90": np.quantile(samples, 0.90, axis=0),
            },
            index=future_dates,
        )
        out.index.name = "date"
        return out

    def save(self, path: str | Path) -> None:
        if self.model is None:
            raise RuntimeError("nothing fitted to save")
        payload: dict[str, Any] = {
            "state_dict": self.model.state_dict(),
            "window": self.window,
            "horizon": self.horizon,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "mc_passes": self.mc_passes,
            "seed": self.seed,
            "z_mean": self.z_mean,
            "z_std": self.z_std,
            "tail_values": self.tail_values,
            "tail_index": [str(d) for d in self.tail_index],
            "n_train_windows": self.n_train_windows,
            "epochs_trained": self.epochs_trained,
            "final_train_loss": self.final_train_loss,
            "final_val_loss": self.final_val_loss,
        }
        torch.save(payload, str(path))

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "LSTMForecaster":
        payload = torch.load(str(path), map_location=device, weights_only=False)
        obj = cls(
            window=payload["window"],
            horizon=payload["horizon"],
            hidden_size=payload["hidden_size"],
            num_layers=payload["num_layers"],
            dropout=payload["dropout"],
            mc_passes=payload["mc_passes"],
            seed=payload["seed"],
            device=device,
        )
        obj.model = _LSTMNet(
            input_size=3,
            hidden_size=obj.hidden_size,
            num_layers=obj.num_layers,
            dropout=obj.dropout,
            horizon=obj.horizon,
        ).to(obj.device)
        obj.model.load_state_dict(payload["state_dict"])
        obj.z_mean = payload["z_mean"]
        obj.z_std = payload["z_std"]
        obj.tail_values = payload["tail_values"]
        obj.tail_index = pd.DatetimeIndex(payload["tail_index"])
        obj.n_train_windows = payload["n_train_windows"]
        obj.epochs_trained = payload["epochs_trained"]
        obj.final_train_loss = payload["final_train_loss"]
        obj.final_val_loss = payload["final_val_loss"]
        return obj
