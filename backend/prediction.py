"""
Urban Pulse - Improved Traffic Density Predictor
Paper shortcoming addressed:
  "The five-frame moving-average predictor … is slow to respond to sudden surges."

Fix: Replace moving average with a lightweight LSTM that learns
     intersection-specific temporal patterns and reacts faster to spikes.
"""

import numpy as np
import torch
import torch.nn as nn
from collections import deque


# ─────────────────────────────────────────────
# LSTM Model
# ─────────────────────────────────────────────
class DensityLSTM(nn.Module):
    """
    Single-layer LSTM → 1-step-ahead density forecast.

    Input  : (batch, seq_len, 1)   – normalised density history
    Output : (batch, 1)            – predicted next density
    """

    def __init__(self, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden,
                            num_layers=layers, batch_first=True,
                            dropout=0.2)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])          # last time-step only


# ─────────────────────────────────────────────
# Predictor wrapper
# ─────────────────────────────────────────────
class TrafficPredictor:
    """
    Online density predictor with LSTM backbone.

    Falls back to a 5-frame moving average (paper baseline) when the
    LSTM has not yet been warmed up (< seq_len observations).
    """

    SEQ_LEN   = 15            # ~11 s at 4 fps  (paper used 5 frames / 7.5 s)
    MAX_DENSITY = 100.0       # normalisation constant

    def __init__(self, model_path: str | None = None,
                 device: str = "cpu"):
        self.device  = device
        self.history = deque(maxlen=self.SEQ_LEN)
        self.model   = DensityLSTM().to(device)
        self.model.eval()

        if model_path:
            state = torch.load(model_path, map_location=device)
            self.model.load_state_dict(state)
            print(f"[Predictor] Loaded LSTM weights from {model_path}")
        else:
            print("[Predictor] Using untrained LSTM – run train() first "
                  "or rely on moving-average fallback.")

    # ── public interface ────────────────────────
    def update(self, density: float) -> float:
        """
        Push a new density observation and return the next-step prediction.

        Parameters
        ----------
        density : raw vehicle density (vehicles / m²  × scaling factor)

        Returns
        -------
        predicted density (float)
        """
        self.history.append(density)

        if len(self.history) < self.SEQ_LEN:
            return self._moving_average()

        return self._lstm_predict()

    # ── internals ──────────────────────────────
    def _moving_average(self) -> float:
        return float(np.mean(self.history))

    def _lstm_predict(self) -> float:
        seq = np.array(self.history, dtype=np.float32) / self.MAX_DENSITY
        x   = torch.tensor(seq).unsqueeze(0).unsqueeze(-1).to(self.device)
        with torch.no_grad():
            pred = self.model(x).item()
        return max(0.0, pred * self.MAX_DENSITY)

    # ── training helper ─────────────────────────
    def train(self, density_series: list[float],
              epochs: int = 50, lr: float = 1e-3,
              save_path: str = "lstm_density.pt"):
        """
        Supervised training on a recorded density time-series.

        density_series : list of density values (chronological)
        """
        self.model.train()
        optimiser = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        series    = np.array(density_series, dtype=np.float32) / self.MAX_DENSITY

        # Build sliding windows
        X, y = [], []
        for i in range(len(series) - self.SEQ_LEN):
            X.append(series[i: i + self.SEQ_LEN])
            y.append(series[i + self.SEQ_LEN])

        X = torch.tensor(np.array(X)).unsqueeze(-1).to(self.device)  # (N, S, 1)
        y = torch.tensor(np.array(y)).unsqueeze(-1).to(self.device)  # (N, 1)

        for epoch in range(epochs):
            optimiser.zero_grad()
            preds = self.model(X)
            loss  = criterion(preds, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimiser.step()
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs}  loss={loss.item():.6f}")

        torch.save(self.model.state_dict(), save_path)
        self.model.eval()
        print(f"[Predictor] Model saved → {save_path}")