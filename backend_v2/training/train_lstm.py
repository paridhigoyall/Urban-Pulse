"""
Urban Pulse v2
LSTM Traffic Density Predictor Training

Responsibilities
----------------
• PyTorch LSTM Model definition
• Sequence dataset training loop
• Early stopping & model checkpoint saving to models/traffic_lstm.pt

Author: Urban Pulse v2
"""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim

from backend_v2.config import config
from backend_v2.training.dataset import get_density_dataloader


class TrafficLSTM(nn.Module):

    def __init__(self, input_dim=1, hidden_dim=64, num_layers=2, output_dim=1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        out, _ = self.lstm(x)
        # Take last time step
        out = self.fc(out[:, -1, :])
        return out


def train_lstm(epochs=15, lr=0.001, hidden_dim=64, seq_length=15, batch_size=32):
    print(f"\n[Train LSTM] Training Traffic Density Predictor ({epochs} epochs)...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TrafficLSTM(input_dim=1, hidden_dim=hidden_dim, num_layers=2, output_dim=1).to(device)

    dataloader = get_density_dataloader(batch_size=batch_size, seq_length=seq_length, samples=800)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for X_batch, y_batch in dataloader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(X_batch)

        avg_loss = total_loss / len(dataloader.dataset)
        if epoch % 5 == 0 or epoch == epochs:
            print(f"  Epoch {epoch:2d}/{epochs} - Loss (MSE): {avg_loss:.6f}")

    # Save Checkpoint
    out_file = config.MODELS_DIR / "traffic_lstm.pt"
    torch.save(model.state_dict(), out_file)
    print(f"[Train LSTM] Saved trained LSTM model to: {out_file}\n")
    return model


def main():
    parser = argparse.ArgumentParser(description="Urban Pulse v2 LSTM Predictor Trainer")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")

    args = parser.parse_args()
    train_lstm(epochs=args.epochs, lr=args.lr)


if __name__ == "__main__":
    main()
