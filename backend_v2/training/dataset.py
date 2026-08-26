"""
Urban Pulse v2
Training Dataset Utilities

Responsibilities
----------------
• Load YOLO annotation files
• Generate synthetic/sequence traffic density dataset for LSTM training
• PyTorch Dataset wrapper for time-series traffic density sequences

Author: Urban Pulse v2
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def generate_synthetic_density_data(samples=1000, seq_length=15):
    """
    Generate synthetic traffic density time series for model training/testing.
    Returns (X, y) where:
    X: shape (samples, seq_length, 1)
    y: shape (samples, 1)
    """
    np.random.seed(42)
    t = np.linspace(0, 100, samples + seq_length + 1)
    # Traffic wave + noise
    series = 0.15 + 0.10 * np.sin(t / 5.0) + 0.05 * np.cos(t / 2.0) + np.random.normal(0, 0.02, len(t))
    series = np.clip(series, 0.01, 0.99)

    X = []
    y = []

    for i in range(samples):
        X.append(series[i : i + seq_length, None])
        y.append(series[i + seq_length])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)[:, None]


class DensitySequenceDataset(Dataset):
    """
    PyTorch Dataset for Traffic Density Sequences.
    """
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def get_density_dataloader(batch_size=32, seq_length=15, samples=500):
    X, y = generate_synthetic_density_data(samples=samples, seq_length=seq_length)
    dataset = DensitySequenceDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
