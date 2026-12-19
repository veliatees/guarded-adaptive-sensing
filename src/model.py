"""Part 2: Lightweight 1D-CNN + LSTM (DeepConvLSTM) for right-wrist smartwatch data.

Input shape : (batch, 3, 100)  -> 3 axes (x, y, z) over 2 seconds at 50 Hz
Output shape: (batch, 19)      -> raw scores (logits) for the 19 WEAR classes

Includes dropout layers that can stay active during inference for Monte Carlo
(MC) dropout uncertainty estimation while keeping BatchNorm locked in eval mode.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SmartwatchConvLSTM(nn.Module):
    """Compact 1D-CNN + LSTM classifier built for single-wrist accelerometer windows."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 19,
        conv_channels: int = 64,
        lstm_hidden: int = 64,
        dropout_p: float = 0.25,
    ) -> None:
        super().__init__()

        # Block 1: 1D-CNN extracts short local motion patterns along the 100-step timeline.
        # Two stride-2 pooling steps shorten 100 time steps -> 50 -> 25 steps so the LSTM is fast.
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),  # 100 -> 50 steps
            nn.Dropout(dropout_p),

            nn.Conv1d(32, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),  # 50 -> 25 steps
            nn.Dropout(dropout_p),
        )

        # Block 2: LSTM reads the 25 summarized motion steps in time order to capture rhythm.
        self.lstm = nn.LSTM(
            input_size=conv_channels,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
        )

        # Block 3: Classifier head turns the final sequence summary into 19 class scores.
        self.head = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(lstm_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 3, 100)
        feat = self.conv(x)           # -> (batch, 64, 25)
        seq = feat.transpose(1, 2)    # -> (batch, 25, 64) for LSTM (batch, time, features)
        lstm_out, _ = self.lstm(seq)  # -> (batch, 25, 64)
        summary = lstm_out.mean(dim=1)  # average across the 25 time steps -> (batch, 64)
        logits = self.head(summary)   # -> (batch, 19)
        return logits


def enable_mc_dropout_only(model: nn.Module) -> None:
    """Keep BatchNorm locked in eval mode, but turn Dropout layers ON for MC sampling."""
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout1d, nn.Dropout2d)):
            module.train()


if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = SmartwatchConvLSTM().to(device)
    dummy = torch.randn(4, 3, 100, device=device)
    out = net(dummy)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"Device: {device} | Parameters: {n_params:,} | Input: {tuple(dummy.shape)} -> Output: {tuple(out.shape)}")
