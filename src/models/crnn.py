import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, pour lancer avec python src/.../script.py

import torch
import torch.nn as nn
import torch.nn.functional as F

from const import N_CLASSES


class CausalConv2d(nn.Module):
    """Conv2d with left-only padding along time.

    Input: [B, C, mel_bins, frames]
    Output has the same number of frames when time_stride=1.
    """
    def __init__(
        self, in_channels, out_channels,
        kernel_size=(3, 3), stride=(1, 1)
    ):
        super().__init__()
        self.time_kernel = kernel_size[1]
        self.time_stride = stride[1]
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=(kernel_size[0] // 2, 0),  # frequency padding only
        )

    def forward(self, x):
        # Pad only on the left of the time axis.
        left_pad = self.time_kernel - 1
        x = F.pad(x, (left_pad, 0, 0, 0))
        return self.conv(x)


class AcousticCRNN(nn.Module):
    def __init__(
        self,
        n_mels: int,
        n_classes: int = N_CLASSES,
        lstm_hidden: int = 1024,
    ):
        super().__init__()

        # Standardisation par bande mel, remplie depuis stats.npz par train.py. Ce sont des
        # buffers : sauvés avec le checkpoint, donc l'inférence normalise pareil sans rien charger.
        self.register_buffer("mean", torch.zeros(n_mels, 1))
        self.register_buffer("std", torch.ones(n_mels, 1))

        # Example CNN feature extractor. Pool frequency only, preserving
        # one CNN output step per input frame.
        self.cnn = nn.Sequential(
            CausalConv2d(1, 32, kernel_size=(3, 3)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),

            CausalConv2d(32, 64, kernel_size=(3, 3)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),

            CausalConv2d(64, 128, kernel_size=(3, 3)),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

        # Calculate CNN feature size after the two frequency pools.
        reduced_mels = n_mels // 4
        cnn_feature_size = 128 * reduced_mels

        self.lstm = nn.LSTM(
            input_size=cnn_feature_size,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.output_layer = nn.Linear(lstm_hidden, n_classes)

    def forward(self, log_mel):
        """
        log_mel: [B, n_mels, T], comme les clips (spectro en dB)
        returns logits: [B, T, n_classes] (log_softmax à faire par l'appelant, ex. pour la CTC)
        """
        x = (log_mel - self.mean) / self.std
        x = x.unsqueeze(1)            # [B, 1, M, T]

        x = self.cnn(x)               # [B, C, M', T]
        x = x.permute(0, 3, 1, 2)     # [B, T, C, M']
        x = x.flatten(start_dim=2)    # [B, T, C*M']

        x, _ = self.lstm(x)           # [B, T, lstm_hidden]
        return self.output_layer(x)   # [B, T, n_classes]


if __name__ == "__main__":
    # Vérifie les shapes et la causalité : changer les frames après t ne change pas la sortie avant t.
    model = AcousticCRNN(n_mels=80, lstm_hidden=64).eval()
    x = torch.randn(2, 80, 200)
    with torch.no_grad():
        y = model(x)
        assert y.shape == (2, 200, N_CLASSES), y.shape
        x2 = x.clone()
        x2[:, :, 120:] = torch.randn(2, 80, 80)
        y2 = model(x2)
    assert torch.allclose(y[:, :120], y2[:, :120], atol=1e-5)
    assert not torch.allclose(y[:, 120:], y2[:, 120:])
    print("ok : shapes et causalité")
