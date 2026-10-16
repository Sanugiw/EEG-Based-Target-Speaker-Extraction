"""
Transformer encoder for EEG-based attention-switch (Left/Right) detection,
following the AASD-paper architecture:
    4 encoder layers, 8 heads, FFN dim = 256, dropout = 0.3,
    global average pooling -> fully connected -> softmax (2 classes).
"""

import math

import torch
import torch.nn as nn

from transfomer_model.config import D_MODEL, N_HEADS, N_LAYERS, FFN_DIM, DROPOUT, N_CLASSES


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x: (B, T, D)
        return x + self.pe[:, : x.size(1)]


class EEGTransformer(nn.Module):
    def __init__(self, n_channels, d_model=D_MODEL, n_heads=N_HEADS,
                 n_layers=N_LAYERS, ffn_dim=FFN_DIM, dropout=DROPOUT,
                 n_classes=N_CLASSES):
        super().__init__()
        self.input_proj = nn.Linear(n_channels, d_model)
        self.pos_enc = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x):
        # x: (B, C, T) -> (B, T, C)
        x = x.permute(0, 2, 1)
        x = self.input_proj(x)          # (B, T, D)
        x = self.pos_enc(x)
        x = self.encoder(x)             # (B, T, D)
        x = x.mean(dim=1)               # global average pooling over time
        x = self.dropout(x)
        logits = self.fc(x)             # (B, n_classes) -- raw logits;
        # use nn.CrossEntropyLoss (applies log-softmax internally) in training
        return logits
