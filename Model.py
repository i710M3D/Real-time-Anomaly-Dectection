import math
import numpy as np
import pandas as pd
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

import pytorch_lightning as pl
from pytorch_lightning import LightningModule, LightningDataModule


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)  # (max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        """
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]

class TransformerAutoencoder(LightningModule):
    def __init__(
        self,
        num_features: int = 4,
        seq_len: int = 60,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        lr: float = 1e-3,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.seq_len = seq_len
        self.num_features = num_features
        self.lr = lr

        self.input_proj = nn.Linear(num_features, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len + 10)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.pos_decoder = PositionalEncoding(d_model, max_len=seq_len + 10)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )

        # project decoder output back to original feature dimension
        self.output_proj = nn.Linear(d_model, num_features)
        self.criterion = nn.MSELoss()

    def forward(self, x):
        """
        x: (B, L, F)
        """
        z = self.input_proj(x)             # (B, L, d_model)
        z = self.pos_encoder(z)            # add positional encoding
        z = self.transformer_encoder(z)    # (B, L, d_model)

        tgt = torch.zeros_like(z)          # (B, L, d_model)
        tgt = self.pos_decoder(tgt)        # add positional encoding
        z = self.transformer_decoder(tgt, z)  # (B, L, d_model)
        out = self.output_proj(z)          # (B, L, F)
        return out

    def training_step(self, batch, batch_idx):
        x = batch  # (B, L, F)
        recon = self(x)
        loss = self.criterion(recon, x)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        x = batch
        recon = self(x)
        loss = self.criterion(recon, x)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer
    
    def on_epoch_end(self):
        print(f"Epoch {self.current_epoch} completed.")
        print(f"Loss: {self.trainer.callback_metrics['train_loss']:.4f}")
        print(f"Val Loss: {self.trainer.callback_metrics['val_loss']:.4f}") 

