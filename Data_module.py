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

class CloudWindowsDataset(Dataset):
    def __init__(self, data_scaled: np.ndarray, seq_len: int = 60):
        """
        data_scaled: (T, num_features) numpy array
        seq_len: length of each time window
        """
        self.seq_len = seq_len
        self.data = data_scaled.astype("float32")

        windows = []
        for i in range(len(self.data) - seq_len):
            windows.append(self.data[i:i+seq_len])
        self.X = np.stack(windows)  # (N, seq_len, num_features)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        return torch.tensor(x, dtype=torch.float32)
    
class CloudDataModule(LightningDataModule):
    def __init__(
        self,
        csv_path: str,
        seq_len: int = 60,
        batch_size: int = 64,
        num_workers: int = 0,
        train_frac: float = 0.8,
    ):
        super().__init__()
        self.csv_path = csv_path
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_frac = train_frac

        self.feature_cols = ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"]
        self.scaler = StandardScaler()

        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None

    def setup(self, stage: Optional[str] = None):
        # Load and sort by time
        df = pd.read_csv(self.csv_path)
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df = df.sort_values("Timestamp").reset_index(drop=True)

        data = df[self.feature_cols].values.astype("float32")

        # time-based split
        n_total = len(data)
        n_train = int(n_total * self.train_frac)
        train_data = data[:n_train]
        val_data = data[n_train:]

        # fit scaler on train only
        self.scaler.fit(train_data)
        train_scaled = self.scaler.transform(train_data)
        val_scaled = self.scaler.transform(val_data)

        self.train_dataset = CloudWindowsDataset(train_scaled, seq_len=self.seq_len)
        self.val_dataset = CloudWindowsDataset(val_scaled, seq_len=self.seq_len)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

