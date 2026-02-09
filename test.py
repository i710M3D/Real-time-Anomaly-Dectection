import math
import numpy as np
import pandas as pd
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

import pytorch_lightning as pl
from pytorch_lightning import LightningModule

from Model import TransformerAutoencoder
from Data_module import CloudWindowsDataset

# =====================
#  CONFIG
# =====================

CSV_PATH = "cloud_dataset.csv"                  # <-- your dataset
CHECKPOINT_PATH = "checkpoints/transformer-autoencoder-epoch=22-val_loss=0.0006.ckpt"        # <-- your trained Lightning checkpoint
SEQ_LEN = 60
BATCH_SIZE = 64
RANDOM_SEED = 2025

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# =====================
#  ANOMALY INJECTION
# =====================

def inject_random_anomalies(df: pd.DataFrame, n_segments_per_type: int = 3) -> pd.DataFrame:
    """
    Inject random anomalies into a copy of df.
    Adds/overwrites an 'Anomaly_Label' column (0/1).
    """
    df = df.copy()
    n = len(df)
    df["Anomaly_Label"] = 0

    margin = 300  # so we don't inject too close to start/end
    if n <= 2 * margin:
        margin = n // 10

    # CPU spike: add +40~60 for 10–30 timesteps
    for _ in range(n_segments_per_type):
        length = np.random.randint(10, 31)  # 10-30
        start = np.random.randint(margin, n - margin - length)
        df.loc[start:start+length, "CPU_Usage"] += np.random.uniform(40, 80)
        df.loc[start:start+length, "Anomaly_Label"] = 1

    # Memory leak: slowly increasing trend over 100–300 timesteps
    for _ in range(n_segments_per_type):
        length = np.random.randint(100, 301)
        start = np.random.randint(margin, n - margin - length)
        leak = np.linspace(0, np.random.uniform(20, 70), length+1)
        df.loc[start:start+length, "Memory_Usage"] += leak
        df.loc[start:start+length, "Anomaly_Label"] = 1

    # Network burst: multiply by 3–8 for 5–20 timesteps
    for _ in range(n_segments_per_type):
        length = np.random.randint(5, 21)
        start = np.random.randint(margin, n - margin - length)
        factor = np.random.uniform(3, 10)
        df.loc[start:start+length, "Network_IO"] *= factor
        df.loc[start:start+length, "Anomaly_Label"] = 1

    # Disk storm: add spike to Disk_IO for 10–40 timesteps
    for _ in range(n_segments_per_type):
        length = np.random.randint(10, 41)
        start = np.random.randint(margin, n - margin - length)
        df.loc[start:start+length, "Disk_IO"] += np.random.uniform(100, 400)
        df.loc[start:start+length, "Anomaly_Label"] = 1

    return df


# =====================
#  MAIN TEST PIPELINE
# =====================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # ---- Load model ----
    print("Loading model checkpoint...")
    model = TransformerAutoencoder.load_from_checkpoint(CHECKPOINT_PATH)
    model.to(device)
    model.eval()

    # ---- Load base data (assumed mostly normal) ----
    print("Loading data...")
    df = pd.read_csv(CSV_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)

    feature_cols = ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"]

    # Fit scaler on original (normal-ish) data
    scaler = StandardScaler()
    base_data = df[feature_cols].values.astype("float32")
    scaler.fit(base_data)

    # ---- Inject random anomalies into a copy ----
    print("Injecting random anomalies...")
    df_test = inject_random_anomalies(df, n_segments_per_type=5)

    # ---- Prepare scaled test data ----
    test_data = df_test[feature_cols].values.astype("float32")
    test_scaled = scaler.transform(test_data)

    # Dataset & loader
    seq_len = SEQ_LEN
    test_dataset = CloudWindowsDataset(test_scaled, seq_len=seq_len)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ---- Build window-level ground truth ----
    point_labels = df_test["Anomaly_Label"].values  # (T,)
    window_labels = []
    for i in range(len(point_labels) - seq_len):
        window_labels.append(int(point_labels[i:i+seq_len].any()))
    window_labels = np.array(window_labels)  # (N,)

    # ---- Run inference + compute reconstruction errors ----
    print("Running inference...")
    all_errors = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)            # (B, L, F)
            recon = model(batch)                # (B, L, F)
            mse = ((recon - batch) ** 2).mean(dim=(1, 2))
            all_errors.extend(mse.cpu().numpy())

    all_errors = np.array(all_errors)

    # ---- Compute threshold using NORMAL windows only ----
    normal_errors = all_errors[window_labels == 0]
    if len(normal_errors) == 0:
        print("Warning: no normal windows found in test labels; using all windows for threshold.")
        normal_errors = all_errors

    threshold = np.percentile(normal_errors, 97)  # top 3% of normal as anomaly
    print(f"Chosen threshold (97th percentile of normal errors): {threshold:.6f}")

    # ---- Predictions ----
    pred_labels = (all_errors > threshold).astype(int)

    # ---- Simple evaluation ----
    from sklearn.metrics import confusion_matrix, classification_report

    print("\nConfusion matrix (window-level):")
    print(confusion_matrix(window_labels, pred_labels))

    print("\nClassification report:")
    print(classification_report(window_labels, pred_labels, digits=3))

    # ---- Optional: save scores and labels with timestamps ----
    timestamps = df_test["Timestamp"].iloc[seq_len:].reset_index(drop=True)
    result_df = pd.DataFrame({
        "Timestamp": timestamps,
        "Anomaly_Score": all_errors,
        "GT_Anomaly": window_labels,
        "Pred_Anomaly": pred_labels,
    })
    result_df.to_csv("anomaly_results.csv", index=False)
    print("\nSaved anomaly results to anomaly_results.csv")


if __name__ == "__main__":
    main()
