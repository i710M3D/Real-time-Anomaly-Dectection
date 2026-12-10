# Anomaly Detection on Cloud Server Metrics

Unsupervised anomaly detection on server monitoring time series (CPU, memory, disk I/O, network I/O) with a **Transformer autoencoder**. The model learns to reconstruct normal 60-step windows; a window it reconstructs badly is flagged as an anomaly.

## Method

- **Data:** `cloud_dataset.csv` with a `Timestamp` column and 4 metrics: `CPU_Usage`, `Memory_Usage`, `Disk_IO`, `Network_IO` (not included in the repository).
- **Windows:** sliding windows of 60 time steps, standardised with a scaler fitted on the training part only. The split is by time (first 80% train, last 20% validation), so no future data leaks into training.
- **Model:** linear projection to 64 dimensions, sinusoidal positional encoding, 2-layer Transformer encoder and 2-layer decoder (4 heads), projection back to the 4 metrics. Trained with MSE reconstruction loss (PyTorch Lightning, Adam, 30 epochs, best checkpoint on validation loss).
- **Anomaly score:** mean squared reconstruction error of each window.

## Testing with injected anomalies

The dataset has no anomaly labels, so `test.py` injects four realistic anomaly types into a copy of the series, then checks whether the model finds them:

| Type | Injection |
|---|---|
| CPU spike | +40 to +80 on CPU for 10–30 steps |
| Memory leak | Memory rising linearly for 100–300 steps |
| Network burst | Network I/O × 3–10 for 5–20 steps |
| Disk storm | +100 to +400 on Disk I/O for 10–40 steps |

A window is labelled anomalous if it contains any injected point. The threshold is the 97th percentile of the scores of normal windows. The script prints the confusion matrix and the classification report, and saves `anomaly_results.csv` (timestamp, score, true label, prediction).

## How to run

```bash
pip install -r requirements.txt
# put cloud_dataset.csv in the repository folder
python train.py              # trains and saves the best checkpoint in checkpoints/
python compute_avg_loss.py   # reconstruction error on the validation windows
python test.py               # injected-anomaly evaluation
```

`compute_avg_loss.py` and `test.py` load the checkpoint path written at the top of each file; change it to the name of your own best checkpoint.

## Files

```
Data_module.py        windowing, time split, scaling (LightningDataModule)
Model.py              Transformer autoencoder (LightningModule)
train.py              training
compute_avg_loss.py   validation reconstruction error, worst windows, examples
test.py               anomaly injection and evaluation
```

## Limitations

- The threshold is set using the injected labels, so the reported scores are optimistic. In production it would be fixed on clean validation data only.
- Injected anomalies are synthetic and easier than real incidents.
- The scaler in `test.py` is fitted on the whole series, not only the training part.
