import os
import torch
import numpy as np
from torch.utils.data import DataLoader

from Data_module import CloudDataModule
from Model import TransformerAutoencoder


def main():
    workspace_root = os.path.dirname(__file__)
    csv_path = os.path.join(workspace_root, "cloud_dataset.csv")
    checkpoint_path = os.path.join(workspace_root, "checkpoints", "transformer-autoencoder-epoch=22-val_loss=0.0006.ckpt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model from checkpoint (expects the same class definition in Model.py)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = TransformerAutoencoder.load_from_checkpoint(checkpoint_path)
    model.to(device)
    model.eval()

    # Prepare data module and validation dataset
    dm = CloudDataModule(csv_path=csv_path, seq_len=model.seq_len, batch_size=64, num_workers=0, train_frac=0.8)
    dm.setup()
    val_dataset = dm.val_dataset
    if val_dataset is None or len(val_dataset) == 0:
        raise RuntimeError("Validation dataset is empty. Run CloudDataModule.setup() and ensure there is data.")

    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)

    mse_per_sample = []
    mse_fn = torch.nn.MSELoss(reduction="none")

    with torch.no_grad():
        for batch in val_loader:
            x = batch.to(device)  # (B, L, F)
            recon = model(x)
            # compute per-sample MSE (average over sequence length and features)
            per_element_sq = mse_fn(recon, x)  # (B, L, F) elementwise squared error
            per_sample_mse = per_element_sq.mean(dim=(1, 2))  # (B,)
            mse_per_sample.append(per_sample_mse.cpu().numpy())

    mse_per_sample = np.concatenate(mse_per_sample, axis=0)
    avg_mse = float(mse_per_sample.mean())
    std_mse = float(mse_per_sample.std())

    print(f"Validation windows: {len(mse_per_sample)}")
    print(f"Average MSE (per-window): {avg_mse:.8f}")
    print(f"Std MSE: {std_mse:.8f}")

    # Show top 5 highest-error windows
    topk = 5
    top_idx = np.argsort(-mse_per_sample)[:topk]
    print("Top high-error windows (index, mse):")
    for i in top_idx:
        print(i, f": {mse_per_sample[i]:.8f}")

    # Save a few reconstruction examples (original and reconstructed) for inspection
    # We'll recompute them for the first N samples
    save_examples = 5
    examples_orig = []
    examples_recon = []

    # iterate dataset to gather first examples (not necessarily aligned with batches above)
    for i in range(min(save_examples, len(val_dataset))):
        x = val_dataset[i].unsqueeze(0).to(device)  # (1, L, F)
        with torch.no_grad():
            recon = model(x)
        examples_orig.append(x.cpu().numpy())
        examples_recon.append(recon.cpu().numpy())

    out_path = os.path.join(workspace_root, "recon_examples.npz")
    np.savez_compressed(out_path, orig=np.array(examples_orig), recon=np.array(examples_recon), mse_per_sample=mse_per_sample)
    print(f"Saved {len(examples_orig)} reconstruction examples to: {out_path}")

    # write a small summary file
    summary_path = os.path.join(workspace_root, "recon_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"validation_windows: {len(mse_per_sample)}\n")
        f.write(f"average_mse: {avg_mse:.8f}\n")
        f.write(f"std_mse: {std_mse:.8f}\n")
        f.write("top_errors:\n")
        for i in top_idx:
            f.write(f"{i},{mse_per_sample[i]:.8f}\n")

    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    main()
