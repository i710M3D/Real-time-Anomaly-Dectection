import pytorch_lightning as pl
from Data_module import CloudDataModule
from Model import TransformerAutoencoder
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

def main():
    csv_path = "cloud_dataset.csv" 
    seq_len = 60
    batch_size = 64

    dm = CloudDataModule(
        csv_path=csv_path,
        seq_len=seq_len,
        batch_size=batch_size,
        num_workers=0,
        train_frac=0.8,
    )

    model = TransformerAutoencoder(
        num_features=4,
        seq_len=seq_len,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.1,
        lr=1e-3,
    )

    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        dirpath="checkpoints",
        filename="transformer-autoencoder-{epoch:02d}-{val_loss:.4f}",
        save_top_k=1,
        mode="min",
    )
    trainer = Trainer(
        max_epochs=30,
        accelerator="auto",
        log_every_n_steps=10,
        callbacks=[checkpoint_callback]
    )

    trainer.fit(model, dm)

if __name__ == "__main__":
    main()
