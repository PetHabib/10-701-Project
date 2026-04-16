import pandas as pd
import torch
import torchmetrics
import lightning as L

from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from lightning import LightningModule, LightningDataModule
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from transformers import AutoConfig, AutoModel, MambaConfig, MambaModel
import time
from datetime import datetime
import os
import json
# =========================
# 1. Vocabulary /  / Encoding
# =========================
DNA_VOCAB = {
    "[PAD]": 0,
    "[BOS]": 1,
    "[EOS]": 2,
    "A": 3,
    "C": 4,
    "G": 5,
    "T": 6,
    "N": 7,
}



def encode_dna(seq: str, add_special_tokens: bool = True):
    seq = str(seq).upper().strip()
    seq = "".join([ch if ch in ["A", "C", "G", "T"] else "N" for ch in seq])

    ids = [DNA_VOCAB[ch] for ch in seq]

    if add_special_tokens:
        ids = [DNA_VOCAB["[BOS]"]] + ids + [DNA_VOCAB["[EOS]"]]

    return ids


# =========================
# 2. Dataset
# =========================
class MPRADataset(Dataset):
    def __init__(self, df, target_col="log2FoldChange", with_target=True):
        self.df = df.reset_index(drop=True).copy()
        self.target_col = target_col
        self.with_target = with_target

        self.sequences = (
            self.df["sequence_30bp"]
            .astype(str)
            .str.upper()
            .str.replace(r"[^ACGT]", "N", regex=True)
            .tolist()
        )

        if with_target:
            self.targets = self.df[target_col].astype("float32").tolist()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        item = {
            "sequence": seq,
            "input_ids": encode_dna(seq, add_special_tokens=True),
        }

        if self.with_target:
            item["target"] = self.targets[idx]

        return item


def mpra_collate_fn(batch):
    input_ids_list = [item["input_ids"] for item in batch]
    max_len = max(len(ids) for ids in input_ids_list)

    padded_ids = []
    attention_masks = []

    for ids in input_ids_list:
        pad_len = max_len - len(ids)
        padded_ids.append(ids + [DNA_VOCAB["[PAD]"]] * pad_len)
        attention_masks.append([1] * len(ids) + [0] * pad_len)

    output = {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
    }

    if "target" in batch[0]:
        output["targets"] = torch.tensor(
            [item["target"] for item in batch],
            dtype=torch.float32
        )

    return output


# =========================
# 3. DataModule
# =========================
class MPRADataModule(LightningDataModule):
    def __init__(
        self,
        csv_path,
        batch_size=64,
        num_workers=4,
        target_col="log2FoldChange",
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42,
        subset = 1.0
    ):
        super().__init__()
        self.csv_path = csv_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.target_col = target_col
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.subset = subset

    def setup(self, stage=None):
        df = pd.read_csv(self.csv_path)
        df = df.sample(frac=float(self.subset), random_state=42)
        full_dataset = MPRADataset(
            df=df,
            target_col=self.target_col,
            with_target=True
        )

        n_total = len(full_dataset)
        n_train = int(n_total * self.train_ratio)
        n_val = int(n_total * self.val_ratio)
        n_test = n_total - n_train - n_val

        self.train_dataset, self.val_dataset, self.test_dataset = random_split(
            full_dataset,
            [n_train, n_val, n_test],
            generator=torch.Generator().manual_seed(self.seed)
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=mpra_collate_fn,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=mpra_collate_fn,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=mpra_collate_fn,
            pin_memory=True,
        )

    def predict_dataloader(self):
        test_df = pd.read_csv(self.csv_path)
        predict_dataset = MPRADataset(
            df=test_df,
            target_col=self.target_col,
            with_target=False
        )
        return DataLoader(
            predict_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=mpra_collate_fn,
            pin_memory=True,
        )


# =========================
# 4. Lightning Model
# =========================
class MambaMPRARegressor(LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.lr = config["lr"]
        self.weight_decay = config["weight_decay"]

        if config["pretrained_model_name"] is not None:
            loaded_config = AutoConfig.from_pretrained(config["pretrained_model_name"])

            config_dict = loaded_config.to_dict()

            if config["override_pretrained_config"]:
                config_dict.update(
                    {
                        "hidden_size": config["hidden_size"],
                        "state_size": config["state_size"],
                        "num_hidden_layers": config["num_hidden_layers"],
                        "expand": config["expand"],
                        "conv_kernel": config["conv_kernel"],
                    }
                )

            config_dict["use_cache"] = False

            self.config = MambaConfig(**config_dict)
            self.backbone = AutoModel.from_pretrained(
                config["pretrained_model_name"]
            )

        else:
            self.config = MambaConfig(
                vocab_size=len(DNA_VOCAB),
                hidden_size=config["hidden_size"],
                state_size=config["state_size"],
                num_hidden_layers=config["num_hidden_layers"],
                expand=config["expand"],
                conv_kernel=config["conv_kernel"],
                pad_token_id=DNA_VOCAB["[PAD]"],
                bos_token_id=DNA_VOCAB["[BOS]"],
                eos_token_id=DNA_VOCAB["[EOS]"],
                use_cache=False,
            )

            self.backbone = MambaModel(self.config)

        self.freeze_backbone = config.get("freeze_backbone", False)
        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        d_model = self.config.hidden_size

        self.model = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(128, 1)
        )

        self.criterion = nn.MSELoss()

        self.train_mae = torchmetrics.MeanAbsoluteError()
        self.val_mae = torchmetrics.MeanAbsoluteError()
        self.val_mse = torchmetrics.MeanSquaredError()
        self.val_pearson = torchmetrics.PearsonCorrCoef()
        self.test_mae = torchmetrics.MeanAbsoluteError()
        self.test_mse = torchmetrics.MeanSquaredError()
        self.test_pearson = torchmetrics.PearsonCorrCoef()

    def forward(self, input_ids, attention_mask=None):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        # (batch, seq_len, hidden_size)
        hidden_states = outputs.last_hidden_state

        # mean pooling
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        else:
            pooled = hidden_states.mean(dim=1)

        preds = self.model(pooled).squeeze(-1)
        return preds

    def training_step(self, batch, batch_idx):
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask", None)
        targets = batch["targets"].float()

        preds = self(input_ids=input_ids, attention_mask=attention_mask)
        loss = self.criterion(preds, targets)

        self.train_mae.update(preds, targets)

        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("train_mae", self.train_mae, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask", None)
        targets = batch["targets"].float()

        preds = self(input_ids=input_ids, attention_mask=attention_mask)
        loss = self.criterion(preds, targets)

        self.val_mae.update(preds, targets)
        self.val_mse.update(preds, targets)
        self.val_pearson.update(preds, targets)

        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_mae", self.val_mae, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_mse", self.val_mse, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_pearson", self.val_pearson, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def test_step(self, batch, batch_idx):
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask", None)
        targets = batch["targets"].float()

        preds = self(input_ids=input_ids, attention_mask=attention_mask)
        loss = self.criterion(preds, targets)

        self.test_mae.update(preds, targets)
        self.test_mse.update(preds, targets)
        self.test_pearson.update(preds, targets)

        self.log("test_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("test_mae", self.test_mae, prog_bar=True, on_step=False, on_epoch=True)
        self.log("test_mse", self.test_mse, prog_bar=True, on_step=False, on_epoch=True)
        self.log("test_pearson", self.test_pearson, prog_bar=True, on_step=False, on_epoch=True)

        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask", None)

        preds = self(input_ids=input_ids, attention_mask=attention_mask)
        return preds

    def configure_optimizers(self):
        trainable_params = filter(lambda p: p.requires_grad, self.parameters())
        return torch.optim.AdamW(
            trainable_params,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )


# =========================
# 5. Model Summary
# =========================
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def format_seconds(seconds):
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h}h {m}m {s}s"


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def save_summary(
    save_dir,
    config,
    csv_path,
    model,
    dm,
    trainer,
    checkpoint_cb,
    earlystop_cb,
    train_start_ts,
    train_end_ts,
    fit_status="finished",
    fit_exception=None,
    test_results=None,
):
    total_params, trainable_params = count_parameters(model)
    elapsed = train_end_ts - train_start_ts

    best_score = None
    if checkpoint_cb.best_model_score is not None:
        best_score = float(checkpoint_cb.best_model_score.detach().cpu().item())

    summary = {
        "fit_status": fit_status,
        "fit_exception": str(fit_exception) if fit_exception is not None else None,

        "timestamp_start": datetime.fromtimestamp(train_start_ts).strftime("%Y-%m-%d %H:%M:%S"),
        "timestamp_end": datetime.fromtimestamp(train_end_ts).strftime("%Y-%m-%d %H:%M:%S"),
        "training_time_sec": elapsed,
        "training_time_human": format_seconds(elapsed),

        "csv_path": csv_path,

        "total_params": total_params,
        "trainable_params": trainable_params,

        "model_config": config,

        "data_config": {
            "batch_size": getattr(dm, "batch_size", None),
            "num_workers": getattr(dm, "num_workers", None),
            "target_col": getattr(dm, "target_col", None),
            "train_ratio": getattr(dm, "train_ratio", None),
            "val_ratio": getattr(dm, "val_ratio", None),
            "seed": getattr(dm, "seed", None),
        },

        "trainer_config": {
            "max_epochs": trainer.max_epochs,
            "accelerator": trainer.accelerator.__class__.__name__ if trainer.accelerator is not None else None,
            "devices": trainer.num_devices,
            "precision": str(trainer.precision),
            "log_every_n_steps": trainer.log_every_n_steps,
            "early_stopping_patience": earlystop_cb.patience,
        },

        "logger": {
            "version": trainer.logger.version if trainer.logger is not None else None,
            "log_dir": trainer.log_dir,
        },

        "checkpoint": {
            "best_model_path": checkpoint_cb.best_model_path,
            "best_val_loss": best_score,
        },

        "test_results": test_results,
    }

    save_json(summary, os.path.join(save_dir, "summary.json"))
    print(f"Saved summary to: {os.path.join(save_dir, 'summary.json')}")


# =========================
# 6. Main
# =========================

if __name__ == "__main__":
    config = {
        "pretrained_model_name": None, #state-spaces/mamba-130m-hf
        "override_pretrained_config": False,
        "freeze_backbone": False,
        "hidden_size": 512,
        "state_size": 16,
        "num_hidden_layers": 16,
        "expand": 2,
        "conv_kernel": 4,
        "dropout": 0.1,
        "lr": 1e-4,
        "weight_decay": 3e-4,
    }

    csv_path = "TableS4_30bp_oligo_activity_GM12878.csv"

    dm = MPRADataModule(
        csv_path=csv_path,
        batch_size=64,
        num_workers=4,
        target_col="log2FoldChange",
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42,
        subset = 1.0
    )

    model = MambaMPRARegressor(config)

    checkpoint_cb = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="mamba-mpra-{epoch:02d}-{val_loss:.4f}",
    )

    earlystop_cb = EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=10,
    )

    trainer = L.Trainer(
        max_epochs=50,
        accelerator="auto",
        devices="auto",
        precision="16-mixed",
        callbacks=[checkpoint_cb, earlystop_cb],
        log_every_n_steps=10,
    )

    print(f"logger version: {trainer.logger.version}")
    print(f"log dir: {trainer.log_dir}")

    train_start_ts = time.time()
    fit_status = "finished"
    fit_exception = None
    test_results = None

    try:
        trainer.fit(model, datamodule=dm)
    except Exception as e:
        fit_status = "failed"
        fit_exception = e
        raise
    finally:
        train_end_ts = time.time()

        save_summary(
            save_dir=trainer.log_dir,
            config=config,
            csv_path=csv_path,
            model=model,
            dm=dm,
            trainer=trainer,
            checkpoint_cb=checkpoint_cb,
            earlystop_cb=earlystop_cb,
            train_start_ts=train_start_ts,
            train_end_ts=train_end_ts,
            fit_status=fit_status,
            fit_exception=fit_exception,
            test_results=test_results,
        )

    test_results = trainer.test(ckpt_path="best", datamodule=dm)

    preds = trainer.predict(ckpt_path="best", datamodule=dm)
    preds = torch.cat(preds, dim=0)
    print(preds[:10])

    torch.save(preds.cpu(), os.path.join(trainer.log_dir, "preds.pt"))
    print(f"Saved predictions to: {os.path.join(trainer.log_dir, 'preds.pt')}")

    save_summary(
        save_dir=trainer.log_dir,
        config=config,
        csv_path=csv_path,
        model=model,
        dm=dm,
        trainer=trainer,
        checkpoint_cb=checkpoint_cb,
        earlystop_cb=earlystop_cb,
        train_start_ts=train_start_ts,
        train_end_ts=train_end_ts,
        fit_status=fit_status,
        fit_exception=fit_exception,
        test_results=test_results,
    )
