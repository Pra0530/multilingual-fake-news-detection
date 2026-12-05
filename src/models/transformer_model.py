"""Fine-tuned Multilingual Transformer (XLM-RoBERTa / IndicBERT / mBERT) wrapper."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.config import XLMR_MODEL_NAME


def get_device() -> torch.device:
    """Select CUDA, Apple Silicon MPS, or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TextClassificationDataset(Dataset):
    """PyTorch Dataset for tokenized news articles."""

    def __init__(self, texts: list[str], labels: list[int] | None, tokenizer: Any, max_length: int = 256) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long) if labels is not None else None

    def __len__(self) -> int:
        return self.encodings["input_ids"].size(0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


class MultilingualTransformer:
    """Fine-tuning and inference wrapper for XLM-RoBERTa, IndicBERT, or mBERT."""

    def __init__(self, model_name_or_path: str | Path = XLMR_MODEL_NAME, max_length: int = 256) -> None:
        self.model_name_or_path = str(model_name_or_path)
        self.max_length = max_length
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name_or_path,
            num_labels=2,
            id2label={0: "Real", 1: "Fake"},
            label2id={"Real": 0, "Fake": 1},
            attn_implementation="eager",
        ).to(self.device)

    def train(
        self,
        train_texts: list[str],
        train_labels: list[int],
        val_texts: list[str],
        val_labels: list[int],
        save_dir: Path,
        epochs: int = 2,
        batch_size: int = 8,
        grad_accum_steps: int = 2,
        lr: float = 3e-5,
        weight_decay: float = 0.01,
        freeze_bottom_layers: int = 8,
    ) -> dict[str, Any]:
        """Fine-tune top transformer layers + classifier head with class-weighted loss."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        if freeze_bottom_layers > 0:
            for name, param in self.model.named_parameters():
                if "embeddings" in name:
                    param.requires_grad = False
                elif "encoder.layer." in name:
                    try:
                        layer_idx = int(name.split("encoder.layer.")[1].split(".")[0])
                        if layer_idx < freeze_bottom_layers:
                            param.requires_grad = False
                    except ValueError:
                        pass

        train_ds = TextClassificationDataset(train_texts, train_labels, self.tokenizer, self.max_length)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        classes = np.array([0, 1])
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=np.array(train_labels))
        class_weights = torch.tensor(weights, dtype=torch.float32, device=self.device)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        total_steps = max(1, math.ceil(len(train_loader) / grad_accum_steps) * epochs)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, int(0.1 * total_steps)),
            num_training_steps=total_steps,
        )

        best_val_f1 = -1.0
        history: list[dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss = 0.0
            optimizer.zero_grad()

            for step, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels) / grad_accum_steps
                loss.backward()
                running_loss += loss.item() * grad_accum_steps

                if step % grad_accum_steps == 0 or step == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    if self.device.type == "mps" and step % 40 == 0:
                        torch.mps.empty_cache()

            val_probs = self.predict_proba(val_texts, batch_size=max(4, batch_size))
            if self.device.type == "mps":
                torch.mps.empty_cache()
            val_preds = np.argmax(val_probs, axis=1)
            val_f1 = float(f1_score(val_labels, val_preds, average="macro"))
            avg_loss = running_loss / max(1, len(train_loader))
            history.append({"epoch": epoch, "train_loss": avg_loss, "val_macro_f1": val_f1})
            print(f"[Epoch {epoch}/{epochs}] loss={avg_loss:.4f} val_macro_f1={val_f1:.4f}", flush=True)

            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                self.save(save_dir)

        # Reload best checkpoint
        self.model = AutoModelForSequenceClassification.from_pretrained(str(save_dir)).to(self.device)
        return {"best_val_macro_f1": best_val_f1, "history": history, "device": str(self.device)}

    def predict_proba(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Return (N, 2) probabilities [P(Real), P(Fake)]."""
        self.model.eval()
        ds = TextClassificationDataset(texts, None, self.tokenizer, self.max_length)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
        all_probs: list[np.ndarray] = []

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                all_probs.append(probs)

        return np.vstack(all_probs) if all_probs else np.empty((0, 2), dtype=np.float32)

    def predict(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        probs = self.predict_proba(texts, batch_size=batch_size)
        return np.argmax(probs, axis=1)

    def save(self, save_dir: Path) -> None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(save_dir))
        self.tokenizer.save_pretrained(str(save_dir))

    @classmethod
    def load(cls, save_dir: Path, max_length: int = 256) -> "MultilingualTransformer":
        return cls(model_name_or_path=save_dir, max_length=max_length)
