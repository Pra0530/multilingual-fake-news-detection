"""Probability calibration (Temperature Scaling) and uncertainty abstention band."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class TemperatureScaler:
    """Post-hoc temperature scaling for calibrated probability estimates."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> float:
        """Fit optimal temperature T > 0 on validation logits minimizing NLL."""
        logits_t = torch.tensor(logits, dtype=torch.float32)
        labels_t = torch.tensor(labels, dtype=torch.long)
        temp_param = nn.Parameter(torch.ones(1) * 1.2)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([temp_param], lr=0.01, max_iter=50)

        def _eval() -> torch.Tensor:
            optimizer.zero_grad()
            loss = criterion(logits_t / torch.clamp(temp_param, min=0.1, max=10.0), labels_t)
            loss.backward()
            return loss

        optimizer.step(_eval)
        self.temperature = float(torch.clamp(temp_param.detach(), min=0.1, max=10.0).item())
        return self.temperature

    def apply_to_probs(self, probs: np.ndarray) -> np.ndarray:
        """Apply temperature scaling to probability array (N, 2) via log-odds."""
        eps = 1e-7
        clipped = np.clip(probs, eps, 1.0 - eps)
        log_probs = np.log(clipped) / self.temperature
        exp_lp = np.exp(log_probs - np.max(log_probs, axis=1, keepdims=True))
        return exp_lp / np.sum(exp_lp, axis=1, keepdims=True)

    def save(self, path: Path, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"temperature": round(self.temperature, 4)}
        if extra:
            payload.update(extra)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TemperatureScaler":
        if not path.exists():
            return cls(1.0)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(temperature=float(data.get("temperature", 1.0)))


def classify_with_uncertainty(fake_prob_0_to_1: float, low: float = 0.45, high: float = 0.55) -> str:
    """Return FAKE, REAL, or UNCERTAIN / NEEDS REVIEW when probability falls in 45%-55%."""
    if low <= fake_prob_0_to_1 <= high:
        return "UNCERTAIN / NEEDS REVIEW"
    return "FAKE" if fake_prob_0_to_1 > high else "REAL"
