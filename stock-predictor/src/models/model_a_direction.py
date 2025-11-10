"""Direction classification model (Model A)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import joblib

from src.models import nets
from src.models import train_utils

LOGGER = logging.getLogger(__name__)


@dataclass
class ModelAConfig:
    model_type: str
    horizons: List[str]
    lightgbm_params: Dict[str, float | int | str]
    hidden_channels: List[int]
    kernel_size: int
    dropout: float
    num_heads: int
    calibration: Dict[str, object]
    loss_weights: Dict[str, float]
    pos_weight: float
    label_smoothing: float
    max_grad_norm: float


class ModelADirection:
    """Two options: LightGBM per-horizon or TCN-based multi-head classifier."""

    def __init__(self, config: ModelAConfig, device: str = "cpu"):
        self.config = config
        self.device = torch.device(device)
        self.models: Dict[str, object] = {}
        self.calibrators: Dict[str, object] = {}
        self.backbone: Optional[nn.Module] = None
        self.heads: Dict[str, nn.Linear] = {}

    # ------------------------------------------------------------------ Public API
    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        feature_columns: List[str],
        label_columns: Dict[str, List[str]],
    ) -> Dict[str, float]:
        """Fit model according to configured type."""
        self.input_dim = len(feature_columns)
        if self.config.model_type == "lightgbm":
            return self._fit_lightgbm(train_df, val_df, feature_columns, label_columns["classification"])
        if self.config.model_type in {"tcn", "lstm_attn"}:
            return self._fit_neural(train_df, val_df, feature_columns, label_columns["classification"])
        raise ValueError(f"Unsupported model type {self.config.model_type}")

    def predict_proba(self, df: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
        """Predict probabilities and logits per horizon."""
        if self.config.model_type == "lightgbm":
            outputs = {}
            X = df[feature_columns]
            for horizon, model in self.models.items():
                probs = model.predict_proba(X)[:, 1]
                logits = np.log(probs / (1 - probs + 1e-9))
                outputs[f"prob_{horizon}"] = probs
                outputs[f"logit_{horizon}"] = logits
            return pd.DataFrame(outputs, index=df.index)
        else:
            self.backbone.eval()
            with torch.no_grad():
                tensor_x = torch.tensor(df[feature_columns].values, dtype=torch.float32, device=self.device)
                tensor_x = tensor_x.unsqueeze(1)  # treat features as sequence length 1
                embeddings = self.backbone(tensor_x).squeeze(1)
                results = {}
                for horizon, head in self.heads.items():
                    logits = head(embeddings).squeeze(-1)
                    probs = torch.sigmoid(logits)
                    results[f"prob_{horizon}"] = probs.cpu().numpy()
                    results[f"logit_{horizon}"] = logits.cpu().numpy()
                results["embedding"] = embeddings.cpu().numpy().tolist()
            return pd.DataFrame(results, index=df.index)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        state = {"config": self.config.__dict__, "type": self.config.model_type, "input_dim": getattr(self, "input_dim", None)}
        if self.config.model_type == "lightgbm":
            for horizon, model in self.models.items():
                joblib.dump(model, path / f"model_a_{horizon}.joblib")
            (path / "config.json").write_text(json.dumps(state))
        else:
            torch.save(
                {
                    "backbone": self.backbone.state_dict(),
                    "heads": {horizon: head.state_dict() for horizon, head in self.heads.items()},
                    "config": state,
                },
                path / "model_a.pt",
            )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "ModelADirection":
        path = Path(path)
        if (path / "config.json").exists():
            state = json.loads((path / "config.json").read_text())
            instance = cls(ModelAConfig(**state["config"]), device=device)
            instance.input_dim = state.get("input_dim")
            for file in path.glob("model_a_*.joblib"):
                horizon = file.stem.replace("model_a_", "")
                instance.models[horizon] = joblib.load(file)
        else:
            checkpoint = torch.load(path / "model_a.pt", map_location=device)
            state = checkpoint["config"]
            instance = cls(ModelAConfig(**state["config"]), device=device)
            instance.input_dim = state.get("input_dim")
            input_dim = instance.input_dim or len(instance.config.hidden_channels)
            instance.backbone = nets.MLP(
                input_dim=input_dim,
                hidden_dims=instance.config.hidden_channels,
                output_dim=instance.config.hidden_channels[-1],
                dropout=instance.config.dropout,
                activation="gelu",
            ).to(device)
            instance.backbone.load_state_dict(checkpoint["backbone"])
            instance.heads = {}
            for horizon, state_dict in checkpoint["heads"].items():
                head = nn.Linear(instance.config.hidden_channels[-1], 1).to(device)
                head.load_state_dict(state_dict)
                instance.heads[horizon] = head
        return instance

    # ------------------------------------------------------------------ LightGBM
    def _fit_lightgbm(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        feature_columns: List[str],
        label_columns: List[str],
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        X_train = train_df[feature_columns]
        X_val = val_df[feature_columns]
        for label_col in label_columns:
            horizon = label_col.replace("label_a_", "")
            y_train = train_df[label_col]
            y_val = val_df[label_col]
            model = LGBMClassifier(**self.config.lightgbm_params)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric="binary_logloss", verbose=False)
            self.models[horizon] = model
            val_probs = model.predict_proba(X_val)[:, 1]
            metrics[f"brier_{horizon}"] = train_utils.brier_score(y_val.values, val_probs)
            metrics[f"auc_{horizon}"] = train_utils.auc_score(y_val.values, val_probs)
        return metrics

    # ------------------------------------------------------------------ Neural networks
    def _fit_neural(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        feature_columns: List[str],
        label_columns: List[str],
    ) -> Dict[str, float]:
        input_dim = len(feature_columns)
        self.backbone = nets.MLP(
            input_dim=input_dim,
            hidden_dims=self.config.hidden_channels,
            output_dim=self.config.hidden_channels[-1],
            dropout=self.config.dropout,
            activation="gelu",
        ).to(self.device)
        self.heads = {
            label_col.replace("label_a_", ""): nn.Linear(self.config.hidden_channels[-1], 1).to(self.device)
            for label_col in label_columns
        }
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        criterion = nn.BCEWithLogitsLoss()

        train_loader = self._make_loader(train_df, feature_columns, label_columns)
        val_loader = self._make_loader(val_df, feature_columns, label_columns)

        best_metrics: Dict[str, float] = {}
        for epoch in range(10):
            self.backbone.train()
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                batch_x = batch_x.to(self.device)
                outputs = self.backbone(batch_x)
                losses = []
                for idx, (horizon, head) in enumerate(self.heads.items()):
                    logits = head(outputs).squeeze(-1)
                    loss = criterion(logits, batch_y[:, idx].to(self.device))
                    losses.append(loss)
                loss_total = torch.stack(losses).mean()
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), self.config.max_grad_norm)
                optimizer.step()
            metrics = self._evaluate_neural(val_loader)
            best_metrics = metrics
        return best_metrics

    def _make_loader(self, df: pd.DataFrame, feature_columns: List[str], label_columns: List[str]) -> DataLoader:
        X = torch.tensor(df[feature_columns].values, dtype=torch.float32)
        y = torch.tensor(df[label_columns].values, dtype=torch.float32)
        dataset = TensorDataset(X, y)
        return DataLoader(dataset, batch_size=128, shuffle=True)

    def _evaluate_neural(self, loader: DataLoader) -> Dict[str, float]:
        self.backbone.eval()
        metrics: Dict[str, float] = {}
        with torch.no_grad():
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                embeddings = self.backbone(batch_x)
                for idx, (horizon, head) in enumerate(self.heads.items()):
                    logits = head(embeddings).squeeze(-1)
                    preds = torch.sigmoid(logits).cpu().numpy()
                    labels = batch_y[:, idx].numpy()
                    metrics[f"brier_{horizon}"] = train_utils.brier_score(labels, preds)
                    metrics[f"auc_{horizon}"] = train_utils.auc_score(labels, preds)
        return metrics

    def parameters(self):
        if self.config.model_type == "lightgbm":
            return []
        return list(self.backbone.parameters()) + [p for head in self.heads.values() for p in head.parameters()]
