"""Price regression model (Model B) leveraging Model A outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import joblib

from src.models import nets


@dataclass
class ModelBConfig:
    model_type: str
    hidden_dims: List[int]
    dropout: float
    activation: str
    lightgbm_params: Dict[str, float | int | str]
    quantile_levels: List[float]
    distillation: Dict[str, bool | float]
    loss: str
    delta: float
    max_grad_norm: float


class ModelBPrice:
    """Stacked learner combining engineered features with Model A outputs."""

    def __init__(self, config: ModelBConfig, device: str = "cpu"):
        self.config = config
        self.device = torch.device(device)
        self.models: Dict[str, Dict[float, object]] = {}
        self.backbone: nn.Module | None = None
        self.heads: Dict[str, nn.Linear] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        feature_columns: List[str],
        label_columns: List[str],
        teacher_train_outputs: pd.DataFrame,
        teacher_val_outputs: pd.DataFrame,
    ) -> Dict[str, float]:
        """Fit regression model using stacked teacher features."""
        self.input_dim = len(feature_columns)
        augmented_train, augmented_val, augmented_features = self._augment_with_teacher(
            train_df, val_df, feature_columns, teacher_train_outputs, teacher_val_outputs
        )
        if self.config.model_type == "lgbm_reg":
            return self._fit_lightgbm(
                augmented_train, augmented_val, augmented_features, label_columns
            )
        if self.config.model_type == "mlp_reg":
            return self._fit_mlp(
                augmented_train, augmented_val, augmented_features, label_columns
            )
        raise ValueError(f"Unsupported model type {self.config.model_type}")

    def predict(
        self,
        df: pd.DataFrame,
        feature_columns: List[str],
        teacher_outputs: pd.DataFrame,
        horizons: List[str],
    ) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
        augmented_df = df.copy()
        for col in teacher_outputs.columns:
            augmented_df[col] = teacher_outputs[col].values
        feature_cols = feature_columns + [col for col in teacher_outputs.columns if col != "embedding"]
        predictions = {}
        if self.config.model_type == "lgbm_reg":
            for horizon in horizons:
                for quantile, model in self.models[horizon].items():
                    predictions.setdefault(horizon, {})[quantile] = model.predict(augmented_df[feature_cols])
        else:
            self.backbone.eval()
            with torch.no_grad():
                X = torch.tensor(augmented_df[feature_cols].values, dtype=torch.float32, device=self.device)
                embeddings = self.backbone(X)
                for horizon, head in self.heads.items():
                    output = head(embeddings).cpu().numpy()
                    predictions.setdefault(horizon, {})[0.5] = output
        frames = []
        for horizon, quantile_map in predictions.items():
            for quantile, values in quantile_map.items():
                frames.append(
                    pd.DataFrame(
                        {"horizon": horizon, "quantile": quantile, "prediction": values},
                        index=df.index,
                    )
                )
        return pd.concat(frames).reset_index(drop=True), predictions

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
            horizon = label_col.replace("label_b_", "")
            y_train = train_df[label_col]
            y_val = val_df[label_col]
            self.models[horizon] = {}
            for quantile in self.config.quantile_levels:
                params = self.config.lightgbm_params.copy()
                params["alpha"] = quantile
                model = LGBMRegressor(**params)
                model.fit(X_train, y_train)
                self.models[horizon][quantile] = model
                preds = model.predict(X_val)
                metrics[f"rmse_{horizon}_{quantile}"] = mean_squared_error(y_val, preds, squared=False)
            median_preds = self.models[horizon][0.5].predict(X_val)
            metrics[f"mae_{horizon}"] = mean_absolute_error(y_val, median_preds)
        return metrics

    # ------------------------------------------------------------------ Neural MLP
    def _fit_mlp(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        feature_columns: List[str],
        label_columns: List[str],
    ) -> Dict[str, float]:
        input_dim = len(feature_columns)
        self.backbone = nets.MLP(
            input_dim=input_dim,
            hidden_dims=self.config.hidden_dims,
            output_dim=self.config.hidden_dims[-1],
            dropout=self.config.dropout,
            activation=self.config.activation,
        ).to(self.device)
        self.heads = {
            label_col.replace("label_b_", ""): nn.Linear(self.config.hidden_dims[-1], 1).to(self.device)
            for label_col in label_columns
        }
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        train_loader = self._make_loader(train_df, feature_columns, label_columns)
        val_loader = self._make_loader(val_df, feature_columns, label_columns)

        metrics: Dict[str, float] = {}
        for epoch in range(15):
            self.backbone.train()
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                batch_x = batch_x.to(self.device)
                embeddings = self.backbone(batch_x)
                losses = []
                for idx, (horizon, head) in enumerate(self.heads.items()):
                    preds = head(embeddings).squeeze(-1)
                    loss = self._loss(preds, batch_y[:, idx].to(self.device))
                    losses.append(loss)
                total_loss = torch.stack(losses).mean()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), self.config.max_grad_norm)
                optimizer.step()
        metrics.update(self._evaluate_mlp(val_loader))
        return metrics

    def _make_loader(self, df: pd.DataFrame, feature_columns: List[str], label_columns: List[str]) -> DataLoader:
        X = torch.tensor(df[feature_columns].values, dtype=torch.float32)
        y = torch.tensor(df[label_columns].values, dtype=torch.float32)
        dataset = TensorDataset(X, y)
        return DataLoader(dataset, batch_size=128, shuffle=True)

    def _loss(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.config.loss == "huber":
            delta = self.config.delta
            abs_err = torch.abs(preds - target)
            quadratic = torch.clamp(abs_err, max=delta)
            linear = abs_err - quadratic
            return 0.5 * quadratic**2 + delta * linear
        if self.config.loss == "quantile":
            pinball_losses = []
            for quantile in self.config.quantile_levels:
                errors = target - preds
                pinball_losses.append(
                    torch.max((quantile - 1) * errors, quantile * errors).mean()
                )
            return torch.stack(pinball_losses).mean()
        return torch.nn.functional.mse_loss(preds, target)

    def _evaluate_mlp(self, loader: DataLoader) -> Dict[str, float]:
        self.backbone.eval()
        metrics: Dict[str, float] = {}
        with torch.no_grad():
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                embeddings = self.backbone(batch_x)
                for idx, (horizon, head) in enumerate(self.heads.items()):
                    preds = head(embeddings).squeeze(-1).cpu().numpy()
                    labels = batch_y[:, idx].numpy()
                    metrics[f"rmse_{horizon}"] = mean_squared_error(labels, preds, squared=False)
                    metrics[f"mae_{horizon}"] = mean_absolute_error(labels, preds)
        return metrics

    def parameters(self):
        if self.config.model_type == "lgbm_reg":
            return []
        return list(self.backbone.parameters()) + [p for head in self.heads.values() for p in head.parameters()]

    # ------------------------------------------------------------------ Helpers
    def _augment_with_teacher(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        feature_columns: List[str],
        teacher_train_outputs: pd.DataFrame,
        teacher_val_outputs: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
        augmented_train = train_df.copy()
        augmented_val = val_df.copy()
        teacher_cols = [col for col in teacher_train_outputs.columns if col != "embedding"]
        for col in teacher_cols:
            augmented_train[col] = teacher_train_outputs[col].values
            augmented_val[col] = teacher_val_outputs[col].values
        feature_columns = list(feature_columns) + teacher_cols
        return augmented_train, augmented_val, feature_columns

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        if self.config.model_type == "lgbm_reg":
            for horizon, model_map in self.models.items():
                for quantile, model in model_map.items():
                    joblib.dump(model, path / f"model_b_{horizon}_{quantile}.joblib")
            Path(path, "config.json").write_text(json.dumps({"config": self.config.__dict__, "input_dim": getattr(self, "input_dim", None)}))
        else:
            torch.save(
                {
                    "backbone": self.backbone.state_dict(),
                    "heads": {horizon: head.state_dict() for horizon, head in self.heads.items()},
                    "config": {"config": self.config.__dict__, "input_dim": getattr(self, "input_dim", None)},
                },
                Path(path) / "model_b.pt",
            )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "ModelBPrice":
        path = Path(path)
        if (path / "config.json").exists():
            state = json.loads((path / "config.json").read_text())
            instance = cls(ModelBConfig(**state["config"]), device=device)
            instance.input_dim = state.get("input_dim")
            instance.models = {}
            for file in path.glob("model_b_*.joblib"):
                parts = file.stem.split("_")
                horizon = "_".join(parts[2:-1])
                quantile = float(parts[-1])
                instance.models.setdefault(horizon, {})[quantile] = joblib.load(file)
        else:
            checkpoint = torch.load(path / "model_b.pt", map_location=device)
            state = checkpoint["config"]
            instance = cls(ModelBConfig(**state["config"]), device=device)
            instance.input_dim = state.get("input_dim")
            input_dim = instance.input_dim or instance.config.hidden_dims[0]
            instance.backbone = nets.MLP(
                input_dim=input_dim,
                hidden_dims=instance.config.hidden_dims,
                output_dim=instance.config.hidden_dims[-1],
                dropout=instance.config.dropout,
                activation=instance.config.activation,
            ).to(device)
            instance.backbone.load_state_dict(checkpoint["backbone"])
            instance.heads = {}
            for horizon, state_dict in checkpoint["heads"].items():
                head = nn.Linear(instance.config.hidden_dims[-1], 1).to(device)
                head.load_state_dict(state_dict)
                instance.heads[horizon] = head
        return instance
