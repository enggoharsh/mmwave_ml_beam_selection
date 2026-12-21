"""Random Forest (Scikit-learn) and Multi-Layer Perceptron (PyTorch) beam predictors."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class BeamMLPNet(nn.Module):
    """Beginner-friendly Multi-Layer Perceptron (MLP) for DFT beam classification.

    Takes the coarse probe & context feature vector and outputs logits over all M
    candidate narrow DFT beams.
    """

    def __init__(self, input_dim: int, num_beams: int, hidden_dims: tuple[int, ...] = (256, 256, 128)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim

        for hidden_size in hidden_dims:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU())
            in_features = hidden_size

        layers.append(nn.Linear(in_features, num_beams))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class RandomForestBeamPredictor:
    """Wrapper around Scikit-learn's RandomForestClassifier for beam prediction."""

    def __init__(self, n_estimators: int = 200, max_depth: int = 24, random_state: int = 42) -> None:
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = self.model.predict_proba(X)
        if probs.shape[1] == 64:
            return probs
        full_probs = np.zeros((X.shape[0], 64), dtype=np.float64)
        for col_idx, cls_id in enumerate(self.model.classes_):
            full_probs[:, int(cls_id)] = probs[:, col_idx]
        return full_probs

    def predict_topk(self, X: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
        probs = self.predict_proba(X)
        top1 = np.argmax(probs, axis=1)
        topk = np.argsort(-probs, axis=1)[:, :k]
        return top1, topk


class PyTorchMLPBeamPredictor:
    """Standard PyTorch training and inference wrapper for the BeamMLPNet."""

    def __init__(
        self,
        input_dim: int,
        num_beams: int = 64,
        lr: float = 2e-3,
        batch_size: int = 256,
        epochs: int = 55,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = torch.device("cpu")
        self.scaler = StandardScaler()
        self.model = BeamMLPNet(input_dim=input_dim, num_beams=num_beams).to(self.device)
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.train_losses: list[float] = []
        self.val_accuracies: list[float] = []

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> None:
        X_train_scaled = self.scaler.fit_transform(X_train).astype(np.float32)
        train_ds = TensorDataset(
            torch.from_numpy(X_train_scaled),
            torch.from_numpy(y_train.astype(np.int64)),
        )
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        best_state = None
        best_val_acc = -1.0

        for _epoch in range(self.epochs):
            self.model.train()
            running_loss = 0.0
            total_items = 0

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item()) * batch_x.size(0)
                total_items += batch_x.size(0)

            scheduler.step()
            self.train_losses.append(running_loss / max(total_items, 1))

            if X_val is not None and y_val is not None:
                val_top1, _ = self.predict_topk(X_val, k=1)
                val_acc = 100.0 * float(np.mean(val_top1 == y_val))
                self.val_accuracies.append(val_acc)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

        if best_state is not None:
            self.model.load_state_dict(best_state)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        X_scaled = self.scaler.transform(X).astype(np.float32)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(X_scaled).to(self.device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    def predict_topk(self, X: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
        probs = self.predict_proba(X)
        top1 = np.argmax(probs, axis=1)
        topk = np.argsort(-probs, axis=1)[:, :k]
        return top1, topk
