"""Neural-network learner (Section 8.2).

If PyTorch is available and ``models.use_torch_mlp`` is true, a class-weighted MLP
is trained on the Apple-Silicon **MPS** backend (CPU/CUDA fallback). Otherwise the
pipeline transparently uses scikit-learn's ``MLPClassifier`` so the analysis runs
everywhere without a deep-learning stack. Both expose the standard
``fit``/``predict_proba`` sklearn API.
"""

from __future__ import annotations

import numpy as np

from caucasus_cdhw.config import Config
from caucasus_cdhw.utils.io import optional_import


def best_torch_device():  # pragma: no cover - hardware dependent
    torch = optional_import("torch")
    if torch is None:
        return None
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class TorchMLPClassifier:  # pragma: no cover - exercised only when torch present
    """Minimal class-weighted MLP with the sklearn estimator API."""

    def __init__(self, hidden_layers=(128, 64), dropout=0.3, epochs=40,
                 batch_size=2048, lr=1e-3, seed=0):
        self.hidden_layers = tuple(hidden_layers)
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.classes_ = np.array([0, 1])

    def _build(self, n_in):
        import torch.nn as nn

        layers, prev = [], n_in
        for h in self.hidden_layers:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(self.dropout)]
            prev = h
        layers += [nn.Linear(prev, 1)]
        return nn.Sequential(*layers)

    def fit(self, X, y):
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        self.device = best_torch_device() or "cpu"
        X = np.asarray(X, dtype="float32")
        y = np.asarray(y, dtype="float32")
        self.model = self._build(X.shape[1]).to(self.device)
        pos_weight = torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1.0)], device=self.device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        Xt = torch.tensor(X, device=self.device)
        yt = torch.tensor(y, device=self.device).unsqueeze(1)
        n = len(X)
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, self.batch_size):
                bi = perm[s:s + self.batch_size]
                opt.zero_grad()
                out = self.model(Xt[bi])
                loss = loss_fn(out, yt[bi])
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, X):
        import torch

        self.model.eval()
        X = np.asarray(X, dtype="float32")
        with torch.no_grad():
            logits = self.model(torch.tensor(X, device=self.device)).cpu().numpy().ravel()
        p = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_mlp(cfg: Config, seed: int | None = None):
    """Return an MLP estimator: TorchMLP if requested+available, else sklearn.

    ``seed`` overrides ``cfg.project.random_seed`` for weight initialisation and
    mini-batch shuffling (used by the multi-seed robustness runs).
    """
    m = cfg.models.mlp
    resolved_seed = int(cfg.project.random_seed) if seed is None else int(seed)
    torch = optional_import("torch")
    if bool(cfg.models.use_torch_mlp) and torch is not None:
        return TorchMLPClassifier(
            hidden_layers=tuple(m.hidden_layers), dropout=float(m.dropout),
            epochs=int(m.epochs), batch_size=int(m.batch_size), lr=float(m.learning_rate),
            seed=resolved_seed,
        )
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(
        hidden_layer_sizes=tuple(m.hidden_layers), alpha=1e-4,
        learning_rate_init=float(m.learning_rate), max_iter=int(m.get("max_iter", 200)),
        early_stopping=True, n_iter_no_change=8, random_state=resolved_seed,
    )
