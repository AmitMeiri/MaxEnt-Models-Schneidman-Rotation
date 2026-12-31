"""
Two-layer MLP decoder mapping a binary neural population response vector `r`
(shape `(B, N)`) to a scalar normalized movie time in `[0, 1]` via a sigmoid
output activation.
"""

from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class MLPTimeDecoder(nn.Module):
    """Two-layer MLP (Linear -> ReLU -> Dropout -> Linear -> Sigmoid) outputting time in (0, 1)."""

    def __init__(self, n_neurons: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.n_neurons = int(n_neurons)
        self.hidden_dim = int(hidden_dim)
        self.dropout_p = float(dropout)
        self.net = nn.Sequential(
            nn.Linear(self.n_neurons, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def fit(
        self,
        r_train: Union[np.ndarray, torch.Tensor],
        t_train: Union[np.ndarray, torch.Tensor],
        epochs: int = 35,
        batch_size: int = 256,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Dict[str, List[float]]:
        """
        Train the 2-layer MLP decoder with MSE loss on `(r_train, t_train)` where
        `t_train` is normalized movie time in `[0, 1]`.
        """
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        dev = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.to(dev)

        x_t = torch.as_tensor(r_train, dtype=torch.float32)
        y_t = torch.as_tensor(t_train, dtype=torch.float32)
        loader = DataLoader(TensorDataset(x_t, y_t), batch_size=batch_size, shuffle=True)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        loss_history: List[float] = []
        self.train()
        for _ in range(epochs):
            running = 0.0
            n_seen = 0
            for xb, yb in loader:
                xb = xb.to(dev)
                yb = yb.to(dev)
                optimizer.zero_grad()
                preds = self.forward(xb)
                loss = criterion(preds, yb)
                loss.backward()
                optimizer.step()
                running += float(loss.item()) * xb.shape[0]
                n_seen += xb.shape[0]
            scheduler.step()
            loss_history.append(running / max(1, n_seen))

        self.eval()
        return {"loss_history": loss_history}

    @torch.no_grad()
    def predict_normalized_time(self, r_test: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """Return predicted normalized movie time in `(0, 1)` as a 1D float64 array."""
        self.eval()
        dev = next(self.parameters()).device
        x_t = torch.as_tensor(r_test, dtype=torch.float32, device=dev)
        return self.forward(x_t).detach().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def predict_frames(
        self, r_test: Union[np.ndarray, torch.Tensor], n_stimuli: int
    ) -> np.ndarray:
        """Map predicted normalized time `[0, 1]` to integer frame indices `0..n_stimuli-1`."""
        t_hat = self.predict_normalized_time(r_test)
        frames = np.rint(t_hat * float(n_stimuli - 1)).astype(np.int64)
        return np.clip(frames, 0, n_stimuli - 1)
