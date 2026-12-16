"""Attention-pooling regression head over frozen ESM-2 per-residue states.

The ESM backbone stays frozen: only this head trains. That is a deliberate
restriction -- on an 8 GB GPU, fine-tuning ESM-2 650M would need gradient
checkpointing and a batch size of 1, and the point of this model is the
attention weights, which double as the per-residue saliency the structure
explorer paints.

The attention weights are an explanation of THIS head's pooling, not a claim
about which residues physically determine stability. They say where the head
looked, nothing more.
"""
from __future__ import annotations

import numpy as np


def _torch():
    import torch
    return torch


class AttentionPoolRegressor:
    """Trains a small attention-pooling head. Wraps torch so the rest of the
    codebase (and the test suite) imports cleanly without it installed."""

    def __init__(self, dim: int, *, hidden: int = 256, dropout: float = 0.1,
                 lr: float = 1e-3, weight_decay: float = 1e-4, epochs: int = 60,
                 batch_size: int = 32, patience: int = 10, seed: int = 0,
                 device: str = "auto"):
        torch = _torch()
        nn = torch.nn

        self.cfg = dict(dim=dim, hidden=hidden, dropout=dropout, lr=lr,
                        weight_decay=weight_decay, epochs=epochs,
                        batch_size=batch_size, patience=patience, seed=seed)
        torch.manual_seed(seed)
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") \
            if device == "auto" else device

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden),
                                          nn.GELU(), nn.Dropout(dropout))
                self.attn = nn.Linear(hidden, 1)
                self.out = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(),
                                         nn.Dropout(dropout), nn.Linear(hidden // 2, 1))

            def forward(self, x, mask):
                h = self.proj(x)                               # [B, L, H]
                logits = self.attn(h).squeeze(-1)              # [B, L]
                logits = logits.masked_fill(mask == 0, float("-inf"))
                w = torch.softmax(logits, dim=1)                # [B, L]
                pooled = (h * w.unsqueeze(-1)).sum(1)           # [B, H]
                return self.out(pooled).squeeze(-1), w

        self.net = _Net().to(self.device)
        self.y_mean = 0.0
        self.y_std = 1.0
        self.history: list[dict] = []

    def _batches(self, X, mask, y, bs, shuffle):
        torch = _torch()
        n = X.shape[0]
        idx = torch.randperm(n) if shuffle else torch.arange(n)
        for i in range(0, n, bs):
            j = idx[i:i + bs]
            yield X[j], mask[j], (None if y is None else y[j])

    def fit(self, Xtr, mtr, ytr, Xva, mva, yva):
        torch = _torch()
        dev = self.device
        self.y_mean, self.y_std = float(np.mean(ytr)), float(np.std(ytr)) or 1.0

        Xtr = torch.as_tensor(Xtr, dtype=torch.float32, device=dev)
        mtr = torch.as_tensor(mtr, dtype=torch.float32, device=dev)
        ytr_t = torch.as_tensor((np.asarray(ytr) - self.y_mean) / self.y_std,
                                dtype=torch.float32, device=dev)
        Xva = torch.as_tensor(Xva, dtype=torch.float32, device=dev)
        mva = torch.as_tensor(mva, dtype=torch.float32, device=dev)
        yva_t = torch.as_tensor((np.asarray(yva) - self.y_mean) / self.y_std,
                                dtype=torch.float32, device=dev)

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.cfg["lr"],
                                weight_decay=self.cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5)
        lossf = torch.nn.HuberLoss(delta=1.0)

        best_val, best_state, bad = float("inf"), None, 0
        for ep in range(self.cfg["epochs"]):
            self.net.train()
            tr_loss, nb = 0.0, 0
            for xb, mb, yb in self._batches(Xtr, mtr, ytr_t, self.cfg["batch_size"], True):
                opt.zero_grad()
                pred, _ = self.net(xb, mb)
                loss = lossf(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tr_loss += float(loss); nb += 1

            self.net.eval()
            with torch.no_grad():
                vp, _ = self.net(Xva, mva)
                val = float(lossf(vp, yva_t))
            sched.step(val)
            self.history.append({"epoch": ep, "train_loss": round(tr_loss / max(nb, 1), 5),
                                 "val_loss": round(val, 5)})

            if val < best_val - 1e-5:
                best_val, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.cfg["patience"]:
                    self.history.append({"early_stop_epoch": ep})
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, X, mask):
        torch = _torch()
        self.net.eval()
        with torch.no_grad():
            p, _ = self.net(torch.as_tensor(X, dtype=torch.float32, device=self.device),
                            torch.as_tensor(mask, dtype=torch.float32, device=self.device))
        return p.cpu().numpy() * self.y_std + self.y_mean

    def attention(self, X, mask) -> np.ndarray:
        """Per-residue attention weights, [B, L]. This is the explorer's saliency."""
        torch = _torch()
        self.net.eval()
        with torch.no_grad():
            _, w = self.net(torch.as_tensor(X, dtype=torch.float32, device=self.device),
                            torch.as_tensor(mask, dtype=torch.float32, device=self.device))
        return w.cpu().numpy()

    def save(self, path) -> None:
        torch = _torch()
        torch.save({"state_dict": self.net.state_dict(), "cfg": self.cfg,
                    "y_mean": self.y_mean, "y_std": self.y_std}, path)
