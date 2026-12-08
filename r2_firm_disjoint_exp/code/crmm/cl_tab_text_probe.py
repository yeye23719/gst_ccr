"""Frozen tab→text probes for CL target ablation (ridge B / MLP, optional label shortcut)."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from crmm.tier2_b_fit import fit_ridge_tab_to_target


class TabTextMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        h2 = max(hidden // 2, 32)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, h2),
            nn.ReLU(),
            nn.Linear(h2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TabTextProbe(nn.Module):
    """
    Frozen maps z_tab -> text space for contrastive targets:
      - mlp_tab: align to MLP(z_tab) [+ optional label concat]
      - ridge_residual: align to z_text - B(z_tab) (B always ridge)
    """

    def __init__(
        self,
        tab_dim: int,
        text_dim: int,
        probe_label_mode: str = 'none',
        mlp_hidden: int = 128,
    ):
        super().__init__()
        self.tab_dim = tab_dim
        self.text_dim = text_dim
        self.probe_label_mode = probe_label_mode
        self.mlp_in_dim = tab_dim + (2 if probe_label_mode == 'concat_label' else 0)
        self.register_buffer('ridge_weight', torch.zeros(text_dim, tab_dim))
        self.register_buffer('ridge_bias', torch.zeros(text_dim))
        self.mlp = TabTextMLP(self.mlp_in_dim, text_dim, hidden=mlp_hidden)
        self.register_buffer('probe_initialized', torch.tensor(False))

    @property
    def ready(self) -> bool:
        return bool(self.probe_initialized.item())

    def _label_features(self, labels: torch.Tensor | None, batch_size: int, device, dtype) -> torch.Tensor:
        if self.probe_label_mode != 'concat_label':
            return torch.zeros(batch_size, 0, device=device, dtype=dtype)
        if labels is None:
            # Eval / missing labels: neutral shortcut (0.5, 0.5) — contrastive not used at tab-only test.
            return torch.full((batch_size, 2), 0.5, device=device, dtype=dtype)
        y = labels.long().to(device)
        oh = torch.zeros(batch_size, 2, device=device, dtype=dtype)
        oh.scatter_(1, y.unsqueeze(1), 1.0)
        return oh

    def _probe_input(self, z_tab: torch.Tensor, labels: torch.Tensor | None) -> torch.Tensor:
        parts = [z_tab]
        lab = self._label_features(labels, z_tab.size(0), z_tab.device, z_tab.dtype)
        if lab.numel() > 0:
            parts.append(lab)
        return torch.cat(parts, dim=-1) if len(parts) > 1 else z_tab

    def ridge_predict(self, z_tab: torch.Tensor) -> torch.Tensor:
        if self.ridge_weight.numel() == 0:
            return torch.zeros(z_tab.size(0), self.text_dim, device=z_tab.device, dtype=z_tab.dtype)
        return F.linear(z_tab, self.ridge_weight, self.ridge_bias)

    def mlp_predict(self, z_tab: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        return self.mlp(self._probe_input(z_tab, labels))

    def compute_g(self, z_tab: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        """Nonlinear tab-determined LLM semantics: g(z_tab) = MLP(z_tab) - B(z_tab)."""
        return self.mlp_predict(z_tab, labels) - self.ridge_predict(z_tab)

    def compute_ridge_residual(
        self,
        z_text: torch.Tensor,
        z_tab: torch.Tensor,
    ) -> torch.Tensor:
        """Text-side ridge residual: z_text - B(z_tab) (= g + r in decomposition)."""
        return z_text - self.ridge_predict(z_tab)

    def apply_cl_text_target(
        self,
        z_text: torch.Tensor,
        z_tab: torch.Tensor,
        target_mode: str,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if target_mode == 'full' or not self.ready:
            return z_text
        if target_mode == 'mlp_tab':
            return self.mlp_predict(z_tab, labels)
        if target_mode == 'ridge_residual':
            return self.compute_ridge_residual(z_text, z_tab)
        raise ValueError(f'Unknown cl_text_target: {target_mode}')

    def load_payload(self, payload: dict) -> None:
        w = payload['ridge_weight'].float()
        b = payload['ridge_bias'].float()
        self.ridge_weight = w.to(self.ridge_weight.device)
        self.ridge_bias = b.to(self.ridge_bias.device)
        state = payload.get('mlp_state_dict')
        if state is not None:
            self.mlp.load_state_dict({k: v.float().to(self.mlp.net[0].weight.device) for k, v in state.items()})
        meta = payload.get('metadata', {})
        self.probe_label_mode = meta.get('probe_label_mode', self.probe_label_mode)
        self.mlp_in_dim = self.tab_dim + (2 if self.probe_label_mode == 'concat_label' else 0)
        self.probe_initialized.fill_(True)

    def save_payload(self) -> dict:
        return {
            'ridge_weight': self.ridge_weight.cpu(),
            'ridge_bias': self.ridge_bias.cpu(),
            'mlp_state_dict': {k: v.cpu() for k, v in self.mlp.state_dict().items()},
            'metadata': {
                'tab_dim': self.tab_dim,
                'text_dim': self.text_dim,
                'probe_label_mode': self.probe_label_mode,
                'mlp_hidden': self.mlp.net[0].out_features,
            },
        }


def save_tab_text_probe(probe: TabTextProbe, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(probe.save_payload(), path)


def load_tab_text_probe(path: str | Path, probe: TabTextProbe) -> TabTextProbe:
    payload = torch.load(path, map_location='cpu', weights_only=False)
    probe.load_payload(payload)
    return probe


def fit_tab_text_probe(
    z_tab: torch.Tensor,
    z_text: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    probe_label_mode: str = 'none',
    ridge: float = 1e-2,
    mlp_hidden: int = 128,
    mlp_epochs: int = 200,
    mlp_lr: float = 1e-3,
    mlp_batch_size: int = 64,
    seed: int = 42,
) -> TabTextProbe:
    """Fit ridge B and MLP on train embeddings (z_tab -> z_text)."""
    tab_dim = z_tab.size(1)
    text_dim = z_text.size(1)
    probe = TabTextProbe(tab_dim, text_dim, probe_label_mode=probe_label_mode, mlp_hidden=mlp_hidden)

    with torch.no_grad():
        w, b = fit_ridge_tab_to_target(z_tab.float(), z_text.float(), ridge=ridge)
    probe.ridge_weight.copy_(w)
    probe.ridge_bias.copy_(b)

    torch.manual_seed(seed)
    if probe_label_mode == 'concat_label' and labels is not None:
        y = labels.long()
        oh = torch.zeros(len(y), 2)
        oh.scatter_(1, y.unsqueeze(1), 1.0)
        x_mlp = torch.cat([z_tab.float(), oh], dim=-1)
    else:
        x_mlp = z_tab.float()
    y_mlp = z_text.float()

    ds = torch.utils.data.TensorDataset(x_mlp, y_mlp)
    loader = torch.utils.data.DataLoader(ds, batch_size=mlp_batch_size, shuffle=True)
    opt = torch.optim.Adam(probe.mlp.parameters(), lr=mlp_lr)
    loss_fn = nn.MSELoss()
    probe.mlp.train()
    for _ in range(mlp_epochs):
        for xb, yb in loader:
            opt.zero_grad()
            pred = probe.mlp(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
    probe.mlp.eval()
    probe.probe_initialized.fill_(True)
    return probe


def fit_probe_diagnostics(probe: TabTextProbe, z_tab: torch.Tensor, z_text: torch.Tensor, labels: torch.Tensor | None):
    """Return R² and label AUC proxies for logging."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    from sklearn.preprocessing import StandardScaler

    with torch.no_grad():
        ridge_pred = probe.ridge_predict(z_tab).cpu().numpy()
        mlp_pred = probe.mlp_predict(z_tab, labels).cpu().numpy()
    zt = z_text.cpu().numpy()
    r_ridge = zt - ridge_pred
    r_mlp = zt - mlp_pred

    def _r2(pred, y):
        ss_res = ((y - pred) ** 2).sum()
        ss_tot = ((y - y.mean(axis=0)) ** 2).sum() + 1e-12
        return float(1 - ss_res / ss_tot)

    def _auc(feat, y):
        if labels is None or len(np.unique(y)) < 2:
            return float('nan')
        x = StandardScaler().fit_transform(feat)
        prob = cross_val_predict(
            LogisticRegression(max_iter=2000, C=1.0, random_state=42),
            x, y, cv=5, method='predict_proba',
        )[:, 1]
        return float(roc_auc_score(y, prob))

    y = labels.cpu().numpy() if labels is not None else None
    return {
        'r2_ridge': _r2(ridge_pred, zt),
        'r2_mlp': _r2(mlp_pred, zt),
        'auc_label_r_ridge': _auc(r_ridge, y) if y is not None else float('nan'),
        'auc_label_r_mlp': _auc(r_mlp, y) if y is not None else float('nan'),
        'auc_label_mlp_pred': _auc(mlp_pred, y) if y is not None else float('nan'),
    }
