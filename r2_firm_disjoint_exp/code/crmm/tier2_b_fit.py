"""Ridge fit for Tier-2 tab->proj compensator B (d ≈ B z_tab)."""
from __future__ import annotations

from collections.abc import Mapping

import torch


def fit_ridge_tab_to_target(
    z_tab: torch.Tensor,
    target: torch.Tensor,
    ridge: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return weight (D, tab_dim), bias (D,) with target ≈ z_tab @ W.T + b."""
    n, tab_d = z_tab.shape
    d = target.shape[1]
    device = z_tab.device
    dtype = z_tab.dtype
    ones = torch.ones(n, 1, device=device, dtype=dtype)
    x = torch.cat([z_tab, ones], dim=1)
    lam = ridge * torch.eye(tab_d + 1, device=device, dtype=dtype)
    lam[-1, -1] = 0.0
    beta = torch.linalg.solve(x.T @ x + lam, x.T @ target)
    return beta[:tab_d].T.contiguous(), beta[tab_d].contiguous()


@torch.no_grad()
def collect_tab_text_proj(
    model,
    loader,
    device: torch.device,
    max_batches: int | None = None,
):
    """Collect z_tab (512), z_text (768), z_proj (768) on train loader order."""
    contrastive_targets = list(model.contrastive_targets)
    m1 = contrastive_targets[1] if contrastive_targets[0] == 'text' else contrastive_targets[0]
    tabs, texts, projs = [], [], []
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        bd = batch_to_device(batch, device)
        mf = model.modality_features_step(bd)
        z_tab = mf[m1]
        z_text = mf['text']
        if getattr(model, 'contrastive_align', 'tab_up') == 'text_down':
            z_text = model._project_text_for_contrastive(z_text)
            z_proj = z_tab
        else:
            z_proj = model._project_tab_for_contrastive(z_tab)
        tabs.append(z_tab.cpu())
        texts.append(z_text.cpu())
        projs.append(z_proj.cpu())
    return torch.cat(tabs, 0), torch.cat(texts, 0), torch.cat(projs, 0)


def batch_to_device(batch, device: torch.device):
    """Recursively move batch tensors to device (handles nested modality dicts)."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, Mapping):
        return {k: batch_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(batch_to_device(x, device) for x in batch)
    return batch


@torch.no_grad()
def refit_tab_compensator(
    model,
    train_loader,
    device: torch.device,
    ridge: float = 1e-2,
    max_batches: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit B on current encoder: target d = z_text - z_tab_proj."""
    model.eval()
    tab, text, proj = collect_tab_text_proj(model, train_loader, device, max_batches)
    target = text - proj
    return fit_ridge_tab_to_target(tab, target, ridge=ridge)
