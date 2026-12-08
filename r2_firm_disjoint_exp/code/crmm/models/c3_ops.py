"""C³ Collapse / Corrupt helpers (Tier 1 + Tier 2 structured + stats transforms)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

COLLAPSE_TRANSFORMS = ('mean', 'diag_whiten', 'cca_k1', 'diag_whiten_cca')
COLLAPSE_POLICIES = ('tier1_mean', 'tier2_structured')


class C3Helper(nn.Module):
    """
    Collapse removes modality nuisance before cls / contrastive paths.
    Tier 1: global mean (+ optional class-conditional, legacy).
    Tier 2: global mean + sector/agency means + frozen tab->text linear residual (text cts only).
    """

    def __init__(
        self,
        tab_dim: int,
        text_dim: int,
        c3_mode: str = 'off',
        corrupt_std: float = 0.05,
        cls_mode: str = 'off',
        cls_corrupt_std: float = 0.05,
        cls_collapse: bool = True,
    ):
        super().__init__()
        self.tab_dim = tab_dim
        self.text_dim = text_dim
        self.c3_mode = c3_mode
        self.corrupt_std = corrupt_std
        self.c3_cls_mode = cls_mode
        self.cls_corrupt_std = cls_corrupt_std
        self.cls_collapse = cls_collapse
        self.class_conditional = False
        self.collapse_policy = 'tier1_mean'
        self.tier2_tab_residual = False
        self.tier2_metadata_cts = False
        self.tier2_metadata_cls = False
        self.tier2_residual_mode = 'subtract_text'
        self.tier2_alpha = 0.5
        self.tier2_metadata_alpha = 0.5
        self.tier2_metadata_on_text = True
        self.tier2_b_update = 'frozen'
        self.tier2_ema_momentum = 0.9
        self.collapse_transform = 'mean'
        self.collapse_transform_cls = None
        self.collapse_transform_cts = None
        self.std_eps = 1e-4
        self.n_sectors = 0
        self.n_agencies = 0
        self.sector_unk_id = 0
        self.agency_unk_id = 0

        self.register_buffer('mean_tab', torch.zeros(tab_dim))
        self.register_buffer('mean_text', torch.zeros(text_dim))
        self.register_buffer('mean_tab_proj', torch.zeros(text_dim))
        self.register_buffer('std_tab', torch.ones(tab_dim))
        self.register_buffer('std_text', torch.ones(text_dim))
        self.register_buffer('std_tab_proj', torch.ones(text_dim))
        self.register_buffer('cca_tab_proj_dir', torch.zeros(text_dim))
        self.register_buffer('cca_text_dir', torch.zeros(text_dim))
        self.register_buffer('mean_tab_class', torch.zeros(2, tab_dim))
        self.register_buffer('mean_text_class', torch.zeros(2, text_dim))
        self.register_buffer('mean_tab_proj_class', torch.zeros(2, text_dim))
        self.register_buffer('mean_tab_inference', torch.zeros(tab_dim))
        self.register_buffer('mean_text_inference', torch.zeros(text_dim))
        self.register_buffer('mean_tab_proj_inference', torch.zeros(text_dim))
        self.register_buffer('mean_text_sector', torch.zeros(0, text_dim))
        self.register_buffer('mean_tab_proj_sector', torch.zeros(0, text_dim))
        self.register_buffer('mean_tab_sector', torch.zeros(0, tab_dim))
        self.register_buffer('mean_text_agency', torch.zeros(0, text_dim))
        self.register_buffer('mean_tab_proj_agency', torch.zeros(0, text_dim))
        self.register_buffer('mean_text_sector_inference', torch.zeros(text_dim))
        self.register_buffer('mean_tab_proj_sector_inference', torch.zeros(text_dim))
        self.register_buffer('mean_tab_sector_inference', torch.zeros(tab_dim))
        self.register_buffer('mean_text_agency_inference', torch.zeros(text_dim))
        self.register_buffer('mean_tab_proj_agency_inference', torch.zeros(text_dim))
        self.register_buffer('tab_to_text_weight', torch.zeros(text_dim, tab_dim))
        self.register_buffer('tab_to_text_bias', torch.zeros(text_dim))
        self.register_buffer('means_initialized', torch.tensor(False))

    @property
    def collapse_enabled(self) -> bool:
        if not bool(self.means_initialized.item()):
            return False
        return self.c3_mode in ('collapse', 'corrupt', 'full')

    @property
    def corrupt_enabled(self) -> bool:
        return self.c3_mode in ('corrupt', 'full') and self.training

    @property
    def cls_corrupt_enabled(self) -> bool:
        return self.c3_cls_mode == 'corrupt' and self.training

    def _collapse_enabled_for(self, which: str, branch: str) -> bool:
        if not bool(self.means_initialized.item()):
            return False
        if branch == 'cls':
            if not self.cls_collapse:
                return False
            return self.c3_mode in ('collapse', 'full')
        if branch == 'cts' and which == 'text':
            return self.c3_mode in ('collapse', 'corrupt', 'full')
        if branch == 'cts' and which == 'tab_proj':
            return self.c3_mode in ('collapse', 'full')
        return False

    def _set_inference_means_from_class(self) -> None:
        self.mean_tab_inference.copy_(self.mean_tab_class.mean(dim=0))
        self.mean_text_inference.copy_(self.mean_text_class.mean(dim=0))
        self.mean_tab_proj_inference.copy_(self.mean_tab_proj_class.mean(dim=0))

    def _set_tier2_inference_means(self) -> None:
        if self.mean_text_sector.numel() > 0:
            self.mean_text_sector_inference.copy_(self.mean_text_sector.mean(dim=0))
            self.mean_tab_proj_sector_inference.copy_(self.mean_tab_proj_sector.mean(dim=0))
            self.mean_tab_sector_inference.copy_(self.mean_tab_sector.mean(dim=0))
        if self.mean_text_agency.numel() > 0:
            self.mean_text_agency_inference.copy_(self.mean_text_agency.mean(dim=0))
            self.mean_tab_proj_agency_inference.copy_(self.mean_tab_proj_agency.mean(dim=0))

    def load_means(self, path: str) -> None:
        self.load_stats(path)

    def load_stats(self, path: str) -> None:
        payload = torch.load(path, map_location='cpu')
        self.class_conditional = bool(payload.get('class_conditional', False))
        self.collapse_policy = payload.get('collapse_policy', 'tier1_mean')
        self.tier2_tab_residual = bool(payload.get('tier2_tab_residual', False))
        self.tier2_metadata_cts = bool(payload.get('tier2_metadata_cts', False))
        self.tier2_metadata_cls = bool(payload.get('tier2_metadata_cls', False))
        self.tier2_residual_mode = payload.get('tier2_residual_mode', 'subtract_text')
        self.tier2_alpha = float(payload.get('tier2_alpha', 0.5))
        self.tier2_metadata_alpha = float(payload.get('tier2_metadata_alpha', 0.5))
        self.tier2_metadata_on_text = bool(payload.get('tier2_metadata_on_text', True))
        self.tier2_b_update = payload.get('tier2_b_update', 'frozen')
        self.tier2_ema_momentum = float(payload.get('tier2_ema_momentum', 0.9))
        self.collapse_transform = payload.get('collapse_transform', 'mean')
        self.collapse_transform_cls = payload.get('collapse_transform_cls')
        self.collapse_transform_cts = payload.get('collapse_transform_cts')
        self.std_eps = float(payload.get('std_eps', 1e-4))
        self.n_sectors = int(payload.get('n_sectors', 0))
        self.n_agencies = int(payload.get('n_agencies', 0))
        self.sector_unk_id = int(payload.get('sector_unk_id', self.n_sectors))
        self.agency_unk_id = int(payload.get('agency_unk_id', self.n_agencies))

        for key in ('mean_tab', 'mean_text', 'mean_tab_proj'):
            if key not in payload:
                raise KeyError(f'Missing {key} in {path}')
            getattr(self, key).copy_(payload[key].float().view_as(getattr(self, key)))

        for key in ('std_tab', 'std_text', 'std_tab_proj'):
            if key in payload:
                getattr(self, key).copy_(payload[key].float().view_as(getattr(self, key)))

        if 'cca_tab_proj_dir' in payload:
            self.cca_tab_proj_dir.copy_(payload['cca_tab_proj_dir'].float().view_as(self.cca_tab_proj_dir))
        if 'cca_text_dir' in payload:
            self.cca_text_dir.copy_(payload['cca_text_dir'].float().view_as(self.cca_text_dir))

        if self.class_conditional:
            for key in ('mean_tab_class', 'mean_text_class', 'mean_tab_proj_class'):
                if key not in payload:
                    raise KeyError(f'Missing {key} in class-conditional {path}')
                getattr(self, key).copy_(payload[key].float().view_as(getattr(self, key)))
            self._set_inference_means_from_class()
        else:
            self.mean_tab_inference.copy_(self.mean_tab)
            self.mean_text_inference.copy_(self.mean_text)
            self.mean_tab_proj_inference.copy_(self.mean_tab_proj)

        self._load_tier2_buffers(payload)
        self.means_initialized.fill_(True)

    def _load_tier2_buffers(self, payload: dict) -> None:
        if self.collapse_policy != 'tier2_structured':
            return
        for key in (
            'mean_text_sector', 'mean_tab_proj_sector', 'mean_tab_sector',
            'mean_text_agency', 'mean_tab_proj_agency',
        ):
            if key in payload and payload[key] is not None:
                t = payload[key].float()
                getattr(self, key).resize_(t.shape)
                getattr(self, key).copy_(t)
        if 'tab_to_text_weight' in payload:
            w = payload['tab_to_text_weight'].float()
            self.tab_to_text_weight.resize_(w.shape)
            self.tab_to_text_weight.copy_(w)
        if 'tab_to_text_bias' in payload:
            b = payload['tab_to_text_bias'].float()
            self.tab_to_text_bias.resize_(b.shape)
            self.tab_to_text_bias.copy_(b)
        self._set_tier2_inference_means()

    def update_tab_compensator(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        mode: str = 'epoch_ridge',
    ) -> None:
        dev = self.tab_to_text_weight.device
        w = weight.float().to(dev).view_as(self.tab_to_text_weight)
        b = bias.float().to(dev).view_as(self.tab_to_text_bias)
        if mode == 'ema' and self.tab_to_text_weight.numel() > 0:
            m = self.tier2_ema_momentum
            w = m * self.tab_to_text_weight + (1.0 - m) * w
            b = m * self.tab_to_text_bias + (1.0 - m) * b
        self.tab_to_text_weight.resize_(w.shape)
        self.tab_to_text_bias.resize_(b.shape)
        self.tab_to_text_weight.copy_(w)
        self.tab_to_text_bias.copy_(b)

    def _transform_name(self, branch: str) -> str:
        if branch == 'cls':
            return self.collapse_transform_cls or self.collapse_transform
        return self.collapse_transform_cts or self.collapse_transform

    def _expand_vec(self, vec: torch.Tensor, batch_size: int) -> torch.Tensor:
        return vec.unsqueeze(0).expand(batch_size, -1)

    def _lookup_group(
        self,
        table: torch.Tensor,
        ids: torch.Tensor,
        unk_id: int,
        inference_vec: torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if table.numel() == 0 or ids is None:
            return torch.zeros(batch_size, table.shape[-1] if table.dim() > 1 else 0, device=device)
        ids = ids.long().to(device)
        out = torch.zeros(batch_size, table.size(-1), device=device, dtype=table.dtype)
        known = ids != unk_id
        if known.any():
            safe = ids.clamp(max=max(table.size(0) - 1, 0))
            out[known] = table[safe[known]]
        if (~known).any():
            out[~known] = inference_vec.to(device)
        return out

    def _mean_vec(self, which: str, labels: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
        if which == 'tab':
            if self.class_conditional and labels is not None and self.training:
                return self.mean_tab_class[labels.long().to(device)]
            if self.class_conditional:
                return self._expand_vec(self.mean_tab_inference.to(device), batch_size)
            return self._expand_vec(self.mean_tab.to(device), batch_size)
        if which == 'text':
            if self.class_conditional and labels is not None and self.training:
                return self.mean_text_class[labels.long().to(device)]
            if self.class_conditional:
                return self._expand_vec(self.mean_text_inference.to(device), batch_size)
            return self._expand_vec(self.mean_text.to(device), batch_size)
        if self.class_conditional and labels is not None and self.training:
            return self.mean_tab_proj_class[labels.long().to(device)]
        if self.class_conditional:
            return self._expand_vec(self.mean_tab_proj_inference.to(device), batch_size)
        return self._expand_vec(self.mean_tab_proj.to(device), batch_size)

    def _metadata_offset(
        self,
        which: str,
        branch: str,
        sector_id: torch.Tensor,
        agency_id: torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        use_cts = branch == 'cts' and self.tier2_metadata_cts
        use_cls = branch == 'cls' and self.tier2_metadata_cls
        if which == 'text' and not self.tier2_metadata_on_text:
            return torch.zeros(batch_size, self._which_dim(which), device=device)
        if not (use_cts or use_cls):
            return torch.zeros(batch_size, self._which_dim(which), device=device)

        off = torch.zeros(batch_size, self._which_dim(which), device=device)
        if which == 'tab':
            sec_tab = self.mean_tab_sector
            ag_tab = None
            sec_inf = self.mean_tab_sector_inference
            ag_inf = None
        elif which == 'text':
            sec_tab = self.mean_text_sector
            ag_tab = self.mean_text_agency
            sec_inf = self.mean_text_sector_inference
            ag_inf = self.mean_text_agency_inference
        else:
            sec_tab = self.mean_tab_proj_sector
            ag_tab = self.mean_tab_proj_agency
            sec_inf = self.mean_tab_proj_sector_inference
            ag_inf = self.mean_tab_proj_agency_inference

        if use_cts or use_cls:
            off = off + self._lookup_group(
                sec_tab, sector_id, self.sector_unk_id, sec_inf, batch_size, device,
            )
        if (use_cts and which != 'tab') and ag_tab is not None and ag_tab.numel() > 0:
            off = off + self._lookup_group(
                ag_tab, agency_id, self.agency_unk_id, ag_inf, batch_size, device,
            )
        if self.tier2_metadata_alpha != 1.0:
            off = off * self.tier2_metadata_alpha
        return off

    def _which_dim(self, which: str) -> int:
        if which == 'tab':
            return self.tab_dim
        return self.text_dim

    def _std_vec(self, which: str, device: torch.device) -> torch.Tensor:
        if which == 'tab':
            return self.std_tab.to(device)
        if which == 'text':
            return self.std_text.to(device)
        return self.std_tab_proj.to(device)

    def _remove_cca(self, z: torch.Tensor, which: str) -> torch.Tensor:
        if which == 'tab_proj':
            u = self.cca_tab_proj_dir.to(z.device)
        else:
            u = self.cca_text_dir.to(z.device)
        if u.norm() < 1e-8:
            return z
        u = u / u.norm()
        coef = (z * u.unsqueeze(0)).sum(dim=-1, keepdim=True)
        return z - coef * u.unsqueeze(0)

    def _tab_residual(self, z_tab: torch.Tensor) -> torch.Tensor:
        if not self.tier2_tab_residual or z_tab is None:
            return torch.zeros(z_tab.size(0), self.text_dim, device=z_tab.device, dtype=z_tab.dtype)
        if self.tab_to_text_weight.numel() == 0:
            return torch.zeros(z_tab.size(0), self.text_dim, device=z_tab.device, dtype=z_tab.dtype)
        return F.linear(z_tab, self.tab_to_text_weight, self.tab_to_text_bias)

    def _collapse(
        self,
        z: torch.Tensor,
        which: str,
        branch: str,
        labels: torch.Tensor = None,
        z_tab: torch.Tensor = None,
        sector_id: torch.Tensor = None,
        agency_id: torch.Tensor = None,
    ) -> torch.Tensor:
        if not self._collapse_enabled_for(which, branch):
            return z
        tname = self._transform_name(branch)
        b = z.size(0)
        device = z.device
        mu = self._mean_vec(which, labels, b, device)
        if self.collapse_policy == 'tier2_structured':
            mu = mu + self._metadata_offset(which, branch, sector_id, agency_id, b, device)
        zc = z - mu

        if (
            self.collapse_policy == 'tier2_structured'
            and self.tier2_tab_residual
            and branch == 'cts'
            and which == 'text'
            and z_tab is not None
            and self.tier2_residual_mode == 'subtract_text'
        ):
            zc = zc - self._tab_residual(z_tab)

        if (
            self.collapse_policy == 'tier2_structured'
            and self.tier2_tab_residual
            and branch == 'cts'
            and which == 'tab_proj'
            and z_tab is not None
            and self.tier2_residual_mode == 'compensate_tab_proj'
        ):
            zc = zc + self.tier2_alpha * self._tab_residual(z_tab)

        if tname == 'mean':
            return zc

        if tname in ('diag_whiten', 'diag_whiten_cca'):
            std = self._std_vec(which, device)
            zc = zc / (std.unsqueeze(0) + self.std_eps)

        if tname in ('cca_k1', 'diag_whiten_cca') and which in ('tab_proj', 'text'):
            zc = self._remove_cca(zc, which)

        return zc

    def apply_classification(
        self,
        z_tab: torch.Tensor,
        labels: torch.Tensor = None,
        sector_id: torch.Tensor = None,
        agency_id: torch.Tensor = None,
    ) -> torch.Tensor:
        if self.cls_corrupt_enabled:
            return z_tab + torch.randn_like(z_tab) * self.cls_corrupt_std
        return self._collapse(
            z_tab, 'tab', 'cls', labels,
            z_tab=z_tab, sector_id=sector_id, agency_id=agency_id,
        )

    def apply_contrastive_tab_proj(
        self,
        z_tab_proj: torch.Tensor,
        labels: torch.Tensor = None,
        sector_id: torch.Tensor = None,
        agency_id: torch.Tensor = None,
        z_tab: torch.Tensor = None,
    ) -> torch.Tensor:
        return self._collapse(
            z_tab_proj, 'tab_proj', 'cts', labels,
            z_tab=z_tab, sector_id=sector_id, agency_id=agency_id,
        )

    def apply_contrastive_text(
        self,
        z_text: torch.Tensor,
        labels: torch.Tensor = None,
        z_tab: torch.Tensor = None,
        sector_id: torch.Tensor = None,
        agency_id: torch.Tensor = None,
    ) -> torch.Tensor:
        z = self._collapse(
            z_text, 'text', 'cts', labels,
            z_tab=z_tab, sector_id=sector_id, agency_id=agency_id,
        )
        if self.corrupt_enabled:
            z = z + torch.randn_like(z) * self.corrupt_std
        return z
