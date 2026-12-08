"""Online update of Tier-2 tab compensator B during phase_c3 training."""
import torch
from transformers import TrainerCallback, TrainingArguments, TrainerState, TrainerControl
from transformers.utils import logging

from crmm.tier2_b_fit import refit_tab_compensator

logger = logging.get_logger('transformers')


def _resolve_train_device(model, args: TrainingArguments) -> torch.device:
    """Device for ridge refit; must match model after Trainer/accelerator placement."""
    if getattr(args, 'device', None) is not None:
        return torch.device(args.device)
    return next(model.parameters()).device


class C3Tier2BUpdateCallback(TrainerCallback):
    def __init__(self, train_loader, ridge: float = 1e-2, max_batches: int | None = None):
        self.train_loader = train_loader
        self.ridge = ridge
        self.max_batches = max_batches

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        model = kwargs.get('model')
        if model is None or not hasattr(model, 'c3'):
            return control
        c3 = model.c3
        if not c3.tier2_tab_residual or c3.tier2_b_update == 'frozen':
            return control
        if c3.tier2_residual_mode != 'compensate_tab_proj':
            return control

        device = _resolve_train_device(model, args)
        loader = kwargs.get('train_dataloader') or self.train_loader
        w, b = refit_tab_compensator(
            model, loader, device,
            ridge=self.ridge, max_batches=self.max_batches,
        )
        c3.update_tab_compensator(w, b, mode=c3.tier2_b_update)
        logger.info(
            f'Tier-2 B update ({c3.tier2_b_update}) epoch={state.epoch:.0f} '
            f'||W||={w.norm().item():.4f}'
        )
        model.train()
        return control
