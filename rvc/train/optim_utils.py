from contextlib import contextmanager
import torch


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def build_optimizers(
    net_g,
    net_d,
    optimizer_name="AdamW",
    learning_rate=1e-4,
    betas=(0.8, 0.99),
    eps=1e-9,
    g_lr_coeff=1.0,
    d_lr_coeff=1.0,
    train_dtype=torch.float32,
):
    """Build generator and discriminator optimizers with optional TTUR scaling."""
    name = (optimizer_name or "AdamW").strip()
    if name == "AnyPrecisionAdamW":
        if train_dtype == torch.bfloat16:
            from rvc.train.anyprecision_optimizer import AnyPrecisionAdamW

            optim_cls = AnyPrecisionAdamW
        else:
            print(
                f"Warning: AnyPrecisionAdamW requires bfloat16 (got {train_dtype}); falling back to AdamW."
            )
            optim_cls = torch.optim.AdamW
    elif name == "RAdam":
        optim_cls = torch.optim.RAdam
    elif name == "AdamW":
        optim_cls = torch.optim.AdamW
    else:
        raise ValueError(
            f"Unsupported optimizer '{optimizer_name}'. Choose from AdamW, RAdam, AnyPrecisionAdamW."
        )

    optim_g = optim_cls(
        net_g.parameters(),
        lr=learning_rate * g_lr_coeff,
        betas=tuple(betas),
        eps=eps,
    )
    optim_d = optim_cls(
        net_d.parameters(),
        lr=learning_rate * d_lr_coeff,
        betas=tuple(betas),
        eps=eps,
    )
    return optim_g, optim_d


def _build_single_scheduler(
    optimizer,
    total_epoch,
    epoch_str,
    lr_decay,
    use_cosine_lr=False,
    warmup_epochs=0,
    eta_min=1e-6,
):
    if not use_cosine_lr:
        return torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=lr_decay, last_epoch=epoch_str - 2
        )

    # Ensure initial_lr exists even when resuming from checkpoints saved without it.
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])

    total_epoch = max(1, int(total_epoch))
    warmup_epochs = max(0, int(warmup_epochs))
    if warmup_epochs > 0 and warmup_epochs < total_epoch:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, total_epoch - warmup_epochs),
            eta_min=eta_min,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epoch,
            eta_min=eta_min,
        )

    # Advance cleanly when resuming so SequentialLR/CosineAnnealingLR matches epoch_str.
    completed_epochs = max(0, int(epoch_str) - 1)
    for _ in range(completed_epochs):
        scheduler.step()
    return scheduler


def build_schedulers(
    optim_g,
    optim_d,
    total_epoch,
    epoch_str,
    lr_decay,
    use_cosine_lr=False,
    warmup_epochs=0,
    eta_min=1e-6,
):
    """Create LR schedulers for Generator and Discriminator."""
    scheduler_g = _build_single_scheduler(
        optim_g,
        total_epoch=total_epoch,
        epoch_str=epoch_str,
        lr_decay=lr_decay,
        use_cosine_lr=use_cosine_lr,
        warmup_epochs=warmup_epochs,
        eta_min=eta_min,
    )
    scheduler_d = _build_single_scheduler(
        optim_d,
        total_epoch=total_epoch,
        epoch_str=epoch_str,
        lr_decay=lr_decay,
        use_cosine_lr=use_cosine_lr,
        warmup_epochs=warmup_epochs,
        eta_min=eta_min,
    )
    return scheduler_g, scheduler_d


class ModelEMA:
    """Exponential Moving Average of Generator parameters in FP32."""

    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {}
        self.reset_from_model(model)

    def reset_from_model(self, model):
        """Initialize or reset shadow weights from the given model."""
        self.updates = 0
        raw_model = _unwrap_model(model)
        self.shadow = {
            k: v.detach().float().clone()
            for k, v in raw_model.state_dict().items()
        }

    def update(self, model):
        """Update shadow weights after an optimizer step."""
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        raw_model = _unwrap_model(model)
        with torch.no_grad():
            for k, v in raw_model.state_dict().items():
                src = v.detach()
                if k not in self.shadow:
                    self.shadow[k] = src.float().clone()
                elif torch.is_floating_point(self.shadow[k]):
                    self.shadow[k].mul_(d).add_(src.float(), alpha=1.0 - d)
                else:
                    self.shadow[k].copy_(src)

    def state_dict(self):
        return {
            "decay": self.decay,
            "updates": self.updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state):
        if not state:
            return
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
        loaded_shadow = state.get("shadow", {})
        for k, target in self.shadow.items():
            if k in loaded_shadow and loaded_shadow[k].shape == target.shape:
                target.copy_(loaded_shadow[k].to(device=target.device, dtype=target.dtype))

    def export_state_dict(self, model):
        """Return state dict matching model dtypes using EMA shadow weights."""
        raw_model = _unwrap_model(model)
        return {
            k: self.shadow[k].to(device=v.device, dtype=v.dtype).clone()
            if k in self.shadow
            else v.detach().clone()
            for k, v in raw_model.state_dict().items()
        }

    @contextmanager
    def average_parameters(self, model):
        """Temporarily swap model parameters with EMA shadow weights for evaluation."""
        raw_model = _unwrap_model(model)
        backup = {k: v.detach().clone() for k, v in raw_model.state_dict().items()}
        ema_state = {
            k: self.shadow[k].to(device=v.device, dtype=v.dtype)
            if k in self.shadow
            else v
            for k, v in backup.items()
        }
        raw_model.load_state_dict(ema_state, strict=True)
        try:
            yield
        finally:
            raw_model.load_state_dict(backup, strict=True)
