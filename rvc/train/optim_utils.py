from contextlib import contextmanager
import math
import warnings
import torch


def compute_batch_lr_scale(
    batch_size,
    n_gpus=1,
    ref_batch_size=8,
    min_scale=0.5,
    max_scale=1.5,
):
    """Scale learning rate by sqrt(effective_batch_size / ref_batch_size), clamped."""
    effective_bs = max(1, int(batch_size)) * max(1, int(n_gpus))
    raw = math.sqrt(effective_bs / float(ref_batch_size))
    return min(float(max_scale), max(float(min_scale), raw))


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def _instantiate_optimizer(optim_cls, params, lr, betas, eps, use_fused):
    if use_fused and optim_cls is torch.optim.AdamW:
        try:
            return optim_cls(params, lr=lr, betas=betas, eps=eps, fused=True)
        except (RuntimeError, TypeError):
            pass
    return optim_cls(params, lr=lr, betas=betas, eps=eps)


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
    use_fused=False,
    g_dec_lr_mult: float = 1.0,
    g_emb_g_lr_mult: float = 1.0,
):
    """Build generator and discriminator optimizers with optional TTUR scaling."""
    name = (optimizer_name or "AdamW").strip()
    if name == "AnyPrecisionAdamW":
        first_param = next(net_g.parameters(), None)
        param_dtype = first_param.dtype if first_param is not None else torch.float32
        if train_dtype == torch.bfloat16 and param_dtype == torch.bfloat16:
            from rvc.train.anyprecision_optimizer import AnyPrecisionAdamW

            optim_cls = AnyPrecisionAdamW
        else:
            print(
                f"Warning: AnyPrecisionAdamW is for pure bfloat16 model parameters "
                f"(got train_dtype={train_dtype}, param_dtype={param_dtype}); "
                "falling back to AdamW for FP32 AMP stability and speed."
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

    betas_tuple = tuple(betas)
    g_base_lr = learning_rate * g_lr_coeff
    if float(g_dec_lr_mult) == 1.0 and float(g_emb_g_lr_mult) == 1.0:
        g_params = list(net_g.parameters())
        g_lr = g_base_lr
    else:
        raw_g = _unwrap_model(net_g)
        groups = {"dec": [], "emb_g": [], "core": []}
        for param_name, param in raw_g.named_parameters():
            bucket = ("dec" if param_name.startswith("dec.") else
                      "emb_g" if param_name.startswith("emb_g.") else "core")
            groups[bucket].append(param)
        multipliers = {"dec": float(g_dec_lr_mult), "emb_g": float(g_emb_g_lr_mult), "core": 1.0}
        g_params = [
            {"params": params, "lr": g_base_lr * multipliers[bucket]}
            for bucket, params in groups.items() if params
        ]
        g_lr = g_base_lr
    optim_g = _instantiate_optimizer(
        optim_cls,
        g_params,
        lr=g_lr,
        betas=betas_tuple,
        eps=eps,
        use_fused=use_fused,
    )

    raw_d = _unwrap_model(net_d)
    d_base_lr = learning_rate * d_lr_coeff
    if (
        getattr(raw_d, "num_base_discriminators", 0) == 9
        and getattr(raw_d, "num_mrd_discriminators", 0) > 0
        and hasattr(raw_d, "discriminators")
    ):
        mrd_params = [
            p for disc in raw_d.discriminators[9:] for p in disc.parameters()
        ]
        mrd_param_ids = {id(p) for p in mrd_params}
        base_params = [p for p in raw_d.parameters() if id(p) not in mrd_param_ids]
        d_param_groups = [
            {"params": base_params, "lr": d_base_lr},
            {
                "params": mrd_params,
                "lr": learning_rate * max(1.0, float(d_lr_coeff)),
            },
        ]
    else:
        d_param_groups = list(net_d.parameters())

    optim_d = _instantiate_optimizer(
        optim_cls,
        d_param_groups,
        lr=d_base_lr,
        betas=betas_tuple,
        eps=eps,
        use_fused=use_fused,
    )
    return optim_g, optim_d


def _build_single_scheduler(
    optimizer,
    total_epoch,
    epoch_str,
    lr_decay,
    use_cosine_lr=False,
    warmup_epochs=0,
    eta_min=1e-5,
    base_lr=None,
    optimizer_name="AdamW",
):
    if not use_cosine_lr:
        is_seq_base_lr = isinstance(base_lr, (list, tuple))
        for i, group in enumerate(optimizer.param_groups):
            if "initial_lr" not in group:
                if is_seq_base_lr and len(base_lr) == len(optimizer.param_groups):
                    target_lr = float(base_lr[i])
                elif base_lr is not None and not is_seq_base_lr:
                    target_lr = float(base_lr)
                else:
                    target_lr = float(group["lr"])
                group["initial_lr"] = target_lr
        return torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=lr_decay, last_epoch=epoch_str - 2
        )

    is_seq_base_lr = isinstance(base_lr, (list, tuple))
    # Reset initial_lr and lr to base_lr so replaying completed_epochs on resume
    # matches continuous training instead of decaying an already-decayed LR twice.
    for i, group in enumerate(optimizer.param_groups):
        if is_seq_base_lr and len(base_lr) == len(optimizer.param_groups):
            target_lr = float(base_lr[i])
        elif base_lr is not None and not is_seq_base_lr:
            target_lr = float(base_lr)
        else:
            target_lr = float(group["lr"])
        group["initial_lr"] = target_lr
        group["lr"] = target_lr

    ref_lr = min(float(g["initial_lr"]) for g in optimizer.param_groups)
    eta_min = min(float(eta_min), ref_lr)

    total_epoch = max(1, int(total_epoch))
    warmup_epochs = max(0, int(warmup_epochs))
    if optimizer_name == "RAdam" and warmup_epochs > 0:
        print(
            "Warning: Skipping external LinearLR warmup because RAdam has built-in rectification warmup."
        )
        warmup_epochs = 0

    if warmup_epochs > 0 and warmup_epochs < total_epoch:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.5,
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
    if completed_epochs > 0:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Detected call of `lr_scheduler.step\\(\\)` before `optimizer.step\\(\\)`.*",
                category=UserWarning,
            )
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
    eta_min=1e-5,
    base_lr_g=None,
    base_lr_d=None,
    optimizer_name="AdamW",
):
    """Create LR schedulers for Generator and Discriminator."""
    eta_min_g = float(eta_min)
    ref_base_lr_g = (
        float(min(base_lr_g)) if isinstance(base_lr_g, (list, tuple))
        else float(base_lr_g) if base_lr_g is not None else None
    )
    if ref_base_lr_g is not None and base_lr_d is not None and ref_base_lr_g > 0:
        ref_base_lr_d = (
            float(min(base_lr_d))
            if isinstance(base_lr_d, (list, tuple))
            else float(base_lr_d)
        )
        eta_min_d = eta_min_g * (ref_base_lr_d / ref_base_lr_g)
    else:
        eta_min_d = eta_min_g

    scheduler_g = _build_single_scheduler(
        optim_g,
        total_epoch=total_epoch,
        epoch_str=epoch_str,
        lr_decay=lr_decay,
        use_cosine_lr=use_cosine_lr,
        warmup_epochs=warmup_epochs,
        eta_min=eta_min_g,
        base_lr=base_lr_g,
        optimizer_name=optimizer_name,
    )
    scheduler_d = _build_single_scheduler(
        optim_d,
        total_epoch=total_epoch,
        epoch_str=epoch_str,
        lr_decay=lr_decay,
        use_cosine_lr=use_cosine_lr,
        warmup_epochs=warmup_epochs,
        eta_min=eta_min_d,
        base_lr=base_lr_d,
        optimizer_name=optimizer_name,
    )
    return scheduler_g, scheduler_d


class ModelEMA:
    """Exponential Moving Average of Generator parameters in FP32."""

    def __init__(self, model, decay=0.99, start_steps=200):
        self.decay = float(decay)
        self.start_steps = max(0, int(start_steps))
        self.updates = 0
        self.shadow = {}
        self._param_keys = set()
        self.reset_from_model(model)

    def reset_from_model(self, model):
        """Initialize or reset shadow weights from the given model."""
        self.updates = 0
        raw_model = _unwrap_model(model)
        self._param_keys = {k for k, _ in raw_model.named_parameters()}
        self.shadow = {
            k: (
                v.detach().float().clone()
                if k in self._param_keys and torch.is_floating_point(v)
                else v.detach().clone()
            )
            for k, v in raw_model.state_dict().items()
        }

    def update(self, model, step=None):
        """Update shadow weights after an optimizer step."""
        if step is not None and self.updates == 0 and int(step) < self.start_steps:
            self.reset_from_model(model)
            return
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        raw_model = _unwrap_model(model)
        with torch.no_grad():
            shadow_list = []
            src_list = []
            fallback_pairs = []
            for k, v in raw_model.named_parameters():
                src = v.detach()
                if k not in self.shadow:
                    self._param_keys.add(k)
                    self.shadow[k] = (
                        src.float().clone()
                        if torch.is_floating_point(src)
                        else src.clone()
                    )
                elif torch.is_floating_point(self.shadow[k]):
                    target = self.shadow[k]
                    if target.device == src.device and target.dtype == src.dtype:
                        shadow_list.append(target)
                        src_list.append(src)
                    else:
                        fallback_pairs.append((target, src))
                else:
                    self.shadow[k].copy_(src)

            if shadow_list:
                try:
                    torch._foreach_mul_(shadow_list, d)
                    torch._foreach_add_(shadow_list, src_list, alpha=1.0 - d)
                except (RuntimeError, TypeError):
                    for target, src in zip(shadow_list, src_list):
                        target.mul_(d).add_(src.float(), alpha=1.0 - d)

            for target, src in fallback_pairs:
                target.mul_(d).add_(src.float(), alpha=1.0 - d)

            for k, v in raw_model.named_buffers():
                src = v.detach()
                if k not in self.shadow:
                    self.shadow[k] = src.clone()
                else:
                    self.shadow[k].copy_(src)

    def state_dict(self):
        return {
            "decay": self.decay,
            "start_steps": self.start_steps,
            "updates": self.updates,
            "shadow": {k: v.detach().to("cpu", copy=True) for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state):
        if not state:
            return
        # Preserve caller-configured self.decay so users can adjust EMA decay on resume.
        self.start_steps = max(0, int(state.get("start_steps", self.start_steps)))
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
        backup = {}
        with torch.no_grad():
            for k, v in raw_model.named_parameters():
                try:
                    backup[k] = v.detach().clone()
                except torch.cuda.OutOfMemoryError:
                    backup[k] = v.detach().cpu().clone()
                if k in self.shadow:
                    v.copy_(self.shadow[k].to(device=v.device, dtype=v.dtype))
            for k, v in raw_model.named_buffers():
                try:
                    backup[k] = v.detach().clone()
                except torch.cuda.OutOfMemoryError:
                    backup[k] = v.detach().cpu().clone()
                if k in self.shadow:
                    v.copy_(self.shadow[k].to(device=v.device, dtype=v.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for k, v in raw_model.named_parameters():
                    if k in backup:
                        v.copy_(backup[k].to(device=v.device, dtype=v.dtype))
                for k, v in raw_model.named_buffers():
                    if k in backup:
                        v.copy_(backup[k].to(device=v.device, dtype=v.dtype))


def get_alignment_stage(epoch, align_enc_q_epochs=0, align_flow_epochs=0):
    """Return the active alignment stage for an epoch: enc_q, flow, or full."""
    epoch = int(epoch)
    enc_epochs = max(0, int(align_enc_q_epochs))
    flow_epochs = max(0, int(align_flow_epochs))
    if enc_epochs > 0 and epoch <= enc_epochs:
        return "enc_q"
    if flow_epochs > 0 and enc_epochs < epoch <= enc_epochs + flow_epochs:
        return "flow"
    return "full"


def compute_adv_scale(epoch, align_enc_q_epochs=0, align_flow_epochs=0, adv_rampup_epochs=0):
    """Return adversarial/FM ramp scale for a full fine-tuning epoch."""
    ramp_epochs = max(0, int(adv_rampup_epochs))
    if ramp_epochs == 0:
        return 1.0
    gan_epoch_idx = max(1, int(epoch) - (max(0, int(align_enc_q_epochs)) + max(0, int(align_flow_epochs))))
    return min(1.0, gan_epoch_idx / float(ramp_epochs))
