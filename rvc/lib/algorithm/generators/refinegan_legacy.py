import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize, remove_weight_norm
from torch.nn.utils.parametrizations import weight_norm
from torch.utils.checkpoint import checkpoint

from rvc.lib.algorithm.commons import get_padding


def _remove_weight_norm_safe(module: nn.Module) -> None:
    """Safely remove weight normalization whether parametrized or legacy."""
    if hasattr(module, "parametrizations") and "weight" in module.parametrizations:
        parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
    elif hasattr(module, "weight_g"):
        remove_weight_norm(module)


def is_legacy_refinegan_state_dict(state_dict: dict) -> bool:
    """Return True if a generator state_dict matches the legacy RefineGAN architecture."""
    if not isinstance(state_dict, dict):
        return False

    for key in state_dict:
        if key.startswith("dec.filters.") or key.startswith("filters."):
            return True

    for key in (
        "dec.pre_conv.parametrizations.weight.original0",
        "dec.pre_conv.weight_g",
        "dec.pre_conv.weight",
        "pre_conv.parametrizations.weight.original0",
        "pre_conv.weight_g",
        "pre_conv.weight",
    ):
        tensor = state_dict.get(key)
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 1 and tensor.shape[0] > 16:
            return True

    return False


class LegacyResBlock(nn.Module):
    """Residual block with multiple dilated convolutions (legacy RefineGAN)."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        dilation: tuple[int, ...] = (1, 3, 5),
        leaky_relu_slope: float = 0.2,
    ):
        super().__init__()

        self.leaky_relu_slope = leaky_relu_slope
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.convs1 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        in_channels=in_channels if idx == 0 else out_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        dilation=d,
                        padding=get_padding(kernel_size, d),
                    )
                )
                for idx, d in enumerate(dilation)
            ]
        )
        self.convs1.apply(self.init_weights)

        self.convs2 = nn.ModuleList(
            [
                weight_norm(
                    nn.Conv1d(
                        in_channels=out_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        stride=1,
                        dilation=d,
                        padding=get_padding(kernel_size, d),
                    )
                )
                for idx, d in enumerate(dilation)
            ]
        )
        self.convs2.apply(self.init_weights)

    def forward(self, x: torch.Tensor):
        for idx, (c1, c2) in enumerate(zip(self.convs1, self.convs2)):
            xt = F.leaky_relu(x, self.leaky_relu_slope)
            xt = c1(xt)
            xt = F.leaky_relu(xt, self.leaky_relu_slope)
            xt = c2(xt)

            if idx != 0 or self.in_channels == self.out_channels:
                x = xt + x
            else:
                x = xt

        return x

    def remove_weight_norm(self):
        for c1, c2 in zip(self.convs1, self.convs2):
            _remove_weight_norm_safe(c1)
            _remove_weight_norm_safe(c2)

    def init_weights(self, m):
        if type(m) == nn.Conv1d:
            m.weight.data.normal_(0, 0.01)
            if m.bias is not None:
                m.bias.data.fill_(0.0)


class LegacyAdaIN(nn.Module):
    """Adaptive Instance Normalization layer (legacy RefineGAN)."""

    def __init__(
        self,
        *,
        channels: int,
        leaky_relu_slope: float = 0.2,
    ):
        super().__init__()

        self.weight = nn.Parameter(torch.ones(channels))
        self.activation = nn.LeakyReLU(leaky_relu_slope)

    def forward(self, x: torch.Tensor):
        gaussian = torch.randn_like(x) * self.weight[None, :, None]
        return self.activation(x + gaussian)


class LegacyParallelResBlock(nn.Module):
    """Parallel residual block (legacy RefineGAN)."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        kernel_sizes: tuple[int, ...] = (3, 7, 11),
        dilation: tuple[int, ...] = (1, 3, 5),
        leaky_relu_slope: float = 0.2,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.input_conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=7,
            stride=1,
            padding=3,
        )

        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    LegacyAdaIN(channels=out_channels),
                    LegacyResBlock(
                        in_channels=out_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        dilation=dilation,
                        leaky_relu_slope=leaky_relu_slope,
                    ),
                    LegacyAdaIN(channels=out_channels),
                )
                for kernel_size in kernel_sizes
            ]
        )

    def forward(self, x: torch.Tensor):
        x = self.input_conv(x)
        results = [block(x) for block in self.blocks]
        return torch.mean(torch.stack(results), dim=0)

    def remove_weight_norm(self):
        for block in self.blocks:
            block[1].remove_weight_norm()


class LegacySineGenerator(nn.Module):
    """Sine generator with DC offset correction (legacy RefineGAN)."""

    def __init__(
        self,
        samp_rate,
        harmonic_num=0,
        sine_amp=0.1,
        noise_std=0.003,
        voiced_threshold=0,
        fp32_precision_guard: bool = False,
    ):
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = self.harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold
        self.fp32_precision_guard = fp32_precision_guard

        self.merge = nn.Sequential(
            nn.Linear(self.dim, 1, bias=False),
            nn.Tanh(),
        )

    def _f02uv(self, f0):
        uv = torch.ones_like(f0)
        uv = uv * (f0 > self.voiced_threshold)
        return uv

    def _f02sine(self, f0_values):
        f0_values_fp32 = f0_values.float()
        rad_values = (f0_values_fp32 / self.sampling_rate) % 1

        rand_ini = torch.rand(
            f0_values_fp32.shape[0],
            f0_values_fp32.shape[2],
            dtype=torch.float32,
            device=f0_values_fp32.device,
        )
        rand_ini[:, 0] = 0
        rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini

        tmp_over_one = torch.cumsum(rad_values, 1) % 1
        tmp_over_one_idx = (tmp_over_one[:, 1:, :] - tmp_over_one[:, :-1, :]) < 0
        cumsum_shift = torch.zeros_like(rad_values)
        cumsum_shift[:, 1:, :] = tmp_over_one_idx * -1.0

        sines = torch.sin(torch.cumsum(rad_values + cumsum_shift, dim=1) * 2 * np.pi)
        return sines

    def forward(self, f0):
        if self.fp32_precision_guard:
            with torch.amp.autocast(
                device_type="cuda" if f0.is_cuda else "cpu", enabled=False
            ):
                with torch.no_grad():
                    f0_fp32 = f0.float()
                    f0_buf = torch.zeros(
                        f0_fp32.shape[0],
                        f0_fp32.shape[1],
                        self.dim,
                        dtype=torch.float32,
                        device=f0_fp32.device,
                    )
                    f0_buf[:, :, 0] = f0_fp32[:, :, 0]
                    for idx in np.arange(self.harmonic_num):
                        f0_buf[:, :, idx + 1] = f0_buf[:, :, 0] * (idx + 2)

                    sine_waves = self._f02sine(f0_buf) * self.sine_amp
                    uv = self._f02uv(f0_fp32)
                    noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
                    noise = noise_amp * torch.randn_like(sine_waves)
                    sine_waves = sine_waves * uv + noise
                    sine_waves = sine_waves - sine_waves.mean(dim=1, keepdim=True)

                return self.merge(sine_waves)

        with torch.no_grad():
            f0_fp32 = f0.float()
            f0_buf = torch.zeros(
                f0_fp32.shape[0],
                f0_fp32.shape[1],
                self.dim,
                dtype=torch.float32,
                device=f0_fp32.device,
            )
            f0_buf[:, :, 0] = f0_fp32[:, :, 0]
            for idx in np.arange(self.harmonic_num):
                f0_buf[:, :, idx + 1] = f0_buf[:, :, 0] * (idx + 2)

            sine_waves = self._f02sine(f0_buf) * self.sine_amp
            uv = self._f02uv(f0_fp32)
            noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
            noise = noise_amp * torch.randn_like(sine_waves)
            sine_waves = sine_waves * uv + noise
            sine_waves = sine_waves - sine_waves.mean(dim=1, keepdim=True)

        return self.merge(sine_waves.to(f0.dtype))


class RefineGANLegacyGenerator(nn.Module):
    """Legacy RefineGAN generator matching early-2025 Applio pretrains (e.g. KLM50_RFG)."""

    def __init__(
        self,
        *,
        sample_rate: int = 44100,
        downsample_rates: tuple[int, ...] = (2, 2, 8, 8),
        upsample_rates: tuple[int, ...] = (8, 8, 2, 2),
        leaky_relu_slope: float = 0.2,
        num_mels: int = 128,
        start_channels: int = 16,
        gin_channels: int = 256,
        checkpointing: bool = False,
        upsample_initial_channel: int = 512,
        fp32_precision_guard: bool = False,
    ):
        super().__init__()

        self.upsample_rates = upsample_rates
        self.leaky_relu_slope = leaky_relu_slope
        self.checkpointing = checkpointing
        self.fp32_precision_guard = fp32_precision_guard

        self.upp = np.prod(upsample_rates)
        self.m_source = LegacySineGenerator(
            sample_rate, fp32_precision_guard=fp32_precision_guard
        )

        self.pre_conv = weight_norm(
            nn.Conv1d(
                in_channels=1,
                out_channels=upsample_initial_channel // 2,
                kernel_size=7,
                stride=1,
                padding=3,
                bias=False,
            )
        )

        stride_f0s = [
            math.prod(upsample_rates[i + 1 :]) if i + 1 < len(upsample_rates) else 1
            for i in range(len(upsample_rates))
        ]

        channels = upsample_initial_channel

        self.downsample_blocks = nn.ModuleList([])
        for i, u in enumerate(upsample_rates):
            stride = stride_f0s[i]
            kernel = 1 if stride == 1 else stride * 2 - stride % 2
            padding = 0 if stride == 1 else (kernel - stride) // 2

            self.downsample_blocks.append(
                nn.Conv1d(
                    in_channels=1,
                    out_channels=channels // 2 ** (i + 2),
                    kernel_size=kernel,
                    stride=stride,
                    padding=padding,
                )
            )

        self.mel_conv = weight_norm(
            nn.Conv1d(
                in_channels=num_mels,
                out_channels=channels // 2,
                kernel_size=7,
                stride=1,
                padding=3,
            )
        )

        if gin_channels != 0:
            self.cond = nn.Conv1d(256, channels // 2, 1)

        self.upsample_blocks = nn.ModuleList([])
        self.upsample_conv_blocks = nn.ModuleList([])
        self.filters = nn.ModuleList([])

        for rate in upsample_rates:
            new_channels = channels // 2

            self.upsample_blocks.append(nn.Upsample(scale_factor=rate, mode="linear"))

            low_pass = nn.Conv1d(
                channels,
                channels,
                kernel_size=15,
                padding=7,
                groups=channels,
                bias=False,
            )
            low_pass.weight.data.fill_(1.0 / 15)
            self.filters.append(low_pass)

            self.upsample_conv_blocks.append(
                LegacyParallelResBlock(
                    in_channels=channels + channels // 4,
                    out_channels=new_channels,
                    kernel_sizes=(3, 7, 11),
                    dilation=(1, 3, 5),
                    leaky_relu_slope=leaky_relu_slope,
                )
            )

            channels = new_channels

        self.conv_post = weight_norm(
            nn.Conv1d(
                in_channels=channels,
                out_channels=1,
                kernel_size=7,
                stride=1,
                padding=3,
            )
        )

    def forward(self, mel: torch.Tensor, f0: torch.Tensor, g: torch.Tensor = None):
        if self.fp32_precision_guard:
            with torch.amp.autocast(
                device_type="cuda" if f0.is_cuda else "cpu", enabled=False
            ):
                f0 = F.interpolate(
                    f0.float().unsqueeze(1),
                    size=mel.shape[-1] * self.upp,
                    mode="linear",
                )
                har_source = self.m_source(f0.transpose(1, 2)).squeeze(-1).unsqueeze(1)
        else:
            f0 = F.interpolate(
                f0.unsqueeze(1), size=mel.shape[-1] * self.upp, mode="linear"
            )
            har_source = self.m_source(f0.transpose(1, 2)).squeeze(-1).unsqueeze(1)

        x = self.pre_conv(har_source)
        x = F.interpolate(x, size=mel.shape[-1], mode="linear")

        mel = self.mel_conv(mel)
        if g is not None:
            mel = mel + self.cond(g)
        x = torch.cat([mel, x], dim=1)

        for ups, res, down, flt in zip(
            self.upsample_blocks,
            self.upsample_conv_blocks,
            self.downsample_blocks,
            self.filters,
        ):
            x = F.leaky_relu(x, self.leaky_relu_slope)

            if self.training and self.checkpointing:
                x = checkpoint(ups, x, use_reentrant=False)
                x = checkpoint(flt, x, use_reentrant=False)
                x = torch.cat([x, down(har_source)], dim=1)
                x = checkpoint(res, x, use_reentrant=False)
            else:
                x = ups(x)
                x = flt(x)
                x = torch.cat([x, down(har_source)], dim=1)
                x = res(x)

        if self.fp32_precision_guard:
            with torch.amp.autocast(
                device_type="cuda" if x.is_cuda else "cpu", enabled=False
            ):
                x = F.leaky_relu(x.float(), self.leaky_relu_slope)
                x = self.conv_post(x)
                x = torch.tanh(x)
        else:
            x = F.leaky_relu(x, self.leaky_relu_slope)
            x = self.conv_post(x)
            x = torch.tanh(x)

        return x

    def remove_weight_norm(self):
        _remove_weight_norm_safe(self.pre_conv)
        _remove_weight_norm_safe(self.mel_conv)
        _remove_weight_norm_safe(self.conv_post)

        for block in self.upsample_conv_blocks:
            block.remove_weight_norm()
