import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.utils.parametrizations import spectral_norm, weight_norm

from rvc.lib.algorithm.commons import get_padding
from rvc.lib.algorithm.residuals import LRELU_SLOPE

_compiler_disable = (
    torch.compiler.disable
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable")
    else (lambda fn: fn)
)


class MultiPeriodDiscriminator(torch.nn.Module):
    """
    Multi-period discriminator.

    This class implements a multi-period discriminator, which is used to
    discriminate between real and fake audio signals. The discriminator
    is composed of a series of convolutional layers that are applied to
    the input signal at different periods.

    Args:
        use_spectral_norm (bool): Whether to use spectral normalization.
            Defaults to False.
    """

    def __init__(
        self,
        use_spectral_norm: bool = False,
        checkpointing: bool = False,
        version: str = "v2",
        fp32_precision_guard: bool = False,
    ):
        super().__init__()

        if version == "v1":
            periods = [2, 3, 5, 7, 11, 17]
            resolutions = []
        elif version == "v2":
            periods = [2, 3, 5, 7, 11, 17, 23, 37]
            resolutions = []
        elif version == "v3":
            periods = [2, 3, 5, 7, 11]
            resolutions = [[1024, 120, 600], [2048, 240, 1200], [512, 50, 240]]
        elif version == "v2_mrd":
            periods = [2, 3, 5, 7, 11, 17, 23, 37]
            resolutions = [[1024, 120, 600], [2048, 240, 1200], [512, 50, 240]]

        is_v2_mrd = version == "v2_mrd"
        self.num_base_discriminators = 1 + len(periods)
        self.num_mrd_discriminators = len(resolutions)
        self.checkpointing = checkpointing
        self.discriminators = torch.nn.ModuleList(
            [DiscriminatorS(use_spectral_norm=use_spectral_norm)]
            + [DiscriminatorP(p, use_spectral_norm=use_spectral_norm) for p in periods]
            + [
                DiscriminatorR(
                    r,
                    use_spectral_norm=use_spectral_norm,
                    fp32_precision_guard=fp32_precision_guard,
                    use_hann_window=is_v2_mrd,
                    normalize_stft=is_v2_mrd,
                )
                for r in resolutions
            ]
        )

    def forward(
        self,
        y,
        y_hat,
        return_fmap: bool = True,
        detach_real: bool = False,
        skip_mrd: bool = False,
    ):
        active_discriminators = (
            self.discriminators[: self.num_base_discriminators]
            if (skip_mrd and self.num_mrd_discriminators > 0)
            else self.discriminators
        )
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        if (
            self.training
            and not self.checkpointing
            and not detach_real
            and not y.requires_grad
            and not y_hat.requires_grad
            and y.shape == y_hat.shape
        ):
            y_both = torch.cat([y, y_hat], dim=0)
            for d in active_discriminators:
                y_d_both, fmap_both = d(y_both)
                y_d_r, y_d_g = y_d_both.chunk(2, dim=0)
                y_d_rs.append(y_d_r)
                y_d_gs.append(y_d_g)
                if return_fmap:
                    fmap_r, fmap_g = [], []
                    for f in fmap_both:
                        r_f, g_f = f.chunk(2, dim=0)
                        fmap_r.append(r_f)
                        fmap_g.append(g_f)
                    fmap_rs.append(fmap_r)
                    fmap_gs.append(fmap_g)
                else:
                    fmap_rs.append([])
                    fmap_gs.append([])
            return y_d_rs, y_d_gs, fmap_rs, fmap_gs

        for d in active_discriminators:
            if self.training and self.checkpointing:
                if detach_real:
                    with torch.no_grad():
                        y_d_r, fmap_r = d(y)
                else:
                    y_d_r, fmap_r = checkpoint(d, y, use_reentrant=False)
                y_d_g, fmap_g = checkpoint(d, y_hat, use_reentrant=False)
            else:
                if detach_real:
                    with torch.no_grad():
                        y_d_r, fmap_r = d(y)
                else:
                    y_d_r, fmap_r = d(y)
                y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            if return_fmap:
                fmap_rs.append(fmap_r)
                fmap_gs.append(fmap_g)
            else:
                fmap_rs.append([])
                fmap_gs.append([])

        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


class DiscriminatorS(torch.nn.Module):
    """
    Discriminator for the short-term component.

    This class implements a discriminator for the short-term component
    of the audio signal. The discriminator is composed of a series of
    convolutional layers that are applied to the input signal.
    """

    def __init__(self, use_spectral_norm: bool = False):
        super().__init__()

        norm_f = spectral_norm if use_spectral_norm else weight_norm
        self.convs = torch.nn.ModuleList(
            [
                norm_f(torch.nn.Conv1d(1, 16, 15, 1, padding=7)),
                norm_f(torch.nn.Conv1d(16, 64, 41, 4, groups=4, padding=20)),
                norm_f(torch.nn.Conv1d(64, 256, 41, 4, groups=16, padding=20)),
                norm_f(torch.nn.Conv1d(256, 1024, 41, 4, groups=64, padding=20)),
                norm_f(torch.nn.Conv1d(1024, 1024, 41, 4, groups=256, padding=20)),
                norm_f(torch.nn.Conv1d(1024, 1024, 5, 1, padding=2)),
            ]
        )
        self.conv_post = norm_f(torch.nn.Conv1d(1024, 1, 3, 1, padding=1))
        self.lrelu = torch.nn.LeakyReLU(LRELU_SLOPE)

    def forward(self, x):
        fmap = []
        for conv in self.convs:
            x = self.lrelu(conv(x))
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class DiscriminatorP(torch.nn.Module):
    """
    Discriminator for the long-term component.

    This class implements a discriminator for the long-term component
    of the audio signal. The discriminator is composed of a series of
    convolutional layers that are applied to the input signal at a given
    period.

    Args:
        period (int): Period of the discriminator.
        kernel_size (int): Kernel size of the convolutional layers. Defaults to 5.
        stride (int): Stride of the convolutional layers. Defaults to 3.
        use_spectral_norm (bool): Whether to use spectral normalization. Defaults to False.
    """

    def __init__(
        self,
        period: int,
        kernel_size: int = 5,
        stride: int = 3,
        use_spectral_norm: bool = False,
    ):
        super().__init__()
        self.period = period
        norm_f = spectral_norm if use_spectral_norm else weight_norm

        in_channels = [1, 32, 128, 512, 1024]
        out_channels = [32, 128, 512, 1024, 1024]
        strides = [3, 3, 3, 3, 1]

        self.convs = torch.nn.ModuleList(
            [
                norm_f(
                    torch.nn.Conv2d(
                        in_ch,
                        out_ch,
                        (kernel_size, 1),
                        (s, 1),
                        padding=(get_padding(kernel_size, 1), 0),
                    )
                )
                for in_ch, out_ch, s in zip(in_channels, out_channels, strides)
            ]
        )

        self.conv_post = norm_f(torch.nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))
        self.lrelu = torch.nn.LeakyReLU(LRELU_SLOPE)

    def forward(self, x):
        fmap = []
        b, c, t = x.shape
        if t % self.period != 0:
            n_pad = self.period - (t % self.period)
            x = torch.nn.functional.pad(x, (0, n_pad), "reflect")
        x = x.view(b, c, -1, self.period)

        for conv in self.convs:
            x = self.lrelu(conv(x))
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class DiscriminatorR(torch.nn.Module):
    def __init__(
        self,
        resolution,
        use_spectral_norm=False,
        fp32_precision_guard: bool = False,
        use_hann_window: bool = False,
        normalize_stft: bool = False,
    ):
        super().__init__()

        self.resolution = resolution
        self.lrelu_slope = 0.1
        self.fp32_precision_guard = fp32_precision_guard
        self.use_hann_window = use_hann_window
        self.normalize_stft = normalize_stft
        window_tensor = (
            torch.hann_window(resolution[2], dtype=torch.float32)
            if use_hann_window
            else torch.ones(resolution[2], dtype=torch.float32)
        )
        self.register_buffer(
            "window",
            window_tensor,
            persistent=False,
        )
        norm_f = spectral_norm if use_spectral_norm else weight_norm

        self.convs = torch.nn.ModuleList(
            [
                norm_f(
                    torch.nn.Conv2d(
                        1,
                        32,
                        (3, 9),
                        padding=(1, 4),
                    )
                ),
                norm_f(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 9),
                        stride=(1, 2),
                        padding=(1, 4),
                    )
                ),
                norm_f(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 9),
                        stride=(1, 2),
                        padding=(1, 4),
                    )
                ),
                norm_f(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 9),
                        stride=(1, 2),
                        padding=(1, 4),
                    )
                ),
                norm_f(
                    torch.nn.Conv2d(
                        32,
                        32,
                        (3, 3),
                        padding=(1, 1),
                    )
                ),
            ]
        )
        self.conv_post = norm_f(torch.nn.Conv2d(32, 1, (3, 3), padding=(1, 1)))

    def forward(self, x):
        fmap = []

        x = self.spectrogram(x).unsqueeze(1)

        for layer in self.convs:
            x = F.leaky_relu(layer(x), self.lrelu_slope)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)

        return torch.flatten(x, 1, -1), fmap

    @_compiler_disable
    def spectrogram(self, x):
        n_fft, hop_length, win_length = self.resolution
        pad = int((n_fft - hop_length) / 2)
        orig_dtype = x.dtype

        def _compute_mag():
            x_padded = F.pad(
                x.float(),
                (pad, pad),
                mode="reflect",
            ).squeeze(1)
            window = self.window.to(device=x.device, dtype=torch.float32)
            stft_out = torch.stft(
                x_padded,
                n_fft=n_fft,
                hop_length=hop_length,
                win_length=win_length,
                window=window,
                center=False,
                return_complex=True,
            )
            stft_real = torch.view_as_real(stft_out)
            mag = torch.sqrt(
                stft_real[..., 0].pow(2) + stft_real[..., 1].pow(2) + 1e-6
            )  # [B, F, TT]
            if self.normalize_stft:
                mag = mag / math.sqrt(n_fft)
            return mag

        if self.fp32_precision_guard:
            with torch.amp.autocast(
                device_type="cuda" if x.is_cuda else "cpu", enabled=False
            ):
                mag = _compute_mag()
        else:
            mag = _compute_mag()

        return mag.to(orig_dtype)
