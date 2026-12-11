"""SimVP Adapted from https://github.com/gaozhangyang/SimVP-Simpler-yet-Better-Video-Prediction.
"""

import torch
from torch import nn


class BasicConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        transpose=False,
        act_norm=False,
    ):
        super().__init__()
        self.act_norm = act_norm
        options = dict(kernel_size=kernel_size, stride=stride, padding=padding)
        if transpose:
            self.conv = nn.ConvTranspose2d(
                in_channels, out_channels, output_padding=stride // 2, **options
            )
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, **options)
        self.norm = nn.GroupNorm(2, out_channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x = self.conv(x)
        return self.act(self.norm(x)) if self.act_norm else x


class ConvSC(nn.Module):
    def __init__(self, C_in, C_out, stride, transpose=False, act_norm=True):
        super().__init__()
        self.conv = BasicConv2d(
            C_in,
            C_out,
            3,
            stride,
            1,
            transpose=transpose and stride != 1,
            act_norm=act_norm,
        )

    def forward(self, x):
        return self.conv(x)


class GroupConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        groups,
        act_norm=False,
    ):
        super().__init__()
        self.act_norm = act_norm
        groups = groups if in_channels % groups == 0 else 1
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
        )
        self.norm = nn.GroupNorm(groups, out_channels)
        self.activate = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x = self.conv(x)
        return self.activate(self.norm(x)) if self.act_norm else x


class Inception(nn.Module):
    def __init__(self, C_in, C_hid, C_out, incep_ker, groups=8):
        super().__init__()
        self.conv1 = nn.Conv2d(C_in, C_hid, 1)
        self.layers = nn.Sequential(
            *[
                GroupConv2d(C_hid, C_out, kernel, 1, kernel // 2, groups, act_norm=True)
                for kernel in incep_ker
            ]
        )

    def forward(self, x):
        x = self.conv1(x)
        result = 0
        for layer in self.layers:
            result = result + layer(x)
        return result


def stride_generator(count, reverse=False):
    strides = ([1, 2] * 10)[:count]
    return list(reversed(strides)) if reverse else strides


class Encoder(nn.Module):
    def __init__(self, C_in, C_hid, N_S):
        super().__init__()
        strides = stride_generator(N_S)
        self.enc = nn.Sequential(
            ConvSC(C_in, C_hid, strides[0]),
            *[ConvSC(C_hid, C_hid, stride) for stride in strides[1:]],
        )

    def forward(self, x):
        skip = self.enc[0](x)
        latent = skip
        for layer in self.enc[1:]:
            latent = layer(latent)
        return latent, skip


class Decoder(nn.Module):
    def __init__(self, C_hid, C_out, N_S):
        super().__init__()
        strides = stride_generator(N_S, reverse=True)
        self.dec = nn.Sequential(
            *[ConvSC(C_hid, C_hid, stride, transpose=True) for stride in strides[:-1]],
            ConvSC(C_hid * 2, C_hid, strides[-1], transpose=True),
        )
        self.readout = nn.Conv2d(C_hid, C_out, 1)

    def forward(self, hidden, skip):
        for layer in self.dec[:-1]:
            hidden = layer(hidden)
        return self.readout(self.dec[-1](torch.cat((hidden, skip), dim=1)))


class Mid_Xnet(nn.Module):
    def __init__(self, hid_S, hid_T, T, T2, N_T, incep_ker, groups):
        super().__init__()
        self.T2, self.N_T = T2, N_T
        self.enc = nn.Sequential(
            Inception(hid_S * T, hid_T // 2, hid_T, incep_ker, groups),
            *[
                Inception(hid_T, hid_T // 2, hid_T, incep_ker, groups)
                for _ in range(N_T - 1)
            ],
        )
        self.dec = nn.Sequential(
            Inception(hid_T, hid_T // 2, hid_T, incep_ker, groups),
            *[
                Inception(2 * hid_T, hid_T // 2, hid_T, incep_ker, groups)
                for _ in range(N_T - 2)
            ],
            Inception(2 * hid_T, hid_T // 2, hid_S * T2, incep_ker, groups),
        )

    def forward(self, x):
        batch, time, channels, height, width = x.shape
        hidden = x.reshape(batch, time * channels, height, width)
        skips = []
        for index, layer in enumerate(self.enc):
            hidden = layer(hidden)
            if index < self.N_T - 1:
                skips.append(hidden)
        hidden = self.dec[0](hidden)
        for index in range(1, self.N_T):
            hidden = self.dec[index](torch.cat((hidden, skips[-index]), dim=1))
        return hidden.reshape(batch, self.T2, channels, height, width)


class SimVP(nn.Module):
    """Predict twenty frames; preserve weights and historical training behavior."""

    def __init__(
        self,
        input_frames=5,
        output_frames=20,
        channels=1,
        hid_S=16,
        hid_T=256,
        N_S=4,
        N_T=8,
        incep_ker=(3, 5, 7, 11),
        groups=8,
    ):
        super().__init__()
        if not 2 <= N_S <= 20 or N_S % 2 or N_T < 2:
            raise ValueError(
                "N_S must be even in [2,20], and N_T must be at least two."
            )
        if min(input_frames, output_frames, channels, hid_S, hid_T, groups) < 1:
            raise ValueError("Frame counts and channel dimensions must be positive.")
        self.input_frames, self.channels = input_frames, channels
        self.T2, self.hid_S = output_frames, hid_S
        self.spatial_factor = 2 ** (N_S // 2)
        self.enc = Encoder(channels, hid_S, N_S)
        self.hid = Mid_Xnet(
            hid_S, hid_T, input_frames, output_frames, N_T, incep_ker, groups
        )
        self.dec = Decoder(hid_S, channels, N_S)

    def forward(self, observations):
        if observations.ndim != 5:
            raise ValueError("Expected observations shaped [B,T,C,H,W].")
        batch, time, channels, height, width = observations.shape
        if time != self.input_frames or channels != self.channels:
            raise ValueError("Observation frame/channel counts do not match the model.")
        if height % self.spatial_factor or width % self.spatial_factor:
            raise ValueError(
                "Spatial dimensions are incompatible with the encoder strides."
            )
        embedded, skip = self.enc(
            observations.reshape(batch * time, channels, height, width)
        )
        _, hidden_channels, hidden_height, hidden_width = embedded.shape
        hidden = self.hid(
            embedded.reshape(batch, time, hidden_channels, hidden_height, hidden_width)
        )
        hidden = hidden.reshape(
            batch * self.T2, hidden_channels, hidden_height, hidden_width
        )
        if not self.training:
            # Pad each sequence separately so inference does not mix samples.
            skip = skip.reshape(batch, time, self.hid_S, height, width)
            if self.T2 > time:
                padding = skip.new_zeros(
                    batch, self.T2 - time, self.hid_S, height, width
                )
                skip = torch.cat((skip, padding), dim=1)
            skip = skip[:, : self.T2].reshape(
                batch * self.T2, self.hid_S, height, width
            )
        elif self.T2 > time:
            # Retain the original flattened assembly during training.
            padding = skip.new_zeros(
                batch * (self.T2 - time), self.hid_S, height, width
            )
            skip = torch.cat((skip, padding), dim=0)
        elif self.T2 < time:
            skip = skip[: batch * self.T2]
        return self.dec(hidden, skip).reshape(batch, self.T2, channels, height, width)
