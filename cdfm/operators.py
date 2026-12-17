"""Wave propagation, and the operators we put in its place to test whether it matters.

None of these have trainable parameters.

asm             wave propagation over a fixed distance (angular spectrum method)
identity        no propagation, the field passes through unchanged
local_random    a random convolution with the same width as the ASM convolution
permuted        the ASM values in frequency space, in shuffled order
random_unitary  random phases in space, then random phases in frequency space
"""
import math

import torch
from torch import nn

OPERATORS = ("asm", "identity", "local_random", "permuted", "random_unitary")


class FrequencyFilter(nn.Module):
    """Multiply the field by a fixed filter in frequency space. This is a convolution in space."""

    def __init__(self, transfer):
        super().__init__()
        self.register_buffer("transfer", transfer[None, None], persistent=False)

    def forward(self, field):
        return torch.fft.ifft2(torch.fft.fft2(field, norm="ortho") * self.transfer, norm="ortho")


class RandomUnitary(nn.Module):
    def __init__(self, size, generator):
        super().__init__()
        space = 2 * math.pi * torch.rand(size, size, generator=generator)
        frequency = 2 * math.pi * torch.rand(size, size, generator=generator)
        self.register_buffer("space", torch.exp(1j * space)[None, None], persistent=False)
        self.register_buffer("frequency", torch.exp(1j * frequency)[None, None], persistent=False)

    def forward(self, field):
        return torch.fft.ifft2(torch.fft.fft2(field * self.space, norm="ortho") * self.frequency, norm="ortho")


def asm_transfer(size, distance, wavelength=0.5, pitch=1.0):
    """Angular spectrum method: the phase each spatial frequency picks up over `distance`."""
    f = torch.fft.fftfreq(size, d=pitch, dtype=torch.float32)
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    k = 2 * math.pi / wavelength
    kz = torch.sqrt((k * k - (2 * math.pi * fx).square() - (2 * math.pi * fy).square()).to(torch.complex64))
    return torch.exp(1j * kz * distance).to(torch.complex64)


def convolution_width(transfer):
    """How far one point spreads, as an RMS distance in grid cells."""
    size = transfer.shape[-1]
    spread = torch.fft.ifft2(transfer).abs().square()
    spread = spread / spread.sum()
    offset = torch.fft.fftfreq(size) * size
    oy, ox = torch.meshgrid(offset, offset, indexing="ij")
    return (spread * (ox.square() + oy.square())).sum().sqrt()


def local_random_transfer(size, target_width, generator):
    """A smooth random phase filter, scaled until its convolution is as wide as `target_width`."""
    noise = torch.randn(size, size, generator=generator)
    offset = torch.fft.fftfreq(size) * size
    oy, ox = torch.meshgrid(offset, offset, indexing="ij")
    sigma = max(size / 8, 0.5)
    blur = torch.exp(-(ox.square() + oy.square()) / (2 * sigma * sigma))
    phase = torch.fft.ifft2(torch.fft.fft2(noise) * torch.fft.fft2(blur)).real
    phase = (phase - phase.mean()) / phase.std()
    scales = torch.linspace(0.0, 20.0, 2001)
    widths = torch.stack([convolution_width(torch.exp(1j * s * phase)) for s in scales])
    scale = scales[(widths - target_width).abs().argmin()]
    return torch.exp(1j * scale * phase).to(torch.complex64)


def make_operator(name, size, distance=8.0, seed=17, stage=0):
    def rng(offset):  # a different random operator for each stage
        return torch.Generator().manual_seed(seed + offset)

    transfer = asm_transfer(size, distance)
    if name == "asm":
        return FrequencyFilter(transfer)
    if name == "identity":
        return FrequencyFilter(torch.ones_like(transfer))
    if name == "local_random":
        return FrequencyFilter(local_random_transfer(size, convolution_width(transfer), rng(7919 * stage + size)))
    if name == "permuted":
        order = torch.randperm(size * size, generator=rng(104729 * stage))
        return FrequencyFilter(transfer.reshape(-1)[order].reshape(size, size))
    if name == "random_unitary":
        return RandomUnitary(size, rng(130363 * stage + 1009 * size))
    raise ValueError(f"unknown operator {name!r}, choose from {OPERATORS}")
