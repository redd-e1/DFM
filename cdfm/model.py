"""The conditioned Diffraction Field Model (cDFM).

A 4x4 grid of random noise becomes a complex field. The field goes through four
stages at 4x4, 16x16, 32x32 and 64x64. Each stage multiplies the field by a
learned aperture and then applies fixed wave propagation. The squared magnitude
of the last field is the image, so there is no decoder.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .operators import make_operator


class Stage(nn.Module):
    """One Wave-Aperture-Diffraction (WAD) stage: learned aperture, then fixed propagation."""

    def __init__(self, size, operator, aperture_size=32, width=96):
        super().__init__()
        self.size = size
        self.aperture_size = min(aperture_size, size)
        # Input: real part, imaginary part and an 8-number class embedding at every grid point.
        # Output: amplitude and phase of the aperture.
        self.conv1 = nn.Conv2d(10, width, 3, padding=1)
        self.hidden = nn.Conv2d(width, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, 2, 1)
        self.propagate = operator

        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.zeros_(self.conv1.bias)
        nn.init.xavier_uniform_(self.hidden.weight)
        nn.init.zeros_(self.hidden.bias)
        nn.init.normal_(self.conv2.weight, std=1e-2)
        nn.init.zeros_(self.conv2.bias)
        with torch.no_grad():
            self.conv2.bias[0] = 4.0  # sigmoid(4) = 0.98, so the aperture starts almost fully open

    def aperture_values(self, field, condition):
        """Two numbers per grid point, before they are turned into amplitude and phase."""
        condition = condition[:, :, None, None].expand(-1, -1, self.size, self.size)
        x = torch.cat((field.real, field.imag, condition), dim=1)
        x = self.conv2(F.gelu(self.hidden(F.gelu(self.conv1(x)))))
        if self.aperture_size < self.size:
            # The aperture is only allowed aperture_size x aperture_size distinct values.
            # With full freedom at 64x64 it can draw the image without using propagation.
            x = F.avg_pool2d(x, self.size // self.aperture_size)
            x = F.interpolate(x, size=(self.size, self.size), mode="nearest")
        return x

    def amplitude(self, x):
        return torch.sigmoid(x)  # between 0 and 1: the aperture can block the field, never amplify it

    def forward(self, field, condition):
        x = self.aperture_values(field, condition)
        aperture = torch.polar(self.amplitude(x[:, :1]), math.pi * torch.tanh(x[:, 1:2]))
        return self.propagate(field * aperture)


class CDFM(nn.Module):
    """Class-conditional generator. The small model has width 96, the large model width 161."""

    stage_class = Stage
    sizes = (4, 16, 32, 64)

    def __init__(self, width=96, aperture_size=32, operator="asm", distance=8.0, operator_seed=17):
        super().__init__()
        self.class_embedding = nn.Embedding(10, 8)
        nn.init.normal_(self.class_embedding.weight, std=0.02)
        self.stages = nn.ModuleList(
            self.stage_class(size, make_operator(operator, size, distance, operator_seed, index),
                             aperture_size, width)
            for index, size in enumerate(self.sizes)
        )

    def forward(self, labels, z):
        """labels: [B] digits 0-9. z: [B, 1, 4, 4] normal noise. Returns the image after every stage."""
        condition = self.class_embedding(labels)
        field = noise_to_field(z)
        images = []
        for stage in self.stages:
            field = stage(resize(field, stage.size), condition)
            images.append(field.abs().square()[:, 0])
        return images


def noise_to_field(z):
    """Use the noise as phase. Every point of the starting field has amplitude 1."""
    phase = math.pi * torch.tanh(z)
    return torch.polar(torch.ones_like(phase), phase)


def resize(field, size):
    if field.shape[-1] == size:
        return field
    return torch.complex(F.interpolate(field.real, size=(size, size), mode="nearest"),
                         F.interpolate(field.imag, size=(size, size), mode="nearest"))
