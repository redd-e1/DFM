"""Versions of cDFM with one part changed, other than the propagation operator."""
import math

import torch.nn.functional as F

from .model import CDFM, Stage, noise_to_field, resize


class UniformStage(Stage):
    """One aperture value for the whole grid, so the aperture cannot vary in space."""

    def aperture_values(self, field, condition):
        x = super().aperture_values(field, condition)
        return x.mean(dim=(-2, -1), keepdim=True).expand_as(x)


class GainStage(Stage):
    """An aperture that can amplify the field. It starts from the same amplitude as the normal one."""

    shift = 4.0 - math.log(math.expm1(1.0 / (1.0 + math.exp(-4.0))))

    def amplitude(self, x):
        return F.softplus(x - self.shift)


class UniformAperture(CDFM):
    stage_class = UniformStage


class GainAperture(CDFM):
    stage_class = GainStage


class SingleScale(CDFM):
    """All four stages at 64x64."""

    sizes = (64, 64, 64, 64)


class Restart(CDFM):
    """Every stage starts again from the noise, so no field is carried from stage to stage."""

    def forward(self, labels, z):
        condition = self.class_embedding(labels)
        source = noise_to_field(z)
        return [stage(resize(source, stage.size), condition).abs().square()[:, 0] for stage in self.stages]


VARIANTS = {"cdfm": CDFM, "uniform_aperture": UniformAperture, "gain_aperture": GainAperture,
            "single_scale": SingleScale, "restart": Restart}
