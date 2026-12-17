"""The MNIST classifier that checks whether a generated digit is the one that was asked for."""
from pathlib import Path

import torch
from torch import nn

WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "classifier.pt"


def block(inputs, outputs, stride=1):
    return [nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1), nn.GroupNorm(8, outputs), nn.SiLU()]


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*block(1, 32), *block(32, 32, 2), *block(32, 64), *block(64, 64, 2), *block(64, 128))
        self.head = nn.Linear(128, 10)

    def forward(self, images):
        """images: [B, 64, 64] with values in [0, 1]."""
        x = self.features(images[:, None] * 2 - 1)
        return self.head(x.mean(dim=(2, 3)))


def load_classifier(device="cpu"):
    model = Classifier()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.to(device).eval().requires_grad_(False)
