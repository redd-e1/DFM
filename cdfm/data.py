"""MNIST at 64x64, split into 55,000 training and 5,000 validation digits. The test set is not used."""
import torch
import torch.nn.functional as F
from torchvision.datasets import MNIST


def load_mnist(root):
    """Downloads MNIST into `root` if it is not there. Returns images, labels, training ids, validation ids."""
    dataset = MNIST(root, train=True, download=True)
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(20260907))
    return dataset.data, dataset.targets, order[:55000], order[55000:]


def to_64(images, device="cpu"):
    """[B, 28, 28] uint8 to [B, 64, 64] in [0, 1]."""
    images = images.to(device=device, dtype=torch.float32).div(255)
    return F.interpolate(images[:, None], size=(64, 64), mode="bilinear", align_corners=False)[:, 0]
