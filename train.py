"""Train cDFM on MNIST, or a version of it with one part replaced.

python train.py                                       small model
python train.py --width 161 --steps 51570             large model
python train.py --operator identity                   no propagation
python train.py --variant restart                     no field carried between stages
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for repeatable runs on CUDA

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.utils import save_image

from cdfm.ablations import VARIANTS
from cdfm.classifier import load_classifier
from cdfm.data import load_mnist, to_64
from cdfm.operators import OPERATORS

BATCH = 32
CHUNK = 8  # the batch goes through the model in chunks to save memory


def pairwise_mse(a, b):
    a, b = a.flatten(1), b.flatten(1)
    return (a.square().mean(1)[:, None] + b.square().mean(1)[None, :] - 2 * a @ b.T / a.shape[1]).clamp_min(0)


def best_match(cost):
    """Pair every generated image with a different real one so that the total cost is lowest."""
    _, columns = linear_sum_assignment(cost.double().cpu().numpy())
    return torch.as_tensor(columns, device=cost.device)


def shrink(images, size):
    return F.interpolate(images[:, None], size=(size, size), mode="area")[:, 0]


def train_step(model, optimizer, real, labels, z):
    """All 32 images in a batch are the same digit.

    Nothing says which noise should become which real digit, so we generate first, pair
    each generated image with a real one, and then train each image towards its pair.
    The error is measured after every stage, on real digits shrunk to that stage's size.
    """
    with torch.no_grad():
        chunks = [model(labels[i:i + CHUNK], z[i:i + CHUNK]) for i in range(0, BATCH, CHUNK)]
        stages = [torch.cat(images) for images in zip(*chunks)]
        cost = sum(pairwise_mse(x, shrink(real, x.shape[-1])) for x in stages) / len(stages)
        real = real[best_match(cost)]

    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for i in range(0, BATCH, CHUNK):
        stages = model(labels[i:i + CHUNK], z[i:i + CHUNK])
        loss = sum((x - shrink(real[i:i + CHUNK], x.shape[-1])).square().mean() for x in stages) / len(stages)
        (loss / (BATCH // CHUNK)).backward()
        total += loss.item()
    optimizer.step()
    return total / (BATCH // CHUNK)


@torch.no_grad()
def class_accuracy(model, classifier, seed, device, sheet=None):
    """Percentage of 320 generated images (32 per digit) that the classifier reads as the requested digit."""
    z = torch.randn((320, 1, 4, 4), generator=torch.Generator().manual_seed(4000 + seed)).to(device)
    labels = torch.arange(10, device=device).repeat_interleave(32)
    images = torch.cat([model(y, x)[-1] for y, x in zip(labels.split(32), z.split(32))]).clamp(0, 1)
    if sheet:
        save_image(images[:, None], sheet, nrow=32)
    predicted = torch.cat([classifier(x).argmax(1) for x in images.split(32)])
    return 100 * (predicted == labels).float().mean().item()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data", help="MNIST is downloaded here")
    p.add_argument("--out", default="runs/cdfm")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--operator", default="asm", choices=OPERATORS)
    p.add_argument("--variant", default="cdfm", choices=VARIANTS)
    p.add_argument("--aperture-size", type=int, default=32, choices=(4, 8, 16, 32, 64))
    p.add_argument("--distance", type=float, default=8.0, help="propagation distance")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images, digits, train_ids, _ = load_mnist(args.data)
    train_ids = [train_ids[digits[train_ids] == d] for d in range(10)]
    model = VARIANTS[args.variant](width=args.width, aperture_size=args.aperture_size, operator=args.operator,
                                   distance=args.distance, operator_seed=args.seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    classifier = load_classifier(device)
    real_rng = torch.Generator().manual_seed(1000 + args.seed)
    noise_rng = torch.Generator(device=device).manual_seed(2000 + args.seed)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}")

    history = []
    for step in range(1, args.steps + 1):
        digit = (step - 1) % 10
        ids = train_ids[digit]
        real = to_64(images[ids[torch.randperm(len(ids), generator=real_rng)[:BATCH]]], device)
        z = torch.randn((BATCH, 1, 4, 4), generator=noise_rng, device=device)
        loss = train_step(model, optimizer, real, torch.full((BATCH,), digit, device=device), z)
        if step % 100 == 0:
            print(f"step {step}  loss {loss:.4f}", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            accuracy = class_accuracy(model, classifier, args.seed, device, out / f"samples_{step:06d}.png")
            print(f"step {step}  class accuracy {accuracy:.1f}%", flush=True)
            history.append({"step": step, "class_accuracy": accuracy})
            (out / "metrics.json").write_text(json.dumps({**vars(args), "history": history}, indent=2))
    torch.save({"width": args.width, "model": model.state_dict()}, out / "model.pt")


if __name__ == "__main__":
    main()
