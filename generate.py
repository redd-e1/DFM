"""Generate digits with a trained cDFM.

python generate.py                        every digit, 8 samples each
python generate.py --digit 4 --count 16   only fours
python generate.py --stages               the image after each of the four stages
"""
import argparse
import math

import torch
from torch.nn import functional as F
from torchvision.utils import save_image

from cdfm import CDFM


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = CDFM(width=checkpoint["width"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="weights/cdfm_large.pt")
    p.add_argument("--digit", type=int, choices=range(10), help="default: all ten")
    p.add_argument("--count", type=int, default=8, help="samples per digit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stages", action="store_true", help="one row per sample, one column per stage")
    p.add_argument("--out", default="samples.png")
    args = p.parse_args()

    digits = range(10) if args.digit is None else [args.digit]
    labels = torch.tensor([d for d in digits for _ in range(args.count)])
    z = torch.randn(len(labels), 1, 4, 4, generator=torch.Generator().manual_seed(args.seed))
    images = load_model(args.weights)(labels, z)

    if args.stages:
        images = torch.stack([F.interpolate(x[:, None], size=(64, 64), mode="nearest") for x in images], 1).flatten(0, 1)
        columns = 4
    else:
        images = images[-1][:, None]
        columns = args.count if args.digit is None else math.ceil(math.sqrt(args.count))
    save_image(images.clamp(0, 1), args.out, nrow=columns)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
