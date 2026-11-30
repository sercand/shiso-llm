#!/usr/bin/env python3
"""Capture an independent reference for the background remover at a picture's own shape.

Every number here comes from the upstream BiRefNet_dynamic code, loaded from
the Hugging Face repository at a pinned revision with `trust_remote_code`, run
in float32 on the CPU. Nothing in it shares a kernel or a line with the Rust
port (nor with `idol_models.py`, the splat SDK's restatement that the fixed
1024 case is graded against), so a matte that matches can be wrong only if both
implementations are wrong the same way.

The working size is the port's rule, restated here so the reference reads the
same pixels: keep the aspect, scale so the long side is at most 2304 and the
short side at least 256 (the long bound winning), round each side to the
nearest multiple of 64, clamp to [256, 2304]. The picture is resized to it and
the sigmoid matte back to the picture's size with
`F.interpolate(..., mode="bilinear", align_corners=True)`, as the upstream eval
path resizes its predictions, and normalised with the ImageNet mean and std.

    compose  build the committed input: the idol axolotl over the LFM2 noise
             picture, 1500x1000 (non-square and off the 64 grid, so both the
             aspect and the resampling are exercised)
    matte    run the reference on input.png; writes alpha.u8 and meta.json

Writes into test-vectors/references/birefnet_dynamic/ and never overwrites a
fixture: an existing file stops the run.

    python -I scripts/reference/birefnet_dynamic_reference.py compose
    python -I scripts/reference/birefnet_dynamic_reference.py matte
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "test-vectors" / "references" / "birefnet_dynamic"
HF_REPO = "ZhengPeng7/BiRefNet_dynamic"
REVISION = "280306042f57b7a33854319da62fd86aaa89ec4c"
MIN_SIDE, MAX_SIDE, MULTIPLE = 256, 2304, 64
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def fresh(name):
    path = OUT / name
    if path.exists():
        sys.exit(f"{path} exists; delete it to recapture")
    return path


def working_size(w, h):
    """(work_w, work_h), the port's `native_working_size`."""
    long, short = max(w, h), max(min(w, h), 1)
    if long > MAX_SIDE:
        scale = MAX_SIDE / long
    elif short < MIN_SIDE:
        scale = min(MIN_SIDE / short, MAX_SIDE / long)
    else:
        scale = 1.0

    def side(v):
        # Rust's f64::round is half away from zero; Python's round is half to
        # even. floor(x + 0.5) is the former for the non-negative x here.
        grid = math.floor(v * scale / MULTIPLE + 0.5)
        return min(max(grid * MULTIPLE, MIN_SIDE), MAX_SIDE)

    return side(w), side(h)


def compose(_args):
    OUT.mkdir(parents=True, exist_ok=True)
    path = fresh("input.png")
    background = Image.open(REPO / "test-vectors/vision/references/lfm2/photo-480.png").convert("RGB")
    canvas = background.resize((1500, 1000), Image.BICUBIC)
    subject = Image.open(REPO / "test-vectors/references/idol/matte_input.png").convert("RGB")
    rgb = np.asarray(subject).astype(np.int32)
    # The subject sits on pure black: anything brighter is the axolotl.
    mask = Image.fromarray(((rgb.max(axis=2) > 24) * 255).astype(np.uint8))
    canvas.paste(subject, (620, 150), mask)
    canvas.save(path)
    print(f"wrote {path}")


def matte(_args):
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForImageSegmentation

    torch.manual_seed(0)
    net = AutoModelForImageSegmentation.from_pretrained(
        HF_REPO, revision=REVISION, trust_remote_code=True
    )
    net = net.eval().float()
    rgb = np.array(Image.open(OUT / "input.png").convert("RGB"))
    h, w = rgb.shape[:2]
    work_w, work_h = working_size(w, h)
    t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    t = F.interpolate(t, size=(work_h, work_w), mode="bilinear", align_corners=True)
    t = (t - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    with torch.no_grad():
        pred = net(t)[-1].sigmoid()
    pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=True)[0, 0]
    alpha = (pred.clamp(0, 1) * 255).to(torch.uint8).numpy()
    fresh("alpha.u8").write_bytes(alpha.tobytes())
    meta = {
        "width": w,
        "height": h,
        "work_width": work_w,
        "work_height": work_h,
        "repo": HF_REPO,
        "revision": REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "alpha": "uint8, row-major, (pred.clamp(0, 1) * 255) truncated",
    }
    fresh("meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["compose", "matte"])
    args = ap.parse_args()
    {"compose": compose, "matte": matte}[args.stage](args)


if __name__ == "__main__":
    main()
