#!/usr/bin/env python3
"""Capture an independent reference for the fixed-square background remover (RMBG-2.0).

Every number here comes from the upstream RMBG-2.0 code, loaded from the
Hugging Face repository at a pinned revision with `trust_remote_code`, run in
float32 on the CPU. Nothing in it shares a kernel or a line with the Rust port,
so a matte that matches can be wrong only if both implementations are wrong
the same way.

The checkpoint was trained on 1024 x 1024 squares, so every picture is read at
that square whatever its shape: resized to it and the sigmoid matte back to the
picture's size with `F.interpolate(..., mode="bilinear", align_corners=True)`
(the port's host resampling, so the comparison grades the network and not two
resizers), and normalised with the ImageNet mean and std.

The input is the dynamic remover's committed picture
(`test-vectors/references/birefnet_dynamic/input.png`, 1500x1000: non-square,
so the squash and the resize back are both exercised); compose it with
`birefnet_dynamic_reference.py compose` first.

Writes alpha.u8 and meta.json into test-vectors/references/rmbg2/ and never
overwrites a fixture: an existing file stops the run.

    python -I scripts/reference/rmbg2_reference.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "test-vectors" / "references" / "rmbg2"
INPUT = REPO / "test-vectors" / "references" / "birefnet_dynamic" / "input.png"
HF_REPO = "briaai/RMBG-2.0"
REVISION = "6a88d6a65119856a743be87ec1e6bee6f08e1f93"
SIDE = 1024
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def fresh(name):
    path = OUT / name
    if path.exists():
        sys.exit(f"{path} exists; delete it to recapture")
    return path


def main():
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForImageSegmentation

    OUT.mkdir(parents=True, exist_ok=True)
    alpha_path, meta_path = fresh("alpha.u8"), fresh("meta.json")
    torch.manual_seed(0)
    net = AutoModelForImageSegmentation.from_pretrained(
        HF_REPO, revision=REVISION, trust_remote_code=True
    )
    net = net.eval().float()
    rgb = np.array(Image.open(INPUT).convert("RGB"))
    h, w = rgb.shape[:2]
    t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    t = F.interpolate(t, size=(SIDE, SIDE), mode="bilinear", align_corners=True)
    t = (t - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    with torch.no_grad():
        pred = net(t)[-1].sigmoid()
    pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=True)[0, 0]
    alpha = (pred.clamp(0, 1) * 255).to(torch.uint8).numpy()
    alpha_path.write_bytes(alpha.tobytes())
    meta = {
        "width": w,
        "height": h,
        "work_width": SIDE,
        "work_height": SIDE,
        "input": "test-vectors/references/birefnet_dynamic/input.png",
        "repo": HF_REPO,
        "revision": REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "alpha": "uint8, row-major, (pred.clamp(0, 1) * 255) truncated",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
