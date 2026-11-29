"""Score a checkpoint from train.py: grow it from the seed, then measure

  shift error    move the state by a sub-cell amount (k/s cells, k = 1..s-1, along x, y and the diagonal) and render,
                 versus render and then move the picture by k pixels. Max difference in 0-255 grey levels.
                 Zero means sliding the cells slides the picture exactly.
  mesh strength  share of the Fourier power of the decoder's RGB output, inside the shape, that sits at the cell
                 grid's repeat frequency and its harmonics. Same idea as the paper's "comb power", but a whole-image
                 ratio, so it works on small grids and its numbers aren't comparable with the paper's.
  PSNR, LPIPS    against the target, over white, at s pixels per cell.

  python eval.py out/chameleon.pt out/chameleon_grid.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace

import torch
import torch.nn.functional as F

from train import build, composite, default_device, load_target


@torch.no_grad()
def shift_error(model, x, s):
    """Max |render(shifted state) - shifted render| in 0-255 grey levels over the 7 phases x 3 directions (s = 8)."""
    ref = composite(model.render(x, s)[0])
    worst = 0.0
    for d in ((1, 0), (0, 1), (1, 1)):
        for k in range(1, s):
            # (T_delta S)(q) = S(q - delta): sample the state at q - delta, keep the pixel grid where it was
            moved = composite(model.render(x, s, (-k / s * d[0], -k / s * d[1]), coord_delta=(0.0, 0.0))[0])
            worst = max(worst, float((moved - torch.roll(ref, (k * d[0], k * d[1]), (2, 3))).abs().max()) * 255)
    return worst


def soft_mask(alpha, s):
    """Where the target is opaque, eroded by one cell, then blurred by one cell (sigma = s px). The blur leaves
    essentially no power of its own at the cell frequency (Gaussian response exp(-2 pi^2) ~ 3e-9)."""
    inv = F.pad((alpha < 0.5).double()[None, None], (s, s, s, s), value=1.0)
    m = (F.max_pool2d(inv, 2 * s + 1, 1) == 0).double()
    r = 3 * s
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float64) ** 2 / (2 * s * s))
    k = k / k.sum()
    m = F.pad(m, (r, r, r, r), mode="circular")
    return F.conv2d(F.conv2d(m, k[None, None, :, None]), k[None, None, None, :])[0, 0]


def mesh_strength(rgb, w, G):
    """Share of the spectrum of rgb [3,H,W] (decoder output before the alive mask, weighted by w) that sits exactly
    at the cell frequency and its harmonics. The canvas wraps around, so a pattern that repeats every cell lands on
    exact FFT bins (multiples of G) with no leakage."""
    x = rgb.double()
    x = (x - (x * w).sum((-2, -1), keepdim=True) / w.sum()) * w
    P = torch.fft.fft2(x).abs().square().sum(0)
    lat = torch.zeros_like(P, dtype=torch.bool)
    lat[::G, ::G] = True
    lat[0, 0] = False
    return float(P[lat].sum() / P.sum())


def lpips_full(img, tgt):
    try:
        import lpips
    except ImportError:
        return float("nan")
    net = lpips.LPIPS(net="vgg", verbose=False).to(img.device)
    return float(net(img * 2 - 1, tgt * 2 - 1).mean())


@torch.no_grad()
def score(path, steps, device, img=None):
    ck = torch.load(path, map_location=device)
    a = Namespace(**{**ck["args"], "init": path})
    model = build(a, torch.device(device)).eval()
    tgt = load_target(img or a.img, a.grid, a.pad, a.S).to(device)
    x = model.seed(1, a.grid, device)
    for _ in range(steps):
        x = model.step(x)
    s = a.S
    rendered = model.render(x, s)[0]
    comp = composite(rendered).clamp(0, 1)
    tcomp = composite(tgt[None])
    lo, hi = a.pad * s, (a.grid - a.pad) * s
    mse = ((comp - tcomp)[..., lo:hi, lo:hi] ** 2).mean()
    raw = model.render(x, s, mask=False)[0][0, :3].cpu()
    return {
        "checkpoint": path, "pos": a.pos, "steps": steps,
        "shift_error": round(shift_error(model, x, s), 4),
        "mesh_strength": mesh_strength(raw, soft_mask(tgt[3].cpu(), s), a.grid),
        "psnr": round(float(-10 * torch.log10(mse + 1e-10)), 2),
        "lpips": round(lpips_full(comp, tcomp), 3),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--steps", type=int, default=192, help="NCA steps from the seed before scoring")
    p.add_argument("--img", default=None, help="target image (default: the one the checkpoint was trained on)")
    p.add_argument("--device", default=default_device())
    a = p.parse_args()
    rows = [score(c, a.steps, a.device, a.img) for c in a.checkpoints]
    for r in rows:
        print(json.dumps(r))
    if len(rows) > 1:
        cols = ["pos", "shift_error", "mesh_strength", "psnr", "lpips"]
        print("\n" + " | ".join(["checkpoint"] + cols), file=sys.stderr)
        for r in rows:
            print(" | ".join([r["checkpoint"]] + [f"{r[k]:.3g}" if isinstance(r[k], float) else str(r[k]) for k in cols]),
                  file=sys.stderr)
