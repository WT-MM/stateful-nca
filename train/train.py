"""Train a growing NCA whose decoder reads position from the cell state (or, for the baseline, from the pixel grid).

  state   [B, 32, G, G]; channel 3 is alpha (alive), the last 2 channels are the position code
  step    perception (identity, Sobel x, Sobel y, Laplacian; wraps around) -> 128 -> ReLU -> 32, residual update,
          applied only to living cells (3x3 max-pool of alpha > 0.1)
  render  sample the state bilinearly at any pixels-per-cell scale, then a small SIREN decoder turns each sample into
          premultiplied RGBA. Its two coordinate inputs are
            --pos state : tanh(last two state channels)          (moves with the cells)
            --pos grid  : 2 * frac(q) - 1, q = the query point     (fixed to the cell grid, as in Cells to Pixels)
          both through sin/cos(pi * .). Everything else is identical.
  loss    L1 + L2 on premultiplied RGBA at a random sub-cell lattice offset, alpha shape loss, overflow penalty,
          and (second half of the run) a cut-down LPIPS term on one 128 px crop

This is the recipe the browser trainer (web/engine.js) implements, so a state-mode checkpoint can be packed into the
browser's weight layout with export.py.

  python train.py --img ../web/samples/chameleon.png --name chameleon
  python train.py --img ../web/samples/chameleon.png --name chameleon_grid --pos grid
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

FILTERS = torch.tensor(
    [
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        [[1, 2, 1], [2, -12, 2], [1, 2, 1]],
    ],
    dtype=torch.float32,
)


def load_target(path: str, G: int, pad: int, S: int) -> torch.Tensor:
    """Premultiplied RGBA target [4, G*S, G*S]; the image is fitted inside the unpadded cells."""
    im = Image.open(path).convert("RGBA")
    box = (G - 2 * pad) * S
    w, h = im.size
    k = box / max(w, h)
    im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
    canvas = Image.new("RGBA", (G * S, G * S), (0, 0, 0, 0))
    canvas.paste(im, ((G * S - im.size[0]) // 2, (G * S - im.size[1]) // 2))
    t = torch.from_numpy(np.asarray(canvas).astype(np.float32) / 255.0).permute(2, 0, 1)
    t[:3] *= t[3:4]
    return t


def lattice(n: int, s: float, offset: float, device) -> torch.Tensor:
    """Query points of the render lattice along one axis, in cell units: pixel centres at s pixels per cell, shifted."""
    return (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / s + offset


def sample(x: torch.Tensor, s: float, delta, scale: float = 1.0) -> torch.Tensor:
    """Bilinear, wrap-around sample of x [B,C,H,W] on the lattice Q(s, delta) (separable).
    scale = pixels per cell of x (1 for the cell state, S for the full-resolution target)."""
    n = int(round(x.shape[-1] / scale * s))
    out = x
    for dim, dl in ((2, delta[0]), (3, delta[1])):
        L = x.shape[dim]
        pos = torch.remainder(lattice(n, s, dl, x.device) * scale, L) - 0.5
        f = torch.floor(pos)
        wgt = pos - f
        i0 = torch.remainder(f.long(), L)
        i1 = torch.remainder(i0 + 1, L)
        shape = [1, 1, 1, 1]
        shape[dim] = n
        wgt = wgt.reshape(shape)
        out = out.index_select(dim, i0) * (1 - wgt) + out.index_select(dim, i1) * wgt
    return out


class Model(torch.nn.Module):
    def __init__(self, C=32, fc=128, hid=64, layers=2, omega=10.0, update_prob=1.0, pos="state"):
        super().__init__()
        assert pos in ("state", "grid")
        self.C, self.fc, self.hid, self.omega, self.update_prob, self.pos = C, fc, hid, omega, update_prob, pos
        self.w1 = torch.nn.Parameter(torch.randn(fc, 4 * C) * 0.2 * math.sqrt(2.0 / (fc + 4 * C)))
        self.b1 = torch.nn.Parameter(torch.zeros(fc))
        self.w2 = torch.nn.Parameter(torch.zeros(C, fc))
        dims = [4 + C - 2] + [hid] * (layers + 1) + [4]   # sin/cos of the 2 coordinates + the other 30 channels
        self.dw, self.db = torch.nn.ParameterList(), torch.nn.ParameterList()
        for i in range(len(dims) - 1):
            fan = dims[i]
            bound = 1.0 / fan if i == 0 else math.sqrt(6.0 / fan) / omega
            self.dw.append(torch.nn.Parameter((torch.rand(dims[i + 1], fan) * 2 - 1) * bound))
            self.db.append(torch.nn.Parameter((torch.rand(dims[i + 1]) * 2 - 1) / math.sqrt(fan)))
        self.register_buffer("filters", FILTERS.clone())

    def nca_params(self):
        return [self.w1, self.b1, self.w2]

    def dec_params(self):
        return list(self.dw) + list(self.db)

    @staticmethod
    def alive(x):
        return F.max_pool2d(x[:, 3:4], 3, 1, 1) > 0.1

    def seed(self, n, G, device):
        s = torch.zeros(n, self.C, G, G, device=device)
        s[:, 3:, G // 2, G // 2] = 1.0
        return s

    def step(self, x):
        b, c, h, w = x.shape
        pre = self.alive(x)
        y = F.pad(x.reshape(b * c, 1, h, w), [1, 1, 1, 1], "circular")
        p = F.conv2d(y, self.filters[:, None]).reshape(b, c * 4, h, w)
        hdn = torch.relu(F.conv2d(p, self.w1[:, :, None, None], self.b1))
        d = F.conv2d(hdn, self.w2[:, :, None, None])
        if self.update_prob < 1.0:
            d = d * (torch.rand(b, 1, h, w, device=x.device) + self.update_prob).floor()
        x = x + d * pre.float()
        return x * (pre & self.alive(x)).float()

    def decode(self, feats, coord, mask=True):
        """feats [B,C,H,W] sampled state, coord [B or 1,2,H,W] in [-1,1] -> premultiplied RGBA [B,4,H,W]."""
        uv = (coord * math.pi).expand(feats.shape[0], -1, -1, -1)
        z = torch.cat([torch.sin(uv), torch.cos(uv), feats[:, : self.C - 2]], 1)
        n = len(self.dw)
        for i in range(n):
            z = F.conv2d(z, self.dw[i][:, :, None, None], self.db[i])
            if i < n - 1:
                z = torch.sin(self.omega * z)
        return z * self.alive(feats).float() if mask else z

    def render(self, x, s, delta=(0.0, 0.0), coord_delta=None, mask=True):
        """Render state x at s pixels per cell on the lattice offset by delta (in cells).
        Grid mode takes its coordinate at the query point offset by coord_delta (default: delta); the shift test in
        eval.py uses this to move the state under a fixed pixel grid."""
        feats = sample(x, s, delta)
        if self.pos == "state":
            coord = torch.tanh(feats[:, self.C - 2 :])
        else:
            cd = delta if coord_delta is None else coord_delta
            n = feats.shape[-1]
            fy = torch.remainder(lattice(n, s, cd[0], x.device), 1.0)
            fx = torch.remainder(lattice(n, s, cd[1], x.device), 1.0)
            coord = torch.stack(torch.broadcast_tensors(fy[:, None], fx[None, :]))[None] * 2 - 1
        return self.decode(feats, coord, mask), feats


def composite(img):
    """Premultiplied RGBA -> RGB over white."""
    return img[:, :3] + (1 - img[:, 3:4])


@torch.no_grad()
def psnr_after(model, tgt, G, pad, S, steps_list, n=2):
    """Grow from the seed, render at S px per cell, PSNR over white on the content box."""
    x = model.seed(n, G, tgt.device)
    res, done = {}, 0
    for steps in steps_list:
        for _ in range(steps - done):
            x = model.step(x)
        done = steps
        comp = composite(model.render(x, S)[0]).clamp(0, 1)
        lo, hi = pad * S, (G - pad) * S
        mse = ((comp - composite(tgt[None]))[..., lo:hi, lo:hi] ** 2).mean()
        res[steps] = float(-10 * torch.log10(mse + 1e-10))
        res[f"img{steps}"] = comp[0]
    return res


def lr_scale(a, it):
    return a.lr_min + (1 - a.lr_min) * 0.5 * (1 + math.cos(math.pi * it / a.iters))


LP_CROP = 128
_LP = None


def crop_offsets(G, pad, S):
    """The 9 fixed LPIPS crop windows (pixel offsets) covering the content box; same list as engine.js cropOff."""
    lo, hi = pad * S - 8, (G - pad) * S + 8 - LP_CROP
    pos = [lo, (lo + hi) // 2, hi]
    return [(oy, ox) for oy in pos for ox in pos]


def lpips_crop_loss(model, x, tgt, S, j, oy, ox):
    """LPIPS cut down for the browser (export_vgg.py): VGG16 to relu3_3, on one 128 px crop of sample j at full scale."""
    global _LP
    from export_vgg import load_net, lp3
    if _LP is None:
        _LP = load_net()[0].to(x.device)
    comp = composite(model.render(x[j : j + 1], S)[0])[..., oy : oy + LP_CROP, ox : ox + LP_CROP]
    t = composite(tgt[None])[..., oy : oy + LP_CROP, ox : ox + LP_CROP]
    return lp3(_LP, comp * 2 - 1, t * 2 - 1)


def compute_loss(model, x, tgt, a, lp_pick=None):
    """One random sub-cell lattice offset per call (--jitter 0: always offset 0, as Cells to Pixels trains).
    lp_pick = (sample j, crop slot) adds the LPIPS term on that crop."""
    delta = (np.random.rand(), np.random.rand()) if a.jitter else (0.0, 0.0)
    img, feats = model.render(x, a.s_train, delta)
    tq = sample(tgt[None], a.s_train, delta, scale=a.S)
    d = img - tq
    al = tq[:, 3:4] - feats[:, 3:4] * 2.0
    loss = (d**2).mean() + d.abs().mean() + (al**2).mean() + al.abs().mean()
    loss = loss + a.overflow * (x - x.clamp(-1, 1)).abs().mean()
    if lp_pick is not None:
        oy, ox = crop_offsets(a.grid, a.pad, a.S)[lp_pick[1]]
        loss = loss + a.lpw * lpips_crop_loss(model, x, tgt, a.S, lp_pick[0], oy, ox)
    return loss


def orthogonalize(g, steps=5):
    """Newton-Schulz iteration towards the nearest semi-orthogonal matrix (the quintic used by Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    for _ in range(steps):
        A = x @ x.T
        x = a * x + (b * A + c * A @ A) @ x
    return x.T if tall else x


class Muon(torch.optim.Optimizer):
    """Momentum, then an orthogonalised (Nesterov) update, for weight matrices (Jordan et al. 2024)."""

    def __init__(self, params, lr, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("m", torch.zeros_like(p))
                buf.lerp_(p.grad, 1 - g["momentum"])
                u = orthogonalize(p.grad.lerp(buf, g["momentum"]))
                p.add_(u, alpha=-g["lr"] * max(1.0, p.shape[0] / p.shape[1]) ** 0.5)


class Opts:
    """Several optimizers stepped together (Muon on matrices, Adam on the rest)."""

    def __init__(self, opts):
        self.opts = opts
        self.param_groups = [g for o in opts for g in o.param_groups]

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()


def make_opt(model, a):
    groups = [{"params": model.nca_params(), "lr": a.lr}, {"params": model.dec_params(), "lr": a.lr * a.lr_dec_mul}]
    if a.muon > 0:   # weight matrices on Muon at lr * a.muon, biases on Adam
        mat = [{"params": [p for p in g["params"] if p.ndim == 2], "lr": g["lr"] * a.muon} for g in groups]
        vec = [{"params": [p for p in g["params"] if p.ndim != 2], "lr": g["lr"]} for g in groups]
        opt = Opts([Muon(mat, a.lr), torch.optim.Adam(vec)])
    else:
        opt = torch.optim.Adam(groups)
    return opt, [g["lr"] for g in opt.param_groups]


def damage_(x, b, G, pad):
    """Erase a random disc (radius 2-5 cells, centre in the middle half of the content box) of sample b, in place."""
    r = np.random.uniform(2.0, 5.0)
    cy, cx = np.random.uniform(pad + 0.25 * (G - 2 * pad), pad + 0.75 * (G - 2 * pad), 2)
    yy = torch.arange(G, device=x.device, dtype=torch.float32) + 0.5
    x[b] = x[b] * (((yy[:, None] - cy) ** 2 + (yy[None, :] - cx) ** 2) >= r * r).float()


def train_iter(model, opt, pool, tgt, a, it):
    """One pooled-rollout iteration. Even iterations: a fresh seed in slot 0. Odd iterations (if --persist > 0): no
    seed; one sample is damaged and the batch ages up to --persist steps without gradient first, so the loss also sees
    old and freshly wounded organisms."""
    idx = np.random.choice(a.pool, a.batch, replace=False)
    x = pool[idx]
    if a.persist > 0 and it % 2 == 1:
        if a.dmg:
            damage_(x, np.random.randint(a.batch), a.grid, a.pad)
        with torch.no_grad():
            for _ in range(int(np.random.randint(0, a.persist + 1))):
                x = model.step(x)
    else:
        x[:1] = model.seed(1, a.grid, x.device)
    for _ in range(int(np.random.randint(a.steps[0], a.steps[1] + 1))):
        x = model.step(x)
    use_lp = a.lpw > 0 and it % a.lp_every == 0 and it >= a.lp_start * a.iters
    loss = compute_loss(model, x, tgt, a, (np.random.randint(a.batch), np.random.randint(9)) if use_lp else None)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    for p in model.nca_params():   # normalised NCA gradients
        p.grad /= p.grad.norm() + 1e-8
    opt.step()
    pool[idx] = x.detach()
    return loss


# The browser keeps all weights in one flat float32 array (engine.js `layout`); the first decoder layer is padded
# from 34 to 36 inputs.
def pack(model, grads=False):
    assert model.pos == "state", "the browser only implements the state-carried code"
    g = (lambda p: p.grad) if grads else (lambda p: p.data)
    d0 = torch.zeros(model.hid, 36)
    d0[:, :34] = g(model.dw[0]).cpu()
    parts = [g(model.w1), g(model.b1), g(model.w2), d0, g(model.db[0]), g(model.dw[1]), g(model.db[1]),
             g(model.dw[2]), g(model.db[2]), g(model.dw[3]), g(model.db[3])]
    return torch.cat([p.detach().cpu().reshape(-1) for p in parts]).numpy().astype(np.float32)


def unpack(model, theta):
    """Inverse of pack: load browser weights (e.g. web/weights/warm.bin) into model."""
    t = torch.from_numpy(np.asarray(theta, dtype=np.float32)).to(model.w1.device)
    params = [model.w1, model.b1, model.w2, None, model.db[0], model.dw[1], model.db[1],
              model.dw[2], model.db[2], model.dw[3], model.db[3]]
    i = 0
    with torch.no_grad():
        for p in params:
            if p is None:
                model.dw[0].copy_(t[i : i + model.hid * 36].reshape(model.hid, 36)[:, :34])
                i += model.hid * 36
            else:
                p.copy_(t[i : i + p.numel()].reshape(p.shape))
                i += p.numel()
    assert i == t.numel(), f"weight file has {t.numel()} floats, model needs {i}"


def build(a, dev):
    model = Model(a.C, a.fc, a.hid, a.layers, a.omega, a.update_prob, a.pos).to(dev)
    if a.init.endswith(".bin"):
        unpack(model, np.fromfile(a.init, dtype=np.float32))
    elif a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev)["model"])
    return model


def default_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    tgt = load_target(a.img, a.grid, a.pad, a.S).to(dev)
    model = build(a, dev)
    opt, base_lrs = make_opt(model, a)
    pool = model.seed(a.pool, a.grid, dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log, t0 = [], time.time()
    for it in range(a.iters):
        for g, base in zip(opt.param_groups, base_lrs):
            g["lr"] = base * lr_scale(a, it)
        loss = train_iter(model, opt, pool, tgt, a, it)
        if (it + 1) % a.eval_every == 0 or it + 1 == a.iters:
            ev = psnr_after(model, tgt, a.grid, a.pad, a.S, (48, 192))
            rec = {"it": it + 1, "secs": round(time.time() - t0, 1), "loss": round(float(loss), 4),
                   "psnr@48": round(ev[48], 2), "psnr@192": round(ev[192], 2)}
            print(json.dumps(rec), flush=True)
            log.append(rec)
    im = torch.cat([ev["img48"], ev["img192"]], 2)
    Image.fromarray((im.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(out / f"{a.name}.png")
    torch.save({"model": model.state_dict(), "args": vars(a)}, out / f"{a.name}.pt")
    (out / f"{a.name}.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))
    print("saved", out / f"{a.name}.pt")


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--img", default="../web/samples/chameleon.png")
    p.add_argument("--pos", default="state", choices=["state", "grid"], help="where the decoder's coordinate comes from")
    p.add_argument("--name", default="run")
    p.add_argument("--out", default="out")
    p.add_argument("--device", default=default_device())
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", default="", help="start from a checkpoint (.pt) or browser weights (.bin, e.g. ../web/weights/warm.bin)")
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--grid", type=int, default=32, help="cells per side")
    p.add_argument("--pad", type=int, default=4, help="empty cells around the image")
    p.add_argument("--S", type=int, default=8, help="target pixels per cell")
    p.add_argument("--s_train", type=float, default=2, help="pixels per cell of the training render")
    p.add_argument("--jitter", type=int, default=1, help="1: random sub-cell offset of the training lattice each "
                   "iteration (browser recipe); 0: fixed lattice, as in Cells to Pixels")
    p.add_argument("--C", type=int, default=32)
    p.add_argument("--fc", type=int, default=128)
    p.add_argument("--hid", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--omega", type=float, default=10.0)
    p.add_argument("--update_prob", type=float, default=1.0, help="per-cell update probability (classic growing NCA: 0.5)")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--pool", type=int, default=64)
    p.add_argument("--steps", type=int, nargs=2, default=[8, 16], help="NCA steps per iteration (random in this range)")
    p.add_argument("--persist", type=int, default=16, help="max ageing steps on odd iterations (0 = off)")
    p.add_argument("--dmg", type=int, default=1, help="damage one sample on the ageing iterations")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr_dec_mul", type=float, default=3.0, help="decoder learning rate = lr * this")
    p.add_argument("--lr_min", type=float, default=0.1, help="cosine schedule floor (fraction of lr)")
    p.add_argument("--muon", type=float, default=1.5, help="> 0: Muon on the weight matrices at lr * this; 0: Adam")
    p.add_argument("--overflow", type=float, default=100.0)
    p.add_argument("--lpw", type=float, default=0.25, help="weight of the LPIPS term (0 = off)")
    p.add_argument("--lp_every", type=int, default=4)
    p.add_argument("--lp_start", type=float, default=0.5, help="fraction of the run before the LPIPS term switches on")
    p.add_argument("--eval_every", type=int, default=500)
    return p


if __name__ == "__main__":
    train(parser().parse_args())
