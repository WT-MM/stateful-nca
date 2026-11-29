"""Export the truncated LPIPS-VGG used by lpips.js (VGG16 up to relu3_3 + the LPIPS linear weights for the first
three taps) as float16, and dump a self-test case for web/selftest_lpips.html.
  weights/vgg3.bin : per conv [Cout][3][3][Cin padded to x4] then bias[Cout]; then lin weights 64,128,256
VGG16 weights: torchvision (from the Oxford VGG release, CC BY 4.0). LPIPS linear weights: Zhang et al., BSD-2."""
import argparse
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
import lpips
from train import load_target

STAGES = 3


def load_net():
    """LPIPS-VGG with weights rounded to float16, so the reference matches what the browser loads."""
    L = lpips.LPIPS(net="vgg", verbose=False)
    convs = [m for s in (L.net.slice1, L.net.slice2, L.net.slice3) for m in s if isinstance(m, torch.nn.Conv2d)]
    lins = [L.lins[i].model[1].weight for i in range(STAGES)]
    with torch.no_grad():
        for p in [q for c in convs for q in (c.weight, c.bias)] + lins:
            p.copy_(p.half().float())
    return L, convs, lins


def lp3(L, x, y):
    """Truncated LPIPS; x, y in [-1, 1]."""
    fx, fy = L.net(L.scaling_layer(x)), L.net(L.scaling_layer(y))
    return sum(L.lins[i]((lpips.normalize_tensor(fx[i]) - lpips.normalize_tensor(fy[i])) ** 2).mean() for i in range(STAGES))


def pack(convs, lins):
    parts = []
    for c in convs:
        w = c.weight.detach().permute(0, 2, 3, 1)                      # [Cout,3,3,Cin]
        w = F.pad(w, (0, (-w.shape[-1]) % 4))
        parts += [w.reshape(-1), c.bias.detach().reshape(-1)]
    parts += [l.detach().reshape(-1) for l in lins]
    return torch.cat(parts).numpy().astype(np.float16)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="../web/weights/vgg3.bin"); p.add_argument("--selftest", default="../web/selftest_lpips")
    a = p.parse_args()
    L, convs, lins = load_net()
    pack(convs, lins).tofile(a.out); print("wrote", a.out, Path(a.out).stat().st_size, "bytes")
    if a.selftest:
        out = Path(a.selftest); out.mkdir(exist_ok=True, parents=True)
        t = load_target("../web/samples/parrot.png", 32, 4, 8); comp = (t[:3] + (1 - t[3:4]))[None, :, 64:192, 64:192]
        torch.manual_seed(0)
        pred = (F.avg_pool2d(F.pad(comp, (2, 2, 2, 2), mode="replicate"), 5, 1) + 0.03 * torch.randn_like(comp)).clamp(0, 1)
        pred.requires_grad_(True)
        loss = lp3(L, pred * 2 - 1, comp * 2 - 1); loss.backward()
        hwc = lambda z: F.pad(z[0].permute(1, 2, 0), (0, 1), value=1.0).contiguous().numpy().astype(np.float32)
        hwc(pred.detach()).tofile(out / "pred.bin"); hwc(comp).tofile(out / "target.bin")
        pred.grad[0].permute(1, 2, 0).contiguous().numpy().astype(np.float32).tofile(out / "grad.bin")
        (out / "loss.txt").write_text(repr(float(loss)))
        print("selftest case: loss", float(loss), "grad max", float(pred.grad.abs().max()))
