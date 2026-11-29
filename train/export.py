"""Pack a train.py checkpoint into the browser's flat weight layout (web/engine.js `layout`), and optionally dump the
gradient self-test case that web/selftest.html replays.

  python export.py out/chameleon.pt --out ../web/pretrained/mine.bin
  python export.py out/chameleon.pt --selftest ../web/selftest
"""
import argparse
import json
from argparse import Namespace
from pathlib import Path

import torch

from train import build, crop_offsets, load_target, lpips_crop_loss, pack, sample

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--out", default="")
    p.add_argument("--selftest", default="")
    p.add_argument("--img", default="../web/samples/chameleon.png")
    a = p.parse_args()
    torch.manual_seed(0)
    ck = torch.load(a.ckpt, map_location="cpu")
    m = build(Namespace(**{**ck["args"], "init": a.ckpt, "update_prob": 1.0}), torch.device("cpu"))
    if a.out:
        pack(m).tofile(a.out)
        print("wrote", a.out)
    if a.selftest:
        G, pad, S, s, B, T = 32, 4, 8, 2, 4, 3
        out = Path(a.selftest)
        out.mkdir(exist_ok=True, parents=True)
        tgt = load_target(a.img, G, pad, S)
        with torch.no_grad():
            x = m.seed(B, G, "cpu")
            xs = []
            for t in range(40):
                x = m.step(x)
                if t in (5, 12, 25, 39):
                    xs.append(x[len(xs)].clone())
            x0 = torch.stack(xs) * 1.3   # scale so some values exceed 1 (exercises the overflow term)
        delta = (0.37, 0.81)
        x = x0.clone()
        for _ in range(T):
            x = m.step(x)
        img, feats = m.render(x, s, delta)
        tq = sample(tgt[None], s, delta, scale=S)
        d = img - tq
        al = tq[:, 3:4] - feats[:, 3:4] * 2
        l_img = (d**2).mean() + d.abs().mean() + (al**2).mean() + al.abs().mean()
        loss = l_img + 100 * (x - x.clamp(-1, 1)).abs().mean()
        lp = {"j": 3, "slot": 4, "weight": 1.0}   # LPIPS on the centre crop of the most-grown sample
        loss = loss + lp["weight"] * lpips_crop_loss(m, x, tgt, S, lp["j"], *crop_offsets(G, pad, S)[lp["slot"]])
        loss.backward()
        pack(m).tofile(out / "theta.bin")
        pack(m, grads=True).tofile(out / "grad.bin")
        x0.permute(0, 2, 3, 1).contiguous().numpy().tofile(out / "x0.bin")
        x.detach().permute(0, 2, 3, 1).contiguous().numpy().tofile(out / "xT.bin")
        tgt.permute(1, 2, 0).contiguous().numpy().tofile(out / "target.bin")
        (out / "case.json").write_text(json.dumps({"G": G, "pad": pad, "S": S, "s": s, "B": B, "T": T, "fc": m.fc,
                                                   "hid": m.hid, "delta": delta, "loss_img": float(l_img), "lp": lp}))
        print("selftest case written; loss_img", float(l_img))
