"""The claim in one check: with the coordinate read from the state, moving the cells by a sub-cell amount moves the
render exactly; with the coordinate read from the pixel grid, it does not. Untrained random weights; runs on CPU.

  python test_shift.py
"""
import torch

from eval import shift_error
from train import Model

torch.manual_seed(0)
for pos in ("state", "grid"):
    m = Model(pos=pos)
    torch.nn.init.normal_(m.w2, std=0.05)
    x = m.seed(1, 16, "cpu")
    x[:, 3:, 4:12, 4:12] += torch.rand(1, 29, 8, 8)   # random living cells, empty border (like the padding in training)
    for _ in range(2):
        x = m.step(x)
    err = shift_error(m, x, 8)
    print(f"{pos}: shift error {err:.4f} / 255")
    assert (err < 0.01) if pos == "state" else (err > 1.0), pos
print("PASS")
