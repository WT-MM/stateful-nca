# stateful-nca

Code for [Getting nerdsniped by weird artifacts in neural cellular automata](https://nca.wesleymaa.com) and the paper, [Equivariance as an interface property: state-carried positional codes in neural
cellular automata](web/paper.pdf) (NeurReps workshop, NeurIPS 2026).

[Cells to Pixels](https://cells2pixels.github.io/) renders a neural cellular automaton (NCA) at any
resolution: a small decoder turns each cell's hidden state into RGBA. The decoder is also told where the pixel
sits inside its cell, and because that coordinate comes from the pixel grid, every image gets a faint square
mesh. Here the decoder reads position from two channels of the cell's own state instead. The mesh goes away,
and moving the cells moves the picture exactly.

## What's here

- `web/`: the project page, with a WebGPU trainer that fits an NCA to your image in the browser in about 20
  seconds. Static files, no build step.
- `train/`: the same model in PyTorch. Trains the state-position version and the grid baseline, and measures
  both.

## Run the page

```bash
python3 -m http.server 8000 --directory web
```

Open http://localhost:8000 in a recent Chrome, Edge or Safari. `selftest.html`, `selftest_muon.html` and
`selftest_lpips.html` check the WebGPU gradients, optimizer step and perceptual loss against PyTorch.

## Replicate

```bash
cd train
pip install -r requirements.txt
python test_shift.py
python train.py --name state --jitter 0 --s_train 8
python train.py --name grid --pos grid --jitter 0 --s_train 8
python eval.py out/state.pt out/grid.pt
```

`test_shift.py` checks the main claim on random weights in about a second. Each training run is 4,000
iterations on the chameleon, a few minutes on an M3 Max (it uses CUDA, MPS or the CPU, whichever it finds).
`--jitter 0 --s_train 8` trains on a fixed 8-pixels-per-cell lattice like Cells to Pixels; without them you
get the browser's recipe. The first run downloads torchvision's VGG16 weights (528 MB) for the perceptual
loss; `--lpw 0` skips that.

What I got:

| position from | shift error | mesh strength | PSNR (dB) | LPIPS |
|---|---|---|---|---|
| the cells (`--pos state`) | 0.0 | 1.2×10⁻⁴ | 25.4 | 0.079 |
| the pixel grid (`--pos grid`) | 263 | 2.0×10⁻⁴ | 26.6 | 0.029 |

- Shift error: move the cells by a fraction of a cell, render, and compare with the picture moved by the same
  amount. Max difference in grey levels out of 255.
- Mesh strength: share of the decoder output's spectrum, inside the shape, at the cell spacing and its
  harmonics.

Sliding the cells moves the state version's picture exactly and breaks the grid version's badly. The grid
version is sharper, the same trade-off as in the paper. The mesh itself is faint in a run this small (only
1.6× apart); in the paper's setup (96 cells, longer training) the gap is about five orders of magnitude.

These are single short runs, not the paper's table. The paper's numbers come from a larger pipeline built on
the Cells to Pixels code (three seeds, and LIIF, LTE and hash-grid baselines). That code isn't here because the
upstream repository has no license.

The examples in `web/pretrained/` are the same model trained longer (64×64 cells, 80,000 iterations, from a
meta-trained warm start) and packed for the browser with `export.py`. The browser's warm start,
`web/weights/warm.bin`, was meta-trained on about 540 images that aren't included; `--init
../web/weights/warm.bin` starts from it.

## Credits

- Cells to Pixels (Pajouheshgar et al., SIGGRAPH 2026), the model this builds on. The sample images come from
  its data.
- Growing Neural Cellular Automata (Mordvintsev et al., Distill 2020).
- `web/weights/vgg3.bin`: the first three blocks of VGG16 (torchvision weights, originally from the Oxford
  Visual Geometry Group, CC BY 4.0) and LPIPS linear weights (Zhang et al. 2018, BSD-2-Clause), in float16.
- Muon optimizer (Jordan et al. 2024).

## Citation

```bibtex
@misc{maa2026interface,
  title  = {Equivariance as an interface property: state-carried positional
            codes in neural cellular automata},
  author = {Maa, Wesley},
  year   = {2026},
  note   = {Extended abstract, NeurIPS 2026 Workshop on Symmetry and Geometry
            in Neural Representations (NeurReps)}
}
```

## License

MIT, for the code. The credited weights and images keep their own terms.
