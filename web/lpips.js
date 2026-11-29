// LPIPS perceptual loss (the paper's loss term) for the browser trainer, cut down to what fits the budget:
// VGG16 up to relu3_3 (7 conv layers), on one 128x128 crop. Forward, the LPIPS distance at relu1_2 / relu2_2 /
// relu3_3, and the full backward pass to the input image, all as WebGPU compute kernels.
// train/export_vgg.py writes weights/vgg3.bin and the self-test case that selftest_lpips.html replays.
//
// Layouts: activations [y][x][C/4 vec4]; conv weights [Cout][tap 0..8][Cin/4 vec4] then bias [Cout/4 vec4].

import { halfStore, floatToHalf } from './half.js';

const N = 128;                                        // crop size (px)
const CONVS = [[3, 64, 128], [64, 64, 128], [64, 128, 64], [128, 128, 64], [128, 256, 32], [256, 256, 32], [256, 256, 32]];
const SHIFT = [-0.030, -0.088, -0.188], SCALE = [0.458, 0.448, 0.450];   // LPIPS input scaling layer

const prep = /* wgsl */`
@group(0) @binding(0) var<storage, read> src: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> act: array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= ${N * N}u) { return; }
  let c = src[gid.x].rgb*2.0 - 1.0;
  act[gid.x] = vec4f((c - vec3f(${SHIFT.join(', ')}))/vec3f(${SCALE.join(', ')}), 0.0);
}`;

// 3x3 conv + ReLU. One thread = 4 output channels of a 2x2 block of pixels: a layer's weights are megabytes and
// were being re-read for every pixel, so four pixels now share each weight load.
const convF = /* wgsl */`
struct CU { H:u32, Cin4:u32, Cout4:u32, inOff:u32, outOff:u32, wOff:u32, bOff:u32, p0:u32 };
@group(0) @binding(0) var<uniform> U: CU;
@group(0) @binding(1) var<storage, read> w: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> act: array<vec4f>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let H = i32(U.H); let x0 = i32(gid.x)*2; let y0 = i32(gid.y)*2; let co4 = gid.z;
  if (x0 >= H || y0 >= H || co4 >= U.Cout4) { return; }
  let bias = w[U.bOff + co4]; var a0 = bias; var a1 = bias; var a2 = bias; var a3 = bias; let row = 9u*U.Cin4;
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let wb = U.wOff + (co4*36u + u32((dy + 1)*3 + dx + 1))*U.Cin4;
    // the four pixels' taps; out-of-image taps are zero padding
    let ya = y0 + dy; let yb = ya + 1; let xa = x0 + dx; let xb = xa + 1;
    let va = ya >= 0; let vb = yb < H; let ua = xa >= 0; let ub = xb < H;
    let i0 = U.inOff + u32(max(ya, 0)*H + max(xa, 0))*U.Cin4; let i1 = U.inOff + u32(max(ya, 0)*H + min(xb, H - 1))*U.Cin4;
    let i2 = U.inOff + u32(min(yb, H - 1)*H + max(xa, 0))*U.Cin4; let i3 = U.inOff + u32(min(yb, H - 1)*H + min(xb, H - 1))*U.Cin4;
    let m0 = f32(va && ua); let m1 = f32(va && ub); let m2 = f32(vb && ua); let m3 = f32(vb && ub);
    for (var ci = 0u; ci < U.Cin4; ci++) {
      let w0 = w[wb + ci]; let w1 = w[wb + row + ci]; let w2 = w[wb + 2u*row + ci]; let w3 = w[wb + 3u*row + ci];
      let p0 = act[i0 + ci]*m0; let p1 = act[i1 + ci]*m1; let p2 = act[i2 + ci]*m2; let p3 = act[i3 + ci]*m3;
      a0 += vec4f(dot(w0, p0), dot(w1, p0), dot(w2, p0), dot(w3, p0));
      a1 += vec4f(dot(w0, p1), dot(w1, p1), dot(w2, p1), dot(w3, p1));
      a2 += vec4f(dot(w0, p2), dot(w1, p2), dot(w2, p2), dot(w3, p2));
      a3 += vec4f(dot(w0, p3), dot(w1, p3), dot(w2, p3), dot(w3, p3));
    }
  } }
  let o = U.outOff + u32(y0*H + x0)*U.Cout4 + co4; let z = vec4f(0.0);
  act[o] = max(a0, z); act[o + U.Cout4] = max(a1, z); act[o + u32(H)*U.Cout4] = max(a2, z); act[o + u32(H + 1)*U.Cout4] = max(a3, z);
}`;

const pool = /* wgsl */`
struct PU { H:u32, C4:u32, inOff:u32, outOff:u32 };
@group(0) @binding(0) var<uniform> U: PU;
@group(0) @binding(1) var<storage, read_write> act: array<vec4f>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let H = U.H; if (gid.x >= H || gid.y >= H || gid.z >= U.C4) { return; }
  let i = U.inOff + ((gid.y*2u)*(H*2u) + gid.x*2u)*U.C4 + gid.z; let r = H*2u*U.C4;
  act[U.outOff + (gid.y*H + gid.x)*U.C4 + gid.z] = max(max(act[i], act[i + U.C4]), max(act[i + r], act[i + r + U.C4]));
}`;

// LPIPS at one tap: unit-normalise features over channels, weighted squared difference to the target's,
// spatial mean. Writes the gradient w.r.t. the tapped conv's pre-ReLU output and the per-position loss.
const tap = /* wgsl */`
struct TU { HW:u32, C4:u32, fOff:u32, tOff:u32, lOff:u32, gOff:u32, add:u32, lossOff:u32, k:f32, p0:f32, p1:f32, p2:f32 };
@group(0) @binding(0) var<uniform> U: TU;
@group(0) @binding(1) var<storage, read> w: array<vec4f>;
@group(0) @binding(2) var<storage, read> act: array<vec4f>;
@group(0) @binding(3) var<storage, read> tf: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> g: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> lossb: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let p = gid.x; if (p >= U.HW) { return; }
  let fb = U.fOff + p*U.C4; let tb = U.tOff + p*U.C4;
  var r2 = 0.0; var t2 = 0.0;
  for (var c = 0u; c < U.C4; c++) { let f = act[fb + c]; let t = tf[tb + c]; r2 += dot(f, f); t2 += dot(t, t); }
  let r = sqrt(r2); let n = r + 1e-10; let tn = sqrt(t2) + 1e-10;
  var s = 0.0; var L = 0.0;
  for (var c = 0u; c < U.C4; c++) {
    let f = act[fb + c]; let d = f/n - tf[tb + c]/tn; let wl = w[U.lOff + c];
    L += dot(wl, d*d); s += dot(f, 2.0*wl*d);
  }
  let coef = select(0.0, s/(r*n*n), r > 0.0);
  for (var c = 0u; c < U.C4; c++) {
    let f = act[fb + c]; let d = f/n - tf[tb + c]/tn;
    let gf = (2.0*w[U.lOff + c]*d/n - f*coef)*U.k*step(vec4f(1e-30), f);   // g buffers hold dL/d(pre-ReLU)
    if (U.add == 1u) { g[U.gOff + p*U.C4 + c] += gf; } else { g[U.gOff + p*U.C4 + c] = gf; }
  }
  lossb[U.lossOff + p] = L*U.k;
}`;

// backward through max-pool: route the pooled gradient to the first maximum of each 2x2 window
const unpool = /* wgsl */`
struct NU { H:u32, C4:u32, preOff:u32, gPoolOff:u32, gOutOff:u32, p0:u32, p1:u32, p2:u32 };
@group(0) @binding(0) var<uniform> U: NU;
@group(0) @binding(1) var<storage, read> act: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> g: array<vec4f>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let H = U.H; if (gid.x >= H || gid.y >= H || gid.z >= U.C4) { return; }
  let o = ((gid.y*2u)*(H*2u) + gid.x*2u)*U.C4 + gid.z; let r = H*2u*U.C4;
  let a0 = act[U.preOff + o]; let a1 = act[U.preOff + o + U.C4]; let a2 = act[U.preOff + o + r]; let a3 = act[U.preOff + o + r + U.C4];
  let m = max(max(a0, a1), max(a2, a3)); let gp = g[U.gPoolOff + (gid.y*H + gid.x)*U.C4 + gid.z];
  let e0 = a0 == m; let e1 = (a1 == m) & !e0; let e2 = (a2 == m) & !e0 & !e1; let e3 = !(e0 | e1 | e2);
  let one = vec4f(1e-30);   // the routed-to activations are conv outputs: fold their ReLU mask in here
  g[U.gOutOff + o] = select(vec4f(0.0), gp, e0)*step(one, a0); g[U.gOutOff + o + U.C4] = select(vec4f(0.0), gp, e1)*step(one, a1);
  g[U.gOutOff + o + r] = select(vec4f(0.0), gp, e2)*step(one, a2); g[U.gOutOff + o + r + U.C4] = select(vec4f(0.0), gp, e3)*step(one, a3);
}`;

// backward through a conv: dL/din[y,x,ci] = sum_{tap,co} W[co][tap][ci] * g[y-dy, x-dx, co], with g already the
// gradient w.r.t. the conv's pre-ReLU output. Reads a transposed weight copy [ci/4][tap][co] so the inner loop over
// co is contiguous. If the input is itself a conv output, its ReLU mask is applied on write.
const convT = /* wgsl */`
struct BU { H:u32, Cin4:u32, Cout4:u32, gOutOff:u32, aInOff:u32, gInOff:u32, wtOff:u32, maskIn:u32 };
@group(0) @binding(0) var<uniform> U: BU;
@group(0) @binding(1) var<storage, read> w: array<vec4f>;
@group(0) @binding(2) var<storage, read> act: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> g: array<vec4f>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let H = i32(U.H); let x = i32(gid.x); let y = i32(gid.y); let ci = gid.z;
  if (x >= H || y >= H || ci >= U.Cin4) { return; }
  var acc = vec4f(0.0);
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let sy = y - dy; let sx = x - dx;
    if (sy < 0 || sy >= H || sx < 0 || sx >= H) { continue; }
    let sb = U.gOutOff + u32(sy*H + sx)*U.Cout4; let wb = U.wtOff + (ci*9u + u32((dy + 1)*3 + dx + 1))*U.Cout4*4u;
    for (var co4 = 0u; co4 < U.Cout4; co4++) {
      let gm = g[sb + co4];
      if (all(gm == vec4f(0.0))) { continue; }   // ReLU sparsity
      let k = wb + co4*4u;
      acc += w[k]*gm.x + w[k + 1u]*gm.y + w[k + 2u]*gm.z + w[k + 3u]*gm.w;
    }
  } }
  let o = u32(y*H + x)*U.Cin4 + ci;
  if (U.maskIn == 1u) { acc *= step(vec4f(1e-30), act[U.aInOff + o]); }
  g[U.gInOff + o] = acc;
}`;

// gradient w.r.t. the [0,1] RGB image (undo the input scaling)
const gout = /* wgsl */`
@group(0) @binding(0) var<storage, read> g: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> gext: array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= ${N * N}u) { return; }
  gext[gid.x] = vec4f(g[gid.x].rgb*2.0/vec3f(${SCALE.join(', ')}), 0.0);
}`;

// decode the float16 weight file
export function halfToFloat(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    out[i] = s * (e === 0 ? f * 2 ** -24 : e === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * 2 ** (e - 15));
  }
  return out;
}

export class Lpips3 {
  static N = N;
  // weights: Float32Array from weights/vgg3.bin; maxCrops: how many target crops to keep features for
  // half: store weights, activations and gradients as f16 (half.js); gradients are ~1e-8 here, hence the large scale
  constructor(dev, weights, maxCrops = 9, half = 0) {
    this.dev = dev; this.K = maxCrops; const hb = half ? 0.5 : 1; this.hb = hb;
    const GS = 262144, hs = (code, names) => half ? halfStore(code, names) : code;
    const sb = (n, extra = 0) => dev.createBuffer({ size: n * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | extra });
    const ub = (arr) => { const b = dev.createBuffer({ size: arr.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(b, 0, arr); return b; };
    // weight offsets (vec4 units)
    let o = 0; this.wOff = []; this.bOff = [];
    for (const [ci, co] of CONVS) { const ci4 = Math.ceil(ci / 4); this.wOff.push(o); o += co * 9 * ci4; this.bOff.push(o); o += co / 4; }
    this.lOff = [o, o + 16, o + 48]; o += 112;
    if (weights.length !== o * 4) throw new Error(`vgg3.bin: expected ${o * 4} floats, got ${weights.length}`);
    // transposed copy of each conv's weights for the backward pass: [ci/4][tap][co] as vec4 over the 4 input channels
    this.wtOff = []; let ot = o;
    for (const [ci, co] of CONVS) { this.wtOff.push(ot); ot += Math.ceil(ci / 4) * 9 * co; }
    const all = new Float32Array(ot * 4); all.set(weights);
    CONVS.forEach(([ci, co], i) => {
      const ci4 = Math.ceil(ci / 4);
      for (let c = 0; c < co; c++) for (let t = 0; t < 9; t++) for (let q = 0; q < ci4; q++) {
        const src = (this.wOff[i] + (c * 9 + t) * ci4 + q) * 4, dst = (this.wtOff[i] + (q * 9 + t) * co + c) * 4;
        all[dst] = weights[src]; all[dst + 1] = weights[src + 1]; all[dst + 2] = weights[src + 2]; all[dst + 3] = weights[src + 3];
      }
    });
    weights = all;
    // activation regions (vec4 units): a0 | c0 c1 | p1 | c2 c3 | p2 | c4 c5 c6
    const reg = {}; let a = 0; const add = (k, n) => { reg[k] = a; a += n; };
    add('a0', N * N); add('c0', N * N * 16); add('c1', N * N * 16); add('p1', N * N / 4 * 16); add('c2', N * N / 4 * 32); add('c3', N * N / 4 * 32);
    add('p2', N * N / 16 * 32); add('c4', N * N / 16 * 64); add('c5', N * N / 16 * 64); add('c6', N * N / 16 * 64);
    this.reg = reg;
    const tapN = [N * N * 16, N * N / 4 * 32, N * N / 16 * 64]; this.tapN = tapN; this.tfSize = tapN[0] + tapN[1] + tapN[2];
    const B = this.b = {
      w: sb(weights.length * hb), act: sb(a * 4 * hb), g: sb(a * 4 * hb), tf: sb(this.tfSize * 4 * maxCrops * hb), lossb: sb(N * N + N * N / 4 + N * N / 16),
      img: sb(N * N * 4), timg: sb(N * N * 4), gext: sb(N * N * 4),
    };
    dev.queue.writeBuffer(B.w, 0, half ? floatToHalf(weights) : weights);
    const mk = (code) => dev.createComputePipeline({ layout: 'auto', compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } });
    const P = this.p = { prep: mk(hs(prep, { act: 1 })), convF: mk(hs(convF, { w: 1, act: 1 })), pool: mk(hs(pool, { act: 1 })), tap: mk(hs(tap, { w: 1, act: 1, tf: 1, g: GS })),
      unpool: mk(hs(unpool, { act: 1, g: GS })), convT: mk(hs(convT, { w: 1, act: 1, g: GS })), gout: mk(hs(gout, { g: GS })) };
    const bg = (p, ...bufs) => dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bufs.map((x, i) => ({ binding: i, resource: { buffer: x } })) });
    const names = ['c0', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6'], ins = ['a0', 'c0', 'p1', 'c2', 'p2', 'c4', 'c5'];
    this.fwd = CONVS.map(([ci, co, H], i) => ({
      g: bg(P.convF, ub(new Uint32Array([H, Math.ceil(ci / 4), co / 4, reg[ins[i]], reg[names[i]], this.wOff[i], this.bOff[i], 0])), B.w, B.act),
      d: [H / 16, H / 16, co / 4],
    }));
    this.bwd = CONVS.map(([ci, co, H], i) => ({
      g: bg(P.convT, ub(new Uint32Array([H, Math.ceil(ci / 4), co / 4, reg[names[i]], reg[ins[i]], reg[ins[i]], this.wtOff[i], ins[i][0] === 'c' ? 1 : 0])), B.w, B.act, B.g),
      d: [H / 8, H / 8, Math.ceil(ci / 4)],
    }));
    this.pools = [[64, 16, 'c1', 'p1'], [32, 32, 'c3', 'p2']].map(([H, C4, i, out]) => ({
      f: bg(P.pool, ub(new Uint32Array([H, C4, reg[i], reg[out]])), B.act),
      b: bg(P.unpool, ub(new Uint32Array([H, C4, reg[i], reg[out], reg[i], 0, 0, 0])), B.act, B.g),
      d: [H / 8, H / 8, C4],
    }));
    this.prepPred = bg(P.prep, B.img, B.act); this.prepTgt = bg(P.prep, B.timg, B.act);
    this.goutG = bg(P.gout, B.g, B.gext);
    // taps: relu1_2 (c1), relu2_2 (c3), relu3_3 (c6); uniforms rewritten per call (target slot, weight)
    this.taps = [['c1', N * N, 16, 1, 0], ['c3', N * N / 4, 32, 1, N * N], ['c6', N * N / 16, 64, 0, N * N + N * N / 4]].map(([r, HW, C4, addF, lossOff], i) => {
      const u = dev.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      return { u, r, HW, C4, addF, lossOff, i, g: bg(P.tap, u, B.w, B.act, B.tf, B.g, B.lossb) };
    });
  }

  encodeForward(p, prepGroup) {
    const P = this.p, run = (pipe, grp, d) => { p.setPipeline(pipe); p.setBindGroup(0, grp); p.dispatchWorkgroups(...d); };
    run(P.prep, prepGroup, [N * N / 64]);
    run(P.convF, this.fwd[0].g, this.fwd[0].d); run(P.convF, this.fwd[1].g, this.fwd[1].d);
    run(P.pool, this.pools[0].f, this.pools[0].d);
    run(P.convF, this.fwd[2].g, this.fwd[2].d); run(P.convF, this.fwd[3].g, this.fwd[3].d);
    run(P.pool, this.pools[1].f, this.pools[1].d);
    for (let i = 4; i < 7; i++) run(P.convF, this.fwd[i].g, this.fwd[i].d);
  }

  // store the features of target crop `slot`; rgb: Float32Array [N*N*4], values in [0,1]
  setTarget(slot, rgb) {
    const d = this.dev, B = this.b, R = this.reg;
    d.queue.writeBuffer(B.timg, 0, rgb);
    const e = d.createCommandEncoder(), p = e.beginComputePass(); this.encodeForward(p, this.prepTgt); p.end();
    const vb = 16 * this.hb; let o = slot * this.tfSize * vb;   // bytes per vec4
    for (const [r, n] of [['c1', this.tapN[0]], ['c3', this.tapN[1]], ['c6', this.tapN[2]]]) { e.copyBufferToBuffer(B.act, R[r] * vb, B.tf, o, n * vb); o += n * vb; }
    d.queue.submit([e.finish()]);
  }

  // LPIPS(img, target slot) * weight: forward + backward. Reads b.img (rgb in [0,1]), writes b.gext = dL/d img.
  encode(p, slot, weight) {
    const P = this.p, R = this.reg, d = this.dev, run = (pipe, grp, dd) => { p.setPipeline(pipe); p.setBindGroup(0, grp); p.dispatchWorkgroups(...dd); };
    let to = slot * this.tfSize;
    for (const t of this.taps) {
      const a = new ArrayBuffer(48), u = new Uint32Array(a);
      u.set([t.HW, t.C4, R[t.r], to, this.lOff[t.i], R[t.r], t.addF, t.lossOff]); new Float32Array(a)[8] = weight / t.HW;
      d.queue.writeBuffer(t.u, 0, a); to += this.tapN[t.i];
    }
    const tapRun = (i) => run(P.tap, this.taps[i].g, [Math.ceil(this.taps[i].HW / 64)]);
    this.encodeForward(p, this.prepPred);
    tapRun(2);
    for (let i = 6; i >= 4; i--) run(P.convT, this.bwd[i].g, this.bwd[i].d);
    run(P.unpool, this.pools[1].b, this.pools[1].d); tapRun(1);
    run(P.convT, this.bwd[3].g, this.bwd[3].d); run(P.convT, this.bwd[2].g, this.bwd[2].d);
    run(P.unpool, this.pools[0].b, this.pools[0].d); tapRun(0);
    run(P.convT, this.bwd[1].g, this.bwd[1].d); run(P.convT, this.bwd[0].g, this.bwd[0].d);
    run(P.gout, this.goutG, [N * N / 64]);
  }
}
