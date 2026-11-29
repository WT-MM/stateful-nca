// In-browser trainer for the state-carried-position NCA renderer.
// Hand-written WebGPU forward + backward kernels (no autograd framework).
// Mirrors train/train.py line for line; selftest.html checks the gradients agree with PyTorch.
// The LPIPS term (lpips.js) is applied to one 128-px crop of one sample per iteration ("crop mode", Dims.mode == 3).
//
// Layouts (everything is vec4-packed so one load feeds four multiply-adds):
//   state   [slice][b][y][x][C/4 vec4]           C = 32, alpha = ch 3, position code = ch 30,31
//   theta   W1[fc][4C] b1[fc] W2[C][fc] | D0[hid][36] b D1[hid][hid] b D2 b D3[4][hid] b
//   act     per-row activations stored TRANSPOSED ([feature/4][row]) so the weight-gradient
//           reduction  dW[o,i] = sum_row g[row,o] a[row,i]  reads two contiguous streams.

import { Lpips3 } from './lpips.js';
import { halfStore } from './half.js';

const C = 32, C4 = 8, ZI4 = 9; // ZI4: decoder input = 4 coord feats + 30 state feats + 2 pad = 36

export function layout(fc, hid) {
  const L = {}; let o = 0;
  const add = (k, n) => { L[k] = o; o += n; };
  add('W1', fc * 4 * C); add('B1', fc); add('W2', C * fc); L.ncaEnd = o;
  add('D0', hid * 36); add('DB0', hid); add('D1', hid * hid); add('DB1', hid);
  add('D2', hid * hid); add('DB2', hid); add('D3', 4 * hid); add('DB3', 4);
  L.total = o; return L;
}

const prelude = (cfg, L) => /* wgsl */`
const FC = ${cfg.fc}u; const FC4 = ${cfg.fc / 4}u; const HID = ${cfg.hid}u; const HID4 = ${cfg.hid / 4}u;
const OMEGA = ${cfg.omega.toFixed(4)}; const PI = 3.14159265358979;
const O_W1 = ${L.W1 / 4}u; const O_B1 = ${L.B1 / 4}u; const O_W2 = ${L.W2 / 4}u;
const O_D0 = ${L.D0 / 4}u; const O_DB0 = ${L.DB0 / 4}u; const O_D1 = ${L.D1 / 4}u; const O_DB1 = ${L.DB1 / 4}u;
const O_D2 = ${L.D2 / 4}u; const O_DB2 = ${L.DB2 / 4}u; const O_D3 = ${L.D3 / 4}u; const O_DB3 = ${L.DB3 / 4}u;
struct Dims { B:u32, G:u32, seed:u32, n:u32, finalOff:u32, N:u32, Npx:u32, mode:u32,
              updProb:f32, s:f32, dy:f32, dx:f32, S:f32, kImg:f32, kShape:f32, kOver:f32,
              cropB:u32, p1:u32, p2:u32, p3:u32 };
struct StepU { src:u32, dst:u32, t:u32, lifeOff:u32, actOff:u32, p0:u32, p1:u32, p2:u32 };
fn wrapi(v:i32, n:i32) -> i32 { return ((v % n) + n) % n; }
fn pcg(vin:u32) -> u32 { let s = vin*747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s)*277803737u; return (w >> 22u) ^ w; }
fn cellOf(b:u32, y:i32, x:i32, G:i32) -> u32 { return (b*u32(G) + u32(wrapi(y,G)))*u32(G) + u32(wrapi(x,G)); }
// bilinear tap for one axis: remainder(q,n)-0.5 -> (i0, i1, w)   (train.py sample)
fn tap(q:f32, n:i32) -> vec3f {
  let nf = f32(n); let pos = q - floor(q/nf)*nf - 0.5; let f = floor(pos);
  let i0 = wrapi(i32(f), n); return vec3f(f32(i0), f32((i0 + 1) % n), pos - f);
}
`;

// ---- NCA step, forward. One cell's network is ~20k multiply-adds; done in a single GPU thread that is a long
// serial chain, and every step then costs that chain's latency however few cells there are. So the work is split
// into short threads: perception per cell, then one thread per (cell, 4 hidden units), then one per
// (cell, 4 output channels). Perception p and hidden h are written transposed into this step's slot of actT,
// which is also exactly what the backward pass and the weight-gradient reduction read.
const maskFn = /* wgsl */`
fn updMask(cell:u32) -> f32 {
  if (D.updProb >= 1.0) { return 1.0; }
  let r = f32(pcg(pcg(cell + D.seed*7919u) + SU.t*104729u) >> 8u) / 16777216.0;
  return select(0.0, 1.0, r < D.updProb);
}`;

const percK = (pre) => pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<uniform> SU: StepU;
@group(0) @binding(2) var<storage, read> hist: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> actT: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> preb: array<f32>;
${maskFn}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let G = i32(D.G); let b = gid.z; let y = i32(gid.y); let x = i32(gid.x);
  if (y >= G || x >= G) { return; }
  let cell = cellOf(b, y, x, G);
  var am = -1e9;   // alive before the step: 3x3 max-pool of alpha, zero padded (no wrap), as in train.py
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let yy = y + dy; let xx = x + dx;
    if (yy < 0 || yy >= G || xx < 0 || xx >= G) { continue; }
    am = max(am, hist[SU.src + cellOf(b, yy, xx, G)*8u].w);
  } }
  let on = am > 0.1 && updMask(cell) > 0.0;
  preb[cell] = select(0.0, 1.0, on);
  if (!on) { return; }   // dead / not firing: the state passes through, nothing else is computed for it
  var id: array<vec4f, 8>; var sx: array<vec4f, 8>; var sy: array<vec4f, 8>; var lp: array<vec4f, 8>;
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let base = SU.src + cellOf(b, y + dy, x + dx, G)*8u;
    let wx = f32(dx)*f32(2 - abs(dy)); let wy = f32(dy)*f32(2 - abs(dx));
    let ring = abs(dx) + abs(dy);
    let wl = select(select(1.0, 2.0, ring == 1), -12.0, ring == 0);
    for (var c = 0u; c < 8u; c++) {
      let v = hist[base + c];
      if (ring == 0) { id[c] = v; }
      sx[c] += wx*v; sy[c] += wy*v; lp[c] += wl*v;
    }
  } }
  let o = SU.actOff + cell; let N = D.N;
  for (var c = 0u; c < 8u; c++) {
    actT[o + (c*4u)*N]      = vec4f(id[c].x, sx[c].x, sy[c].x, lp[c].x);
    actT[o + (c*4u + 1u)*N] = vec4f(id[c].y, sx[c].y, sy[c].y, lp[c].y);
    actT[o + (c*4u + 2u)*N] = vec4f(id[c].z, sx[c].z, sy[c].z, lp[c].z);
    actT[o + (c*4u + 3u)*N] = vec4f(id[c].w, sx[c].w, sy[c].w, lp[c].w);
  }
}`;

// one thread = 4 hidden units of TX neighbouring cells (along x): the 128 weight loads are shared by the tile
const hidK = (pre, TX) => { const ks = [...Array(TX).keys()], each = (fn) => ks.map(fn).join(' '); return pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<uniform> SU: StepU;
@group(0) @binding(2) var<storage, read> theta: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> actT: array<vec4f>;
@group(0) @binding(4) var<storage, read> preb: array<f32>;
@compute @workgroup_size(${8 / TX}, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let G = i32(D.G); let y = i32(gid.y); let x = i32(gid.x)*${TX};
  if (y >= G || x >= G) { return; }
  let cell = cellOf(gid.z / FC4, y, x, G); let j4 = gid.z % FC4;   // G is a multiple of TX, so the tile is contiguous
  ${each((k) => `let on${k} = preb[cell + ${k}u] != 0.0;`)}
  if (!(${ks.map((k) => `on${k}`).join(' || ')})) { return; }
  let o = SU.actOff + cell; let N = D.N; let row = O_W1 + j4*128u; let bias = theta[O_B1 + j4];
  ${each((k) => `var acc${k} = bias;`)}
  for (var i = 0u; i < 32u; i++) {
    let w0 = theta[row + i]; let w1 = theta[row + 32u + i]; let w2 = theta[row + 64u + i]; let w3 = theta[row + 96u + i];
    ${each((k) => `let a${k} = actT[o + i*N + ${k}u]; acc${k} += vec4f(dot(w0, a${k}), dot(w1, a${k}), dot(w2, a${k}), dot(w3, a${k}));`)}
  }
  ${each((k) => `if (on${k}) { actT[o + (32u + j4)*N + ${k}u] = max(acc${k}, vec4f(0.0)); }`)}
}`; };

// one thread = 4 output channels of TX neighbouring cells: y = x + W2 h
const outK = (pre, TX) => { const ks = [...Array(TX).keys()], each = (fn) => ks.map(fn).join(' '); return pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<uniform> SU: StepU;
@group(0) @binding(2) var<storage, read> theta: array<vec4f>;
@group(0) @binding(3) var<storage, read> hist: array<vec4f>;
@group(0) @binding(4) var<storage, read> actT: array<vec4f>;
@group(0) @binding(5) var<storage, read> preb: array<f32>;
@group(0) @binding(6) var<storage, read_write> ytmp: array<vec4f>;
@compute @workgroup_size(${8 / TX}, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let G = i32(D.G); let y = i32(gid.y); let x = i32(gid.x)*${TX};
  if (y >= G || x >= G) { return; }
  let cell = cellOf(gid.z / 8u, y, x, G); let c4 = gid.z % 8u;
  ${each((k) => `let on${k} = preb[cell + ${k}u] != 0.0; var v${k} = vec4f(0.0);`)}
  if (${ks.map((k) => `on${k}`).join(' || ')}) {
    let o = SU.actOff + 32u*D.N + cell; let N = D.N; let row = O_W2 + c4*4u*FC4;
    for (var j = 0u; j < FC4; j++) {
      let w0 = theta[row + j]; let w1 = theta[row + FC4 + j]; let w2 = theta[row + 2u*FC4 + j]; let w3 = theta[row + 3u*FC4 + j];
      ${each((k) => `let h${k} = actT[o + j*N + ${k}u]; v${k} += vec4f(dot(w0, h${k}), dot(w1, h${k}), dot(w2, h${k}), dot(w3, h${k}));`)}
    }
  }
  ${each((k) => `{ let i = (cell + ${k}u)*8u + c4; ytmp[i] = hist[SU.src + i] + select(vec4f(0.0), v${k}, on${k}); }`)}
}`; };

const stepB = (pre) => pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<uniform> SU: StepU;
@group(0) @binding(2) var<storage, read_write> hist: array<vec4f>;
@group(0) @binding(3) var<storage, read> ytmp: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> life: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let G = i32(D.G); let b = gid.z; let y = i32(gid.y); let x = i32(gid.x);
  if (y >= G || x >= G) { return; }
  let cell = cellOf(b, y, x, G);
  var a0 = -1e9; var a1 = -1e9;
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    let yy = y + dy; let xx = x + dx;
    if (yy < 0 || yy >= G || xx < 0 || xx >= G) { continue; }
    let n = cellOf(b, yy, xx, G)*8u;
    a0 = max(a0, hist[SU.src + n].w); a1 = max(a1, ytmp[n].w);
  } }
  let lf = select(0.0, 1.0, a0 > 0.1 && a1 > 0.1);
  life[SU.lifeOff + cell] = lf;
  for (var c = 0u; c < 8u; c++) { hist[SU.dst + cell*8u + c] = ytmp[cell*8u + c]*lf; }
}`;

// erase a disc of one sample's state (damage training: the rule must regrow it)
const damageK = /* wgsl */`
struct DU { off:u32, G:u32, p0:u32, p1:u32, cy:f32, cx:f32, r:f32, p2:f32 };
@group(0) @binding(0) var<uniform> U: DU;
@group(0) @binding(1) var<storage, read_write> hist: array<vec4f>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= U.G || gid.y >= U.G) { return; }
  let d = vec2f(f32(gid.y) + 0.5 - U.cy, f32(gid.x) + 0.5 - U.cx);
  if (dot(d, d) >= U.r*U.r) { return; }
  for (var c = 0u; c < 8u; c++) { hist[U.off + (gid.y*U.G + gid.x)*8u + c] = vec4f(0.0); }
}`;

// ---- NCA step, backward, split the same way.
// bgh: one thread = 4 hidden units of one cell: gh = (W2^T gd) * [h > 0]. Also stashes the gd rows (thread j4 == 0).
const bghK = (pre, O) => pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<uniform> SU: StepU;
@group(0) @binding(2) var<storage, read> theta: array<vec4f>;
@group(0) @binding(3) var<storage, read> actT: array<vec4f>;
@group(0) @binding(4) var<storage, read> gA: array<vec4f>;
@group(0) @binding(5) var<storage, read> life: array<f32>;
@group(0) @binding(6) var<storage, read_write> act: array<vec4f>;
${maskFn}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let G = i32(D.G); let y = i32(gid.y); let x = i32(gid.x);
  if (y >= G || x >= G) { return; }
  let cell = cellOf(gid.z / FC4, y, x, G); let j4 = gid.z % FC4; let N = D.N;
  let dead = life[SU.lifeOff + cell] == 0.0 || updMask(cell) == 0.0;
  if (j4 == 0u) { for (var c = 0u; c < 8u; c++) { act[${O.GD}u + c*N + cell] = select(gA[cell*8u + c], vec4f(0.0), dead); } }
  if (dead) { act[${O.GH}u + j4*N + cell] = vec4f(0.0); return; }
  var gh = vec4f(0.0);
  for (var c4 = 0u; c4 < 8u; c4++) {
    let gd = gA[cell*8u + c4]; let row = O_W2 + c4*4u*FC4 + j4;
    gh += theta[row]*gd.x + theta[row + FC4]*gd.y + theta[row + 2u*FC4]*gd.z + theta[row + 3u*FC4]*gd.w;
  }
  act[${O.GH}u + j4*N + cell] = gh*step(vec4f(1e-30), actT[SU.actOff + (32u + j4)*N + cell]);
}`;

// bgp: one thread = one perception vec4 of TX neighbouring cells: gp = W1^T gh
const bgpK = (pre, O, TX) => { const ks = [...Array(TX).keys()], each = (fn) => ks.map(fn).join(' '); return pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<storage, read> theta: array<vec4f>;
@group(0) @binding(2) var<storage, read> act: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> gp: array<vec4f>;
@compute @workgroup_size(${8 / TX}, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let G = i32(D.G); let y = i32(gid.y); let x = i32(gid.x)*${TX};
  if (y >= G || x >= G) { return; }
  let cell = cellOf(gid.z / 32u, y, x, G); let i = gid.z % 32u; let N = D.N;
  ${each((k) => `var acc${k} = vec4f(0.0);`)}
  for (var j4 = 0u; j4 < FC4; j4++) {
    ${each((k) => `let g${k} = act[${O.GH}u + j4*N + cell + ${k}u];`)}
    if (${ks.map((k) => `all(g${k} == vec4f(0.0))`).join(' && ')}) { continue; }   // dead cells or inactive ReLUs
    let row = O_W1 + j4*128u + i; let w0 = theta[row]; let w1 = theta[row + 32u]; let w2 = theta[row + 64u]; let w3 = theta[row + 96u];
    ${each((k) => `acc${k} += w0*g${k}.x + w1*g${k}.y + w2*g${k}.z + w3*g${k}.w;`)}
  }
  ${each((k) => `gp[(cell + ${k}u)*32u + i] = acc${k};`)}
}`; };

// backward B: dL/dx = dL/dx' * life  +  perception^T(gp)   (in place on gA: only the own cell is read)
const bwdB = (pre) => pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<uniform> SU: StepU;
@group(0) @binding(2) var<storage, read> gp: array<vec4f>;
@group(0) @binding(3) var<storage, read> life: array<f32>;
@group(0) @binding(4) var<storage, read_write> gA: array<vec4f>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let G = i32(D.G); let b = gid.z; let y = i32(gid.y); let x = i32(gid.x);
  if (y >= G || x >= G) { return; }
  let cell = cellOf(b, y, x, G); let lf = life[SU.lifeOff + cell];
  var acc: array<vec4f, 8>;
  for (var c = 0u; c < 8u; c++) { acc[c] = gA[cell*8u + c]*lf; }
  for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
    // forward p(r) = sum_o F[o] x(r+o)  =>  dL/dx(r) = sum_o F[o] gp(r-o)
    let nb = cellOf(b, y - dy, x - dx, G)*32u;
    let ring = abs(dx) + abs(dy);
    let f = vec4f(select(0.0, 1.0, ring == 0), f32(dx)*f32(2 - abs(dy)), f32(dy)*f32(2 - abs(dx)),
                  select(select(1.0, 2.0, ring == 1), -12.0, ring == 0));
    for (var c = 0u; c < 8u; c++) {
      acc[c] += vec4f(dot(gp[nb + c*4u], f), dot(gp[nb + c*4u + 1u], f), dot(gp[nb + c*4u + 2u], f), dot(gp[nb + c*4u + 3u], f));
    }
  } }
  for (var c = 0u; c < 8u; c++) { gA[cell*8u + c] = acc[c]; }
}`;

// weight-gradient reduction: one invocation = a 4x4 block of dW over one chunk of rows, streaming two
// contiguous rows. Rows are split into K chunks (gid.z) purely for GPU occupancy: a 64x64 layer is only
// 256 blocks, far too few threads. Each (block, chunk) owns its slot in \`part\`, so += is race-free and
// the partials accumulate across all NCA steps; \`reduceK\` folds them into grad once per iteration.
const wgrad = (skip) => /* wgsl */`
struct WU { N:u32, offG:u32, offA:u32, nO4:u32, nI4:u32, offW:u32, offB:u32, K:u32, total:u32, p0:u32, p1:u32, p2:u32 };
@group(0) @binding(0) var<uniform> W: WU;
@group(0) @binding(1) var<storage, read> actG: array<vec4f>;
@group(0) @binding(2) var<storage, read> actA: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> part: array<f32>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i4 = gid.x; let o4 = gid.y;
  if (i4 >= W.nI4 || o4 >= W.nO4 || gid.z >= W.K) { return; }
  var a0 = vec4f(0.0); var a1 = vec4f(0.0); var a2 = vec4f(0.0); var a3 = vec4f(0.0); var bs = vec4f(0.0);
  let gb = W.offG + o4*W.N; let ab = W.offA + i4*W.N;
  let per = (W.N + W.K - 1u)/W.K; let hi = min(W.N, (gid.z + 1u)*per);
  for (var n = gid.z*per; n < hi; n++) {
    let g = actG[gb + n];
    ${skip ? 'if (all(g == vec4f(0.0))) { continue; }' : ''}   // dead cell or pixel (or four inactive units): nothing to add, skip the load
    let a = actA[ab + n];
    a0 += g.x*a; a1 += g.y*a; a2 += g.z*a; a3 += g.w*a; bs += g;
  }
  let I = W.nI4*4u; let base = gid.z*W.total + W.offW + o4*4u*I + i4*4u;
  for (var k = 0u; k < 4u; k++) {
    part[base + k] += a0[k]; part[base + I + k] += a1[k]; part[base + 2u*I + k] += a2[k]; part[base + 3u*I + k] += a3[k];
  }
  if (i4 == 0u && W.offB != 0xffffffffu) { for (var k = 0u; k < 4u; k++) { part[gid.z*W.total + W.offB + o4*4u + k] += bs[k]; } }
}`;

const reduceK = (K) => /* wgsl */`
@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read_write> grad: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let total = arrayLength(&grad); if (gid.x >= total) { return; }
  var s = 0.0; for (var k = 0u; k < ${K}u; k++) { s += part[k*total + gid.x]; }
  grad[gid.x] = s;
}`;

// decoder helpers shared by the training kernel and the display kernel
const decFwd = /* wgsl */`
fn sampleState(b:u32, ty:vec3f, tx:vec3f, c:u32) -> vec4f {
  let G = i32(D.G); let o = D.finalOff;
  let r0 = (b*u32(G) + u32(ty.x))*u32(G); let r1 = (b*u32(G) + u32(ty.y))*u32(G);
  let top = mix(st[o + (r0 + u32(tx.x))*8u + c], st[o + (r0 + u32(tx.y))*8u + c], tx.z);
  let bot = mix(st[o + (r1 + u32(tx.x))*8u + c], st[o + (r1 + u32(tx.y))*8u + c], tx.z);
  return mix(top, bot, ty.z);
}
`;

// ---- Decoder forward + loss + backward, split into short threads as the NCA step is (fused into one kernel it was a
// serial chain of ~21k multiply-adds per pixel; splitting took the phase from 1.23 to 0.84 ms). decA samples the state and writes the input rows z; decL is one thread per
// (pixel, 4 units) of a sine layer; decO is the output layer, the loss and g3; decBk back-propagates one layer per
// (pixel, 4 units); decBz produces the sampled-state gradient. Everything lives in the rows the weight-gradient
// reduction reads anyway; a layer's G row holds omega*cos(.) until its backward thread turns it into the gradient.
// A dead pixel has z[0] == 0 (alive ones hold sin/cos of the position code), which is what later passes test.
const decOffs = (TX = 1) => /* wgsl */`
  let n = i32(D.n); let py = i32(gid.y); let px = i32(gid.x)*${TX};
  if (py >= n || px >= n) { return; }
  let Np = D.Npx; let OA1 = 9u*Np; let OA2 = (9u + HID4)*Np; let OA3 = (9u + 2u*HID4)*Np;
  let OG1 = (9u + 3u*HID4)*Np; let OG2 = (9u + 4u*HID4)*Np; let OG3 = (9u + 5u*HID4)*Np; let OGO = (9u + 6u*HID4)*Np;`;
const decQ = /* wgsl */`
fn qy(py:i32) -> f32 { return (f32(py) + 0.5)/D.s + D.dy; }
fn qx(px:i32) -> f32 { return (f32(px) + 0.5)/D.s + D.dx; }
fn tgtAt(py:i32, px:i32) -> vec4f {   // point-sample the full-resolution image at the pixel's query
  let nt = i32(f32(D.G)*D.S); let uy = tap(qy(py)*D.S, nt); let ux = tap(qx(px)*D.S, nt);
  return mix(mix(tgt[u32(uy.x)*u32(nt) + u32(ux.x)], tgt[u32(uy.x)*u32(nt) + u32(ux.y)], ux.z),
             mix(tgt[u32(uy.y)*u32(nt) + u32(ux.x)], tgt[u32(uy.y)*u32(nt) + u32(ux.y)], ux.z), uy.z);
}`;

const decA = (pre) => pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<storage, read> st: array<vec4f>;
@group(0) @binding(2) var<storage, read> tgt: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> gfeat: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> act: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> lossb: array<f32>;
${decFwd}${decQ}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  ${decOffs()}
  let G = i32(D.G); let b = gid.z; let pix = (b*u32(n) + u32(py))*u32(n) + u32(px);
  let ty = tap(qy(py), G); let tx = tap(qx(px), G);
  var f: array<vec4f, 8>;
  for (var c = 0u; c < 8u; c++) { f[c] = sampleState(b, ty, tx, c); }
  var am = -1e9;   // living mask: 3x3 max-pool of sampled alpha on the render lattice (zero padded; a crop is interior)
  for (var a = -1; a <= 1; a++) { for (var e = -1; e <= 1; e++) {
    let yy = py + a; let xx = px + e;
    if (D.mode != 3u && (yy < 0 || yy >= n || xx < 0 || xx >= n)) { continue; }
    am = max(am, sampleState(b, tap(qy(yy), G), tap(qx(xx), G), 0u).w);
  } }
  let tq = tgtAt(py, px);
  let al = tq.w - 2.0*f[0].w; let gal = -2.0*(2.0*al + sign(al))*D.kShape; let shape = (al*al + abs(al))*D.kShape;
  if (am <= 0.1) {   // dead pixel: output is gated to 0, so only the alpha shape loss has a gradient
    if (D.mode != 3u) { lossb[pix] = (dot(tq, tq) + dot(abs(tq), vec4f(1.0)))*D.kImg + shape; }
    for (var c = 0u; c < 8u; c++) { gfeat[pix*8u + c] = select(vec4f(0.0), vec4f(0.0, 0.0, 0.0, gal), c == 0u); }
    for (var i = 0u; i < HID4; i++) { act[OG1 + i*Np + pix] = vec4f(0.0); act[OG2 + i*Np + pix] = vec4f(0.0); act[OG3 + i*Np + pix] = vec4f(0.0); }
    act[OGO + pix] = vec4f(0.0); act[pix] = vec4f(0.0);
    return;
  }
  if (D.mode != 3u) { lossb[pix] = shape; }   // decO adds the image term
  let th = tanh(f[7].zw);
  act[pix] = vec4f(sin(th*PI), cos(th*PI));   // decoder input: [sin(pi uv), cos(pi uv), feats 0..29, 0, 0]
  for (var c = 0u; c < 7u; c++) { act[(c + 1u)*Np + pix] = f[c]; }
  act[8u*Np + pix] = vec4f(f[7].xy, 0.0, 0.0);
  gfeat[pix*8u] = vec4f(0.0, 0.0, 0.0, gal); gfeat[pix*8u + 7u] = vec4f(0.0, 0.0, th);   // scratch for decBz
}`;

// sine layer l (1..3): one thread = 4 units of TX neighbouring pixels (shared weight loads; the lattice width is even)
const decL = (pre, l, TX) => { const ks = [...Array(TX).keys()], each = (fn) => ks.map(fn).join(' '); return pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<storage, read> theta: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> act: array<vec4f>;
@compute @workgroup_size(${8 / TX}, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  ${decOffs(TX)}
  let pix = ((gid.z / HID4)*u32(n) + u32(py))*u32(n) + u32(px); let o4 = gid.z % HID4;
  ${each((k) => `let on${k} = any(act[pix + ${k}u] != vec4f(0.0));`)}
  if (!(${ks.map((k) => `on${k}`).join(' || ')})) { return; }
  const NI = ${l === 1 ? '9u' : 'HID4'};
  let row = ${['O_D0', 'O_D1', 'O_D2'][l - 1]} + o4*4u*NI; let src = ${['0u', 'OA1', 'OA2'][l - 1]} + pix;
  let bias = theta[${['O_DB0', 'O_DB1', 'O_DB2'][l - 1]} + o4]; ${each((k) => `var acc${k} = bias;`)}
  for (var i = 0u; i < NI; i++) {
    let w0 = theta[row + i]; let w1 = theta[row + NI + i]; let w2 = theta[row + 2u*NI + i]; let w3 = theta[row + 3u*NI + i];
    ${each((k) => `let a${k} = act[src + i*Np + ${k}u]; acc${k} += vec4f(dot(w0, a${k}), dot(w1, a${k}), dot(w2, a${k}), dot(w3, a${k}));`)}
  }
  ${each((k) => `if (on${k}) { act[OA${l} + o4*Np + pix + ${k}u] = sin(OMEGA*acc${k}); act[OG${l} + o4*Np + pix + ${k}u] = OMEGA*cos(OMEGA*acc${k}); }`)}
}`; };

const decO = (pre) => pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<storage, read> theta: array<vec4f>;
@group(0) @binding(2) var<storage, read> tgt: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> act: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> lossb: array<f32>;
@group(0) @binding(5) var<storage, read> gext: array<vec4f>;   // crop mode: dL/d(composited rgb) from LPIPS
${decQ}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  ${decOffs()}
  let pix = (gid.z*u32(n) + u32(py))*u32(n) + u32(px);
  if (all(act[pix] == vec4f(0.0))) { return; }
  var out = theta[O_DB3];
  for (var i = 0u; i < HID4; i++) {
    let a = act[OA3 + i*Np + pix];
    out += vec4f(dot(theta[O_D3 + i], a), dot(theta[O_D3 + HID4 + i], a), dot(theta[O_D3 + 2u*HID4 + i], a), dot(theta[O_D3 + 3u*HID4 + i], a));
  }
  let d = out - tgtAt(py, px);
  var go = (2.0*d + sign(d))*D.kImg;
  if (D.mode == 3u) {   // composite = rgb + (1 - a): the LPIPS gradient on rgb reaches alpha with a minus sign
    let ge = gext[pix].rgb; go += vec4f(ge, -(ge.x + ge.y + ge.z));
  } else {
    lossb[pix] += (dot(d, d) + dot(abs(d), vec4f(1.0)))*D.kImg;
  }
  act[OGO + pix] = go;
  for (var i = 0u; i < HID4; i++) {
    let g = theta[O_D3 + i]*go.x + theta[O_D3 + HID4 + i]*go.y + theta[O_D3 + 2u*HID4 + i]*go.z + theta[O_D3 + 3u*HID4 + i]*go.w;
    act[OG3 + i*Np + pix] *= g;
  }
}`;

// g_l = (W_{l+1}^T g_{l+1}) * omega cos(.)  for l = 2, 1: one thread = 4 units of TX neighbouring pixels
const decBk = (pre, l, TX) => { const ks = [...Array(TX).keys()], each = (fn) => ks.map(fn).join(' '); return pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<storage, read> theta: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> act: array<vec4f>;
@compute @workgroup_size(${8 / TX}, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  ${decOffs(TX)}
  let pix = ((gid.z / HID4)*u32(n) + u32(py))*u32(n) + u32(px); let i4 = gid.z % HID4;
  ${each((k) => `let on${k} = any(act[pix + ${k}u] != vec4f(0.0)); var g${k} = vec4f(0.0);`)}
  if (!(${ks.map((k) => `on${k}`).join(' || ')})) { return; }
  for (var o4 = 0u; o4 < HID4; o4++) {
    let row = ${['', 'O_D1', 'O_D2'][l]} + o4*4u*HID4 + i4; let w0 = theta[row]; let w1 = theta[row + HID4]; let w2 = theta[row + 2u*HID4]; let w3 = theta[row + 3u*HID4];
    ${each((k) => `let u${k} = act[OG${l + 1} + o4*Np + pix + ${k}u]; g${k} += w0*u${k}.x + w1*u${k}.y + w2*u${k}.z + w3*u${k}.w;`)}
  }
  ${each((k) => `if (on${k}) { act[OG${l} + i4*Np + pix + ${k}u] *= g${k}; }`)}
}`; };

// input gradient -> sampled-state gradient: one thread = one state vec4 of one pixel
const decBz = (pre) => pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<storage, read> theta: array<vec4f>;
@group(0) @binding(2) var<storage, read> act: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> gfeat: array<vec4f>;
fn gz(i:u32, g1:u32, Np:u32) -> vec4f {
  var g = vec4f(0.0);
  for (var o4 = 0u; o4 < HID4; o4++) {
    let gu = act[g1 + o4*Np]; let row = O_D0 + o4*36u + i;
    g += theta[row]*gu.x + theta[row + 9u]*gu.y + theta[row + 18u]*gu.z + theta[row + 27u]*gu.w;
  }
  return g;
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  ${decOffs()}
  let pix = ((gid.z / 8u)*u32(n) + u32(py))*u32(n) + u32(px); let c = gid.z % 8u;
  if (all(act[pix] == vec4f(0.0))) { return; }
  if (c < 7u) {
    let gal = select(0.0, gfeat[pix*8u].w, c == 0u);
    gfeat[pix*8u + c] = gz(c + 1u, OG1 + pix, Np) + vec4f(0.0, 0.0, 0.0, gal);
  } else {
    let g0 = gz(0u, OG1 + pix, Np); let g8 = gz(8u, OG1 + pix, Np);
    let th = gfeat[pix*8u + 7u].zw; let su = sin(th*PI); let cu = cos(th*PI);
    gfeat[pix*8u + 7u] = vec4f(g8.xy, (g0.xy*cu - g0.zw*su)*PI*(1.0 - th*th));
  }
}`;

// transpose of the bilinear sample (gather form, no atomics) + overflow-loss gradient -> dL/dx_T
const scatter = (pre) => pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<storage, read> st: array<vec4f>;
@group(0) @binding(2) var<storage, read> gfeat: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> gA: array<vec4f>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let G = i32(D.G); let b = gid.z; let cy = i32(gid.y); let cx = i32(gid.x);
  if (cy >= G || cx >= G) { return; }
  let n = i32(D.n); let cell = cellOf(b, cy, cx, G);
  let crop = D.mode == 3u;   // crop mode: one sample, a window of the lattice (no wrap), accumulate into gA
  if (crop && b != D.cropB) { return; }
  var acc: array<vec4f, 8>;
  let cnt = i32(ceil(2.0*D.s)) + 3;
  let ylo = i32(ceil((f32(cy) - 0.5 - D.dy)*D.s - 0.5)) - 1;
  let xlo = i32(ceil((f32(cx) - 0.5 - D.dx)*D.s - 0.5)) - 1;
  for (var a = 0; a < cnt; a++) {
    if (crop && (ylo + a < 0 || ylo + a >= n)) { continue; }
    let py = wrapi(ylo + a, n); let ty = tap((f32(py) + 0.5)/D.s + D.dy, G);
    let wy = select(0.0, 1.0 - ty.z, i32(ty.x) == cy) + select(0.0, ty.z, i32(ty.y) == cy);
    if (wy == 0.0) { continue; }
    for (var e = 0; e < cnt; e++) {
      if (crop && (xlo + e < 0 || xlo + e >= n)) { continue; }
      let px = wrapi(xlo + e, n); let tx = tap((f32(px) + 0.5)/D.s + D.dx, G);
      let w = wy*(select(0.0, 1.0 - tx.z, i32(tx.x) == cx) + select(0.0, tx.z, i32(tx.y) == cx));
      if (w == 0.0) { continue; }
      let pix = ((select(b, 0u, crop)*u32(n) + u32(py))*u32(n) + u32(px))*8u;
      for (var c = 0u; c < 8u; c++) { acc[c] += w*gfeat[pix + c]; }
    }
  }
  for (var c = 0u; c < 8u; c++) {
    if (crop) { gA[cell*8u + c] += acc[c]; continue; }
    let x = st[D.finalOff + cell*8u + c];
    gA[cell*8u + c] = acc[c] + D.kOver*sign(x)*step(vec4f(1.0), abs(x));
  }
}`;

// squared gradient norm of each NCA tensor, as 64 partial sums per tensor (one short thread each); adam adds them up
const normSq = /* wgsl */`
struct AU { lrNca:f32, lrDec:f32, b1:f32, b2:f32, eps:f32, bc1:f32, bc2:f32, gradNorm:f32, w1End:u32, b1End:u32, ncaEnd:u32, total:u32, ema:f32, p0:f32, p1:f32, p2:f32 };
@group(0) @binding(0) var<uniform> A: AU;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> norms: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let seg = gid.x / 64u; let k = gid.x % 64u; if (seg >= 3u) { return; }
  let lo = select(select(A.b1End, A.w1End, seg == 1u), 0u, seg == 0u);
  let hi = select(select(A.ncaEnd, A.b1End, seg == 1u), A.w1End, seg == 0u);
  let per = (hi - lo + 63u)/64u; let a = lo + k*per; let b = min(hi, a + per);
  var s = 0.0; for (var i = a; i < b; i++) { s += grad[i]*grad[i]; }
  norms[gid.x] = s;
}`;

const normFold = /* wgsl */`
@group(0) @binding(0) var<storage, read> norms: array<f32>;
@group(0) @binding(1) var<storage, read_write> nrm: array<f32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  var s = 0.0; for (var k = 0u; k < 64u; k++) { s += norms[gid.x*64u + k]; }
  nrm[gid.x] = sqrt(s);
}`;

const adam = /* wgsl */`
struct AU { lrNca:f32, lrDec:f32, b1:f32, b2:f32, eps:f32, bc1:f32, bc2:f32, gradNorm:f32, w1End:u32, b1End:u32, ncaEnd:u32, total:u32, ema:f32, muon:f32, p1:f32, p2:f32 };
struct MU { m: array<vec4u, 6>, s: array<vec4f, 6> };
@group(0) @binding(0) var<uniform> A: AU;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read> nrm: array<f32>;   // per-tensor gradient norms (normFold)
@group(0) @binding(3) var<storage, read_write> theta: array<f32>;
@group(0) @binding(4) var<storage, read_write> mv: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> ema: array<f32>;
@group(0) @binding(6) var<uniform> U: MU;
@group(0) @binding(7) var<storage, read> X: array<f32>;     // orthogonalised updates of the weight matrices (Muon)
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; if (i >= A.total) { return; }
  var g = grad[i]; var lr = A.lrDec;
  if (i < A.ncaEnd) {
    lr = A.lrNca;
    if (A.gradNorm > 0.0) { g /= nrm[select(select(2u, 1u, i < A.b1End), 0u, i < A.w1End)] + 1e-8; }
  }
  var th = theta[i];
  var mi = 6u; for (var k = 0u; k < 6u; k++) { if (i >= U.m[k].x && i < U.m[k].x + U.m[k].y*U.m[k].z) { mi = k; } }
  if (A.muon > 0.0 && mi < 6u) {   // weight matrix: Muon step (momentum was updated by muMom); biases stay on Adam
    th -= lr*A.muon*U.s[mi].x*X[i];
    theta[i] = th;
  } else if (lr != 0.0) {
    let m = A.b1*mv[i].x + (1.0 - A.b1)*g; let v = A.b2*mv[i].y + (1.0 - A.b2)*g*g;
    mv[i] = vec2f(m, v);
    th -= lr*(m/A.bc1)/(sqrt(v/A.bc2) + A.eps);
    theta[i] = th;
  }
  ema[i] = mix(th, ema[i], A.ema);   // Polyak average of the weights; swapped in at the end of training
}`;

// ---- Muon (Jordan et al. 2024) for the six weight matrices: momentum, then the update is replaced by the nearest
// semi-orthogonal matrix, found by five Newton-Schulz iterations X <- aX + (bA + cA^2)X with A = XX^T (on the smaller
// side). About +1 dB at equal iterations against Adam in the PyTorch reference (train.py --muon 3).
// MU.m[k] = (offset in theta, rows, cols, 0), MU.s[k].x = step multiplier sqrt(max(1, rows/cols)). MD = largest dimension.
const muHead = (MD) => /* wgsl */`
struct MU { m: array<vec4u, 6>, s: array<vec4f, 6> };
const MD = ${MD}u;
@group(0) @binding(0) var<uniform> U: MU;`;
// one thread per (matrix, row): m <- beta m + (1-beta) g, X <- (1-beta) g + beta m (Nesterov), row sum of squares
const muMom = (MD) => muHead(MD) + /* wgsl */`
struct AU { lrNca:f32, lrDec:f32, b1:f32, b2:f32, eps:f32, bc1:f32, bc2:f32, gradNorm:f32, w1End:u32, b1End:u32, ncaEnd:u32, total:u32, ema:f32, muon:f32, p1:f32, p2:f32 };
@group(0) @binding(1) var<uniform> A: AU;
@group(0) @binding(2) var<storage, read> grad: array<f32>;
@group(0) @binding(3) var<storage, read> nrm: array<f32>;
@group(0) @binding(4) var<storage, read_write> mv: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> X: array<f32>;
@group(0) @binding(6) var<storage, read_write> rowss: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let m = gid.y; let r = gid.x; if (m >= 6u || r >= U.m[m].y) { return; }
  let cols = U.m[m].z; let base = U.m[m].x + r*cols;
  var sc = 1.0; if (m < 2u && A.gradNorm > 0.0) { sc = 1.0/(nrm[m*2u] + 1e-8); }   // NCA tensors: normalised gradient, as for Adam
  var s = 0.0;
  for (var c = 0u; c < cols; c++) {
    let g = grad[base + c]*sc; let mm = mix(g, mv[base + c].x, 0.95); let u = mix(g, mm, 0.95);
    mv[base + c].x = mm; X[base + c] = u; s += u*u;
  }
  rowss[m*MD + r] = s;
}`;
// X <- X / ||X||_F  (thread per (matrix, row); each re-adds the row sums, at most MD terms)
const muScale = (MD) => muHead(MD) + /* wgsl */`
@group(0) @binding(1) var<storage, read> rowss: array<f32>;
@group(0) @binding(2) var<storage, read_write> X: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let m = gid.y; let r = gid.x; if (m >= 6u || r >= U.m[m].y) { return; }
  var s = 0.0; for (var k = 0u; k < U.m[m].y; k++) { s += rowss[m*MD + k]; }
  let inv = 1.0/(sqrt(s) + 1e-7); let cols = U.m[m].z; let base = U.m[m].x + r*cols;
  for (var c = 0u; c < cols; c++) { X[base + c] *= inv; }
}`;
// A = X X^T (rows <= cols) or X^T X (rows > cols)
const muGram = (MD) => muHead(MD) + /* wgsl */`
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Am: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let m = gid.z; let i = gid.y; let j = gid.x; if (m >= 6u) { return; }
  let off = U.m[m].x; let rows = U.m[m].y; let cols = U.m[m].z;
  if (i >= min(rows, cols) || j >= min(rows, cols)) { return; }
  var s = 0.0;
  if (rows <= cols) { for (var k = 0u; k < cols; k++) { s += X[off + i*cols + k]*X[off + j*cols + k]; } }
  else { for (var k = 0u; k < rows; k++) { s += X[off + k*cols + i]*X[off + k*cols + j]; } }
  Am[(m*MD + i)*MD + j] = s;
}`;
// P = b A + c A^2
const muPoly = (MD) => muHead(MD) + /* wgsl */`
@group(0) @binding(1) var<storage, read> Am: array<f32>;
@group(0) @binding(2) var<storage, read_write> Pm: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let m = gid.z; let i = gid.y; let j = gid.x; if (m >= 6u) { return; }
  let n = min(U.m[m].y, U.m[m].z); if (i >= n || j >= n) { return; }
  var s = 0.0; for (var k = 0u; k < n; k++) { s += Am[(m*MD + i)*MD + k]*Am[(m*MD + k)*MD + j]; }
  Pm[(m*MD + i)*MD + j] = -4.7750*Am[(m*MD + i)*MD + j] + 2.0315*s;
}`;
// X' = a X + P X (rows <= cols) or a X + X P
const muNext = (MD) => muHead(MD) + /* wgsl */`
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> Pm: array<f32>;
@group(0) @binding(3) var<storage, read_write> Xo: array<f32>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let m = gid.z; let r = gid.y; let c = gid.x; if (m >= 6u) { return; }
  let off = U.m[m].x; let rows = U.m[m].y; let cols = U.m[m].z; if (r >= rows || c >= cols) { return; }
  var s = 3.4445*X[off + r*cols + c];
  if (rows <= cols) { for (var k = 0u; k < rows; k++) { s += Pm[(m*MD + r)*MD + k]*X[off + k*cols + c]; } }
  else { for (var k = 0u; k < cols; k++) { s += X[off + r*cols + k]*Pm[(m*MD + k)*MD + c]; } }
  Xo[off + r*cols + c] = s;
}`;

// display / eval: decode the state at any scale and offset into an RGBA float buffer
const renderK = (pre) => pre + /* wgsl */`
@group(0) @binding(0) var<uniform> D: Dims;
@group(0) @binding(1) var<storage, read> theta: array<vec4f>;
@group(0) @binding(2) var<storage, read> st: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> img: array<vec4f>;
${decFwd}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let n = i32(D.n); let py = i32(gid.y); let px = i32(gid.x);
  if (py >= n || px >= n) { return; }
  let G = i32(D.G);
  let q = vec2f((f32(py) + 0.5)/D.s + D.dy, (f32(px) + 0.5)/D.s + D.dx);
  let ty = tap(q.x, G); let tx = tap(q.y, G);
  var f: array<vec4f, 8>;
  for (var c = 0u; c < 8u; c++) { f[c] = sampleState(0u, ty, tx, c); }
  var am = -1e9;
  for (var a = -1; a <= 1; a++) { for (var e = -1; e <= 1; e++) {
    am = max(am, sampleState(0u, tap(q.x + f32(a)/D.S, G), tap(q.y + f32(e)/D.S, G), 0u).w);
  } }
  let alive = select(0.0, 1.0, am > 0.1);
  let th = tanh(f[7].zw); let su = sin(th*PI); let cu = cos(th*PI);
  var z: array<vec4f, 9>;
  z[0] = vec4f(su, cu);
  for (var c = 0u; c < 7u; c++) { z[c + 1u] = f[c]; }
  z[8] = vec4f(f[7].xy, 0.0, 0.0);
  var a1: array<vec4f, HID4>; var a2: array<vec4f, HID4>;
  for (var o4 = 0u; o4 < HID4; o4++) {
    var acc = theta[O_DB0 + o4];
    for (var k = 0u; k < 4u; k++) { let row = O_D0 + (o4*4u + k)*9u; var s = 0.0;
      for (var i = 0u; i < 9u; i++) { s += dot(theta[row + i], z[i]); } acc[k] += s; }
    a1[o4] = sin(OMEGA*acc);
  }
  for (var o4 = 0u; o4 < HID4; o4++) {
    var acc = theta[O_DB1 + o4];
    for (var k = 0u; k < 4u; k++) { let row = O_D1 + (o4*4u + k)*HID4; var s = 0.0;
      for (var i = 0u; i < HID4; i++) { s += dot(theta[row + i], a1[i]); } acc[k] += s; }
    a2[o4] = sin(OMEGA*acc);
  }
  for (var o4 = 0u; o4 < HID4; o4++) {
    var acc = theta[O_DB2 + o4];
    for (var k = 0u; k < 4u; k++) { let row = O_D2 + (o4*4u + k)*HID4; var s = 0.0;
      for (var i = 0u; i < HID4; i++) { s += dot(theta[row + i], a2[i]); } acc[k] += s; }
    a1[o4] = sin(OMEGA*acc);
  }
  var out = theta[O_DB3];
  for (var k = 0u; k < 4u; k++) { var s = 0.0;
    for (var i = 0u; i < HID4; i++) { s += dot(theta[O_D3 + k*HID4 + i], a1[i]); } out[k] += s; }
  out *= alive;
  var rgb = clamp(out.rgb + (1.0 - out.a), vec3f(0.0), vec3f(1.0));           // premultiplied over white
  if (D.mode == 3u) { rgb = out.rgb + (1.0 - out.a); }                         // LPIPS input: unclamped, as in train.py
  if (D.mode == 1u) { rgb = mix(vec3f(1.0), vec3f(0.5 + 0.5*th.y, 0.5 + 0.5*th.x, 0.6), alive); }  // position code
  if (D.mode == 2u) { rgb = mix(vec3f(1.0), clamp(f[0].rgb*0.5 + 0.5, vec3f(0.0), vec3f(1.0)), alive); } // raw state ch 0-2
  img[u32(py)*u32(n) + u32(px)] = vec4f(rgb, 1.0);
}`;

const blit = /* wgsl */`
struct BU { n:u32, pad0:u32, pad1:u32, pad2:u32 };
@group(0) @binding(0) var<uniform> U: BU;
@group(0) @binding(1) var<storage, read> img: array<vec4f>;
@vertex fn vs(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u)*2.0 - 1.0, f32(i & 2u)*2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  return img[u32(p.y)*U.n + u32(p.x)];
}`;

const GS_NCA = 4096, GS_DEC = 64;   // storage scales: NCA gradient rows; decoder rows (activations and gradients share a buffer)
const toHalfK = /* wgsl */`enable f16;
@group(0) @binding(0) var<storage, read> src: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f16>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) { if (g.x < arrayLength(&src)) { dst[g.x] = vec4<f16>(src[g.x]); } }`;

export class Trainer {
  // vgg: Float32Array of weights/vgg3.bin to enable the LPIPS term, or null
  static async create(cfg, vgg = null) {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('WebGPU not available');
    const half = (cfg.half ?? 1) && adapter.features.has('shader-f16') ? 1 : 0;   // f16 storage wherever the GPU has it (see halfStore)
    const device = await adapter.requestDevice({
      requiredFeatures: ['timestamp-query', ...(half ? ['shader-f16'] : [])].filter((f) => adapter.features.has(f)),
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1 << 30),
        maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1 << 30),
      },
    });
    const t = new Trainer(device, { ...cfg, half }, vgg);
    await t.build();
    return t;
  }

  constructor(device, cfg, vgg = null) {
    this.dev = device; this.vgg = vgg;
    this.cfg = Object.assign({ G: 32, pad: 4, S: 8, s: 2, B: 4, fc: 128, hid: 64, omega: 10, updProb: 1.0,
      pool: 64, Tmax: 16, dispN: 512, tile: 2, wskip: 1, half: 1, halfLp: 0, Kn: 64, Kd: 64, ema: 0.99, overflow: 100, gradNorm: 1, beta1: 0.9, beta2: 0.999, muon: 0 }, cfg);   // muon > 0: Muon on the weight matrices at lr * muon
    this.L = layout(this.cfg.fc, this.cfg.hid);
    this.iter = 0; this.adamT = 0;
  }

  buf(bytes, usage = GPUBufferUsage.STORAGE) {
    return this.dev.createBuffer({ size: Math.ceil(bytes / 4) * 4, usage: usage | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  }
  ubuf(bytes) { return this.dev.createBuffer({ size: bytes, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); }

  async build() {
    const c = this.cfg, d = this.dev, L = this.L;
    const N = c.B * c.G * c.G, n = Math.round(c.G * c.s), Npx = c.B * n * n, G2 = c.G * c.G;
    // display grid: DG x DG cells, with the G x G training window in its centre (window cell + off = display cell)
    const DG = c.dispG ?? c.G, DG2 = DG * DG;
    Object.assign(this, { N, n, Npx, G2, DG, DG2, off: (DG - c.G) / 2 });
    const FC4 = c.fc / 4, H4 = c.hid / 4;
    // transposed activation rows (vec4 offsets)
    this.On = { GH: 0, GD: FC4 * N };
    const MC = Lpips3.N ** 2, rowsMax = Math.max(Npx, MC);   // decoder rows: training lattice, or the LPIPS crop
    const hb = c.half ? 0.5 : 1;   // bytes of a half-precision array relative to f32
    const B = this.b = {
      theta: this.buf(L.total * 4), grad: this.buf(L.total * 4), part: this.buf(Math.max(c.Kn, c.Kd) * L.total * 4), mv: this.buf(L.total * 8), norms: this.buf(192 * 4), nrm: this.buf(16),
      snapTheta: this.buf(L.total * 4), snapMv: this.buf(L.total * 8), snapEma: this.buf(L.total * 4),
      hist: this.buf((c.Tmax + 1) * N * C * 4), ytmp: this.buf(N * C * 4), life: this.buf(c.Tmax * N * 4),
      gA: this.buf(N * C * 4), gp: this.buf(N * 128 * 4 * hb), actN: this.buf((FC4 + 8) * N * 16 * hb),
      actT: this.buf((c.Tmax + 1) * (32 + FC4) * N * 16 * hb), preb: this.buf(N * 4),
      dispAct: this.buf((32 + FC4) * DG2 * 16 * hb), dispPre: this.buf(DG2 * 4), ema: this.buf(L.total * 4),
      gfeat: this.buf(rowsMax * C * 4), actD: this.buf((9 + 6 * H4 + 1) * rowsMax * 16 * hb), loss: this.buf(Npx * 4),
      target: this.buf((c.G * c.S) ** 2 * 16), pool: this.buf(c.pool * G2 * C * 4), seed: this.buf(G2 * C * 4),
      disp: this.buf(2 * DG2 * C * 4), dispY: this.buf(DG2 * C * 4), dispLife: this.buf(DG2 * 4), seedDisp: this.buf(DG2 * C * 4),
      img: this.buf(c.dispN * c.dispN * 16),
      dims: this.ubuf(80), dimsDisp: this.ubuf(80), dimsRender: this.ubuf(80), dimsCrop: this.ubuf(80), adam: this.ubuf(64), blit: this.ubuf(16),
    };
    const seed = new Float32Array(G2 * C);
    const mid = (Math.floor(c.G / 2) * c.G + Math.floor(c.G / 2)) * C;
    for (let k = 3; k < C; k++) seed[mid + k] = 1;
    d.queue.writeBuffer(B.seed, 0, seed);
    this.seedState = seed; this.seedCell = seed.slice(mid, mid + C);
    const sd = new Float32Array(DG2 * C); sd.set(this.seedCell, (Math.floor(DG / 2) * DG + Math.floor(DG / 2)) * C);
    d.queue.writeBuffer(B.seedDisp, 0, sd);

    // Muon: the six weight matrices as (offset, rows, cols as stored, true fan-in)
    const mats = [[L.W1, c.fc, 4 * C, 4 * C], [L.W2, C, c.fc, c.fc], [L.D0, c.hid, 36, 34], [L.D1, c.hid, c.hid, c.hid], [L.D2, c.hid, c.hid, c.hid], [L.D3, 4, c.hid, c.hid]];
    const MD = this.MD = Math.max(c.fc, 4 * C, c.hid);
    Object.assign(B, { muX: [this.buf(L.total * 4), this.buf(L.total * 4)], muA: this.buf(6 * MD * MD * 4), muP: this.buf(6 * MD * MD * 4), muRow: this.buf(6 * MD * 4), mu: this.ubuf(192) });
    { const a = new ArrayBuffer(192), u = new Uint32Array(a), f = new Float32Array(a);
      mats.forEach(([off, r, cl, fan], k) => { u.set([off, r, cl, 0], k * 4); f[24 + k * 4] = Math.sqrt(Math.max(1, r / fan)); });
      d.queue.writeBuffer(B.mu, 0, a); }
    const pre = prelude(c, L);
    const hs = (code, names) => c.half ? halfStore(code, names) : code;   // names: array -> storage scale
    const mk = async (code, label) => d.createComputePipelineAsync({ label, layout: 'auto', compute: { module: d.createShaderModule({ code, label }), entryPoint: 'main' } });
    const [pPc, pHd, pOut, pB, pGh, pGp, pBB, pW, pSc, pNs, pAd, pR, pRed, pDmg, pNf, pDA, pDL1, pDL2, pDL3, pDO, pDB2, pDB1, pDBz, pWd, pTh, pMm, pMs, pMg, pMp, pMn] = await Promise.all([
      mk(hs(percK(pre), { actT: 1 }), 'perc'), mk(hs(hidK(pre, c.tile), { theta: 1, actT: 1 }), 'hid'), mk(hs(outK(pre, c.tile), { theta: 1, actT: 1 }), 'out'), mk(stepB(pre), 'stepB'), mk(hs(bghK(pre, this.On), { theta: 1, actT: 1, act: GS_NCA }), 'bgh'), mk(hs(bgpK(pre, this.On, c.tile), { theta: 1, act: GS_NCA, gp: GS_NCA }), 'bgp'), mk(hs(bwdB(pre), { gp: GS_NCA }), 'bwdB'),
      mk(hs(wgrad(c.wskip), { actG: GS_NCA, actA: 1 }), 'wgrad'), mk(scatter(pre), 'scatter'),
      mk(normSq, 'normSq'), mk(adam, 'adam'), mk(hs(renderK(pre), { theta: 1 }), 'render'), mk(reduceK(Math.max(c.Kn, c.Kd)), 'reduce'), mk(damageK, 'damage'), mk(normFold, 'normFold'),
      mk(hs(decA(pre), { act: GS_DEC }), 'decA'), mk(hs(decL(pre, 1, c.tile), { theta: 1, act: GS_DEC }), 'decL1'), mk(hs(decL(pre, 2, c.tile), { theta: 1, act: GS_DEC }), 'decL2'), mk(hs(decL(pre, 3, c.tile), { theta: 1, act: GS_DEC }), 'decL3'), mk(hs(decO(pre), { theta: 1, act: GS_DEC }), 'decO'), mk(hs(decBk(pre, 2, c.tile), { theta: 1, act: GS_DEC }), 'decB2'), mk(hs(decBk(pre, 1, c.tile), { theta: 1, act: GS_DEC }), 'decB1'), mk(hs(decBz(pre), { theta: 1, act: GS_DEC }), 'decBz'),
      mk(hs(wgrad(c.wskip), { actG: GS_DEC, actA: GS_DEC }), 'wgradDec'), c.half ? mk(toHalfK, 'toHalf') : null,
      ...[muMom, muScale, muGram, muPoly, muNext].map((k, i) => mk(k(this.MD), 'muon' + i))]);
    this.p = { pPc, pHd, pOut, pB, pGh, pGp, pBB, pW, pWd, pSc, pNs, pAd, pR, pRed, pDmg, pNf, pTh, pMm, pMs, pMg, pMp, pMn };
    const bg = (p, ...bufs) => d.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const NONE = 0xffffffff, On = this.On;
    // the kernels read TH: the master weights, or their f16 copy (refreshed by thetaSync after every change)
    const TH = c.half ? (B.thetaH = this.buf(L.total * 2)) : B.theta;
    if (c.half) this.g_th = bg(pTh, B.theta, TH);
    const wu = (N_, offG, offA, nO4, nI4, offW, offB, actBuf, actA = actBuf) => {
      const u = this.ubuf(48), K = actBuf === B.actN ? c.Kn : c.Kd;
      d.queue.writeBuffer(u, 0, new Uint32Array([N_, offG, offA, nO4, nI4, offW, offB, K, L.total, 0, 0, 0]));
      return { g: bg(actBuf === B.actN ? pW : pWd, u, actBuf, actA, B.part), x: Math.ceil(nI4 / 4), y: Math.ceil(nO4 / 4), z: Math.ceil(K / 4) };
    };
    // per-step uniforms + bind groups. fwd(): the four forward dispatches of one step.
    const SLOT = (32 + FC4) * N;   // vec4s of stored p / h per step
    const stepGroups = (u, hist, ytmp, life, actT, preb, dims) => ({
      pc: bg(pPc, dims, u, hist, actT, preb), hd: bg(pHd, dims, u, TH, actT, preb),
      out: bg(pOut, dims, u, TH, hist, actT, preb, ytmp), b: bg(pB, dims, u, hist, ytmp, life) });
    const su = (src, dst, t, lifeOff, actOff) => { const u = this.ubuf(32); d.queue.writeBuffer(u, 0, new Uint32Array([src, dst, t, lifeOff, actOff, 0, 0, 0])); return u; };
    this.steps = [];
    for (let t = 0; t < c.Tmax; t++) {
      const u = su(t * N * 8, (t + 1) * N * 8, t, t * N, t * SLOT);
      this.steps.push({ ...stepGroups(u, B.hist, B.ytmp, B.life, B.actT, B.preb, B.dims),
        gh: bg(pGh, B.dims, u, TH, B.actT, B.gA, B.life, B.actN), bb: bg(pBB, B.dims, u, B.gp, B.life, B.gA),
        w: [wu(N, On.GH, t * SLOT, FC4, 32, L.W1, L.B1, B.actN, B.actT), wu(N, On.GD, t * SLOT + 32 * N, 8, FC4, L.W2, NONE, B.actN, B.actT)] });
    }
    this.g_gp = bg(pGp, B.dims, TH, B.actN, B.gp);
    // ageing: forward-only steps that ping-pong between slice 0 and the last slice, before the trained window
    this.age = [[0, c.Tmax], [c.Tmax, 0]].map(([a, b2], k) =>
      stepGroups(su(a * N * 8, b2 * N * 8, 1000 + k, 0, c.Tmax * SLOT), B.hist, B.ytmp, B.life, B.actT, B.preb, B.dims));
    B.dmg = this.ubuf(32); this.g_dmg = bg(pDmg, B.dmg, B.hist);
    this.dispSteps = [0, 1].map(() => {
      const u = this.ubuf(32);
      return { u, ...stepGroups(u, B.disp, B.dispY, B.dispLife, B.dispAct, B.dispPre, B.dimsDisp) };
    });
    const wDec = (n) => [wu(n, (9 + 3 * H4) * n, 0, H4, 9, L.D0, L.DB0, B.actD), wu(n, (9 + 4 * H4) * n, 9 * n, H4, H4, L.D1, L.DB1, B.actD),
      wu(n, (9 + 5 * H4) * n, (9 + H4) * n, H4, H4, L.D2, L.DB2, B.actD), wu(n, (9 + 6 * H4) * n, (9 + 2 * H4) * n, 1, H4, L.D3, L.DB3, B.actD)];
    this.wD = wDec(Npx); this.wDc = wDec(MC);
    this.lp = this.vgg ? new Lpips3(d, this.vgg, 9, c.half && c.halfLp) : null;
    const gext = this.lp ? this.lp.b.gext : this.buf(MC * 16);
    const lo = c.pad * c.S - 8, hi = (c.G - c.pad) * c.S + 8 - Lpips3.N, pos = [lo, (lo + hi) >> 1, hi];
    this.cropOff = pos.flatMap((oy) => pos.map((ox) => [oy, ox]));   // 9 fixed crop windows covering the content box
    // split decoder: [pipeline, bind group, z per sample] for the training lattice and for the LPIPS crop
    const H4z = c.hid / 4, decPasses = (dims) => [
      [pDA, bg(pDA, dims, B.hist, B.target, B.gfeat, B.actD, B.loss), 1], [pDL1, bg(pDL1, dims, TH, B.actD), H4z],
      [pDL2, bg(pDL2, dims, TH, B.actD), H4z], [pDL3, bg(pDL3, dims, TH, B.actD), H4z],
      [pDO, bg(pDO, dims, TH, B.target, B.actD, B.loss, gext), 1], [pDB2, bg(pDB2, dims, TH, B.actD), H4z],
      [pDB1, bg(pDB1, dims, TH, B.actD), H4z], [pDBz, bg(pDBz, dims, TH, B.actD, B.gfeat), 8]];
    this.decP = decPasses(B.dims); this.decPc = decPasses(B.dimsCrop);
    this.g = {
      sc: bg(pSc, B.dims, B.hist, B.gfeat, B.gA),
      scCrop: bg(pSc, B.dimsCrop, B.hist, B.gfeat, B.gA),
      renderCrop: this.lp && bg(pR, B.dimsCrop, TH, B.hist, this.lp.b.img),
      renderDispCrop: this.lp && bg(pR, B.dimsCrop, TH, B.disp, this.lp.b.img),
      red: bg(pRed, B.part, B.grad), ns: bg(pNs, B.adam, B.grad, B.norms), nf: bg(pNf, B.norms, B.nrm), ad: bg(pAd, B.adam, B.grad, B.nrm, B.theta, B.mv, B.ema, B.mu, B.muX[1]),
      mm: bg(pMm, B.mu, B.adam, B.grad, B.nrm, B.mv, B.muX[0], B.muRow), ms: bg(pMs, B.mu, B.muRow, B.muX[0]),
      mg: [0, 1].map((k) => bg(pMg, B.mu, B.muX[k], B.muA)), mp: bg(pMp, B.mu, B.muA, B.muP), mn: [0, 1].map((k) => bg(pMn, B.mu, B.muX[k], B.muP, B.muX[1 - k])),
      render: bg(pR, B.dimsRender, TH, B.disp, B.img),
    };
    this.lossRead = d.createBuffer({ size: Npx * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.poolAge = new Int32Array(c.pool);
    this.dispSlice = 0; this.dispT = 0;
  }

  // ---- parameters -------------------------------------------------------------------------
  initTheta(seed = 1) {
    const { fc, hid, omega } = this.cfg, L = this.L, th = new Float32Array(L.total);
    let s = seed >>> 0;
    const rnd = () => { s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
    const std = 0.2 * Math.sqrt(2 / (fc + 4 * C));
    for (let i = 0; i < fc * 4 * C; i++) th[L.W1 + i] = gauss() * std;
    const lin = (W, Bo, nOut, nIn, stride, bound) => {
      for (let o = 0; o < nOut; o++) {
        for (let i = 0; i < nIn; i++) th[W + o * stride + i] = (rnd() * 2 - 1) * bound;
        th[Bo + o] = (rnd() * 2 - 1) / Math.sqrt(nIn);
      }
    };
    lin(L.D0, L.DB0, hid, 34, 36, 1 / 34);
    lin(L.D1, L.DB1, hid, hid, hid, Math.sqrt(6 / hid) / omega);
    lin(L.D2, L.DB2, hid, hid, hid, Math.sqrt(6 / hid) / omega);
    lin(L.D3, L.DB3, 4, hid, hid, Math.sqrt(6 / hid) / omega);
    this.setTheta(th);
  }
  // refresh the kernels' f16 copy of the weights (no-op at full precision); p: an open compute pass, or none
  thetaSync(p = null) {
    if (!this.cfg.half) return;
    const e = p ? null : this.dev.createCommandEncoder(), q = p ?? e.beginComputePass();
    q.setPipeline(this.p.pTh); q.setBindGroup(0, this.g_th); q.dispatchWorkgroups(Math.ceil(this.L.total / 256));
    if (!p) { q.end(); this.dev.queue.submit([e.finish()]); }
  }
  setTheta(th) {
    this.dev.queue.writeBuffer(this.b.theta, 0, th); this.dev.queue.writeBuffer(this.b.ema, 0, th);
    this.dev.queue.writeBuffer(this.b.mv, 0, new Float32Array(this.L.total * 2));
    this.adamT = 0; this.thetaSync();
  }
  // keep / restore a copy of the weights and optimizer state (the page rolls back if training collapses)
  snapshot() { this._copy3(['theta', 'snapTheta'], ['mv', 'snapMv'], ['ema', 'snapEma']); this.snapT = this.adamT; }
  rollback() { this._copy3(['snapTheta', 'theta'], ['snapMv', 'mv'], ['snapEma', 'ema']); this.adamT = this.snapT; this.thetaSync(); this.resetPool(); }
  _copy3(...pairs) {
    const e = this.dev.createCommandEncoder();
    for (const [a, b] of pairs) e.copyBufferToBuffer(this.b[a], 0, this.b[b], 0, this.b[a].size);
    this.dev.queue.submit([e.finish()]);
  }
  // replace the live weights with their running average (call once training is over)
  useEma() { const e = this.dev.createCommandEncoder(); e.copyBufferToBuffer(this.b.ema, 0, this.b.theta, 0, this.L.total * 4); this.dev.queue.submit([e.finish()]); this.thetaSync(); }
  setTarget(rgbaPremult) {
    this.target = rgbaPremult; this.dev.queue.writeBuffer(this.b.target, 0, rgbaPremult);
    if (!this.lp) return;
    const nt = this.cfg.G * this.cfg.S, M = Lpips3.N;   // LPIPS target features for each crop window (over white)
    this.cropOff.forEach(([oy, ox], k) => {
      const rgb = new Float32Array(M * M * 4);
      for (let y = 0; y < M; y++) for (let x = 0; x < M; x++) {
        const i = ((oy + y) * nt + ox + x) * 4, a = rgbaPremult[i + 3], o = (y * M + x) * 4;
        rgb[o] = rgbaPremult[i] + 1 - a; rgb[o + 1] = rgbaPremult[i + 1] + 1 - a; rgb[o + 2] = rgbaPremult[i + 2] + 1 - a; rgb[o + 3] = 1;
      }
      this.lp.setTarget(k, rgb);
    });
  }
  resetPool() {
    const c = this.cfg, all = new Float32Array(c.pool * this.G2 * C);
    for (let i = 0; i < c.pool; i++) all.set(this.seedState, i * this.G2 * C);
    this.dev.queue.writeBuffer(this.b.pool, 0, all);
    this.iter = 0;
  }
  // the four forward dispatches of one NCA step for `nb` samples
  fwd(p, s, nb, G = this.cfg.G) {
    const P = this.p, gx = Math.ceil(G / 8);
    p.setPipeline(P.pPc); p.setBindGroup(0, s.pc); p.dispatchWorkgroups(gx, gx, nb);
    p.setPipeline(P.pHd); p.setBindGroup(0, s.hd); p.dispatchWorkgroups(gx, gx, nb * this.cfg.fc / 4);
    p.setPipeline(P.pOut); p.setBindGroup(0, s.out); p.dispatchWorkgroups(gx, gx, nb * 8);
    p.setPipeline(P.pB); p.setBindGroup(0, s.b); p.dispatchWorkgroups(gx, gx, nb);
  }
  async read(buffer, bytes, offset = 0) {
    const r = this.dev.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = this.dev.createCommandEncoder(); e.copyBufferToBuffer(buffer, offset, r, 0, bytes); this.dev.queue.submit([e.finish()]);
    await r.mapAsync(GPUMapMode.READ); const out = new Float32Array(r.getMappedRange().slice(0)); r.unmap(); r.destroy(); return out;
  }

  // ---- one training iteration -------------------------------------------------------------
  // o: { T, tb (backprop steps; 0 = decoder only), lrNca, lrDec, delta:[dy,dx], idx:[pool slots] | null (hist[0] preset),
  //      inject, apply (false = leave grads in the buffer, no Adam),
  //      lp: { slot (crop window 0..8), j (sample), weight } to add the LPIPS term this iteration,
  //      damage: { b, cy, cx, r } erase a disc (cells) of sample b first; age: forward-only steps before the window (even) }
  encodeIter(o) {
    const c = this.cfg, d = this.dev, B = this.b, P = this.p, N = this.N, stateBytes = this.G2 * C * 4;
    const T = o.T, tb = Math.min(o.tb ?? T, T);
    const f = new ArrayBuffer(80), u = new Uint32Array(f), fl = new Float32Array(f);
    u.set([c.B, c.G, (o.seed ?? (Math.random() * 2 ** 31)) >>> 0, this.n, T * N * 8, N, this.Npx, 0]);
    fl.set([c.updProb, c.s, o.delta[0], o.delta[1], c.S, 1 / (c.B * 4 * this.n * this.n), 1 / (c.B * this.n * this.n), c.overflow / (N * C)], 8);
    d.queue.writeBuffer(B.dims, 0, f);
    const e = d.createCommandEncoder();
    if (o.idx) {
      o.idx.forEach((pi, b) => e.copyBufferToBuffer(B.pool, pi * stateBytes, B.hist, b * stateBytes, stateBytes));
      if (o.inject) e.copyBufferToBuffer(B.seed, 0, B.hist, 0, stateBytes);
    }
    e.clearBuffer(B.part);
    const gx = Math.ceil(c.G / 8), nx = Math.ceil(this.n / 8);
    // o.profile: one compute pass per phase with GPU timestamps (read with profileRead()); otherwise a single pass
    const prof = o.profile && d.features.has('timestamp-query'), names = [];
    if (prof && !this.qs) {
      this.qs = d.createQuerySet({ type: 'timestamp', count: 32 });
      this.qbuf = d.createBuffer({ size: 256, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      this.qread = d.createBuffer({ size: 256, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    let p = null;
    const phase = (name) => {
      if (p && !prof) return;
      if (p) p.end();
      p = e.beginComputePass(prof ? { timestampWrites: { querySet: this.qs, beginningOfPassWriteIndex: names.length * 2, endOfPassWriteIndex: names.length * 2 + 1 } } : {});
      names.push(name);
    };
    phase('fwd');
    if (o.damage) {
      const a = new ArrayBuffer(32); new Uint32Array(a).set([o.damage.b * this.G2 * 8, c.G]); new Float32Array(a).set([o.damage.cy, o.damage.cx, o.damage.r], 4);
      d.queue.writeBuffer(B.dmg, 0, a);
      p.setPipeline(P.pDmg); p.setBindGroup(0, this.g_dmg); p.dispatchWorkgroups(gx, gx, 1);
    }
    for (let k = 0; k < (o.age ?? 0); k++) this.fwd(p, this.age[k & 1], c.B);
    for (let t = 0; t < T; t++) this.fwd(p, this.steps[t], c.B);
    phase('decoder');
    for (const [pl, g, z] of this.decP) { p.setPipeline(pl); p.setBindGroup(0, g); p.dispatchWorkgroups(nx, nx, c.B * z); }
    p.setPipeline(P.pWd);
    for (const w of this.wD) { p.setBindGroup(0, w.g); p.dispatchWorkgroups(w.x, w.y, w.z); }
    if (tb > 0) {
      p.setPipeline(P.pSc); p.setBindGroup(0, this.g.sc); p.dispatchWorkgroups(gx, gx, c.B);
      if (o.lp && this.lp) {   // LPIPS on one crop: render it, VGG forward/backward, decoder backward, add to the cell gradients
        const [oy, ox] = this.cropOff[o.lp.slot], M = Lpips3.N, cf = new ArrayBuffer(80), cu = new Uint32Array(cf);
        cu.set([1, c.G, 0, M, T * N * 8 + o.lp.j * this.G2 * 8, N, M * M, 3]); cu[16] = o.lp.j;
        new Float32Array(cf).set([c.updProb, c.S, oy / c.S, ox / c.S, c.S, 0, 0, 0], 8);
        d.queue.writeBuffer(B.dimsCrop, 0, cf);
        phase('lp_render');
        p.setPipeline(P.pR); p.setBindGroup(0, this.g.renderCrop); p.dispatchWorkgroups(M / 8, M / 8, 1);
        phase('lp_vgg');
        this.lp.encode(p, o.lp.slot, o.lp.weight);
        phase('lp_decoder');
        for (const [pl, g, z] of this.decPc) { p.setPipeline(pl); p.setBindGroup(0, g); p.dispatchWorkgroups(M / 8, M / 8, z); }
        p.setPipeline(P.pWd);
        for (const w of this.wDc) { p.setBindGroup(0, w.g); p.dispatchWorkgroups(w.x, w.y, w.z); }
        p.setPipeline(P.pSc); p.setBindGroup(0, this.g.scCrop); p.dispatchWorkgroups(gx, gx, c.B);
      }
      phase('bwd');
      for (let t = T - 1; t >= T - tb; t--) {
        p.setPipeline(P.pGh); p.setBindGroup(0, this.steps[t].gh); p.dispatchWorkgroups(gx, gx, c.B * c.fc / 4);
        p.setPipeline(P.pGp); p.setBindGroup(0, this.g_gp); p.dispatchWorkgroups(gx, gx, c.B * 32);
        if (!o.skipBB) { p.setPipeline(P.pBB); p.setBindGroup(0, this.steps[t].bb); p.dispatchWorkgroups(gx, gx, c.B); }
        p.setPipeline(P.pW);
        if (!o.skipW) for (const w of this.steps[t].w) { p.setBindGroup(0, w.g); p.dispatchWorkgroups(w.x, w.y, w.z); }
      }
    }
    phase('update');
    p.setPipeline(P.pRed); p.setBindGroup(0, this.g.red); p.dispatchWorkgroups(Math.ceil(this.L.total / 64));
    if (o.apply !== false) {
      this.adamT++;
      const L = this.L, a = new ArrayBuffer(64), af = new Float32Array(a), au = new Uint32Array(a);
      af.set([tb > 0 ? o.lrNca : 0, o.lrDec, c.beta1, c.beta2, 1e-8, 1 - c.beta1 ** this.adamT, 1 - c.beta2 ** this.adamT, c.gradNorm]);
      au.set([L.B1, L.W2, L.ncaEnd, L.total], 8); af[12] = c.ema; af[13] = c.muon;
      d.queue.writeBuffer(B.adam, 0, a);
      p.setPipeline(P.pNs); p.setBindGroup(0, this.g.ns); p.dispatchWorkgroups(3);
      p.setPipeline(P.pNf); p.setBindGroup(0, this.g.nf); p.dispatchWorkgroups(3);
      if (c.muon > 0) {   // 17 dispatches: momentum, normalise, 5 x (Gram, polynomial, next X); the result ends in muX[1]
        const mr = Math.ceil(this.MD / 64), m8 = Math.ceil(this.MD / 8);
        p.setPipeline(P.pMm); p.setBindGroup(0, this.g.mm); p.dispatchWorkgroups(mr, 6);
        p.setPipeline(P.pMs); p.setBindGroup(0, this.g.ms); p.dispatchWorkgroups(mr, 6);
        for (let k = 0; k < 5; k++) {
          p.setPipeline(P.pMg); p.setBindGroup(0, this.g.mg[k & 1]); p.dispatchWorkgroups(m8, m8, 6);
          p.setPipeline(P.pMp); p.setBindGroup(0, this.g.mp); p.dispatchWorkgroups(m8, m8, 6);
          p.setPipeline(P.pMn); p.setBindGroup(0, this.g.mn[k & 1]); p.dispatchWorkgroups(m8, m8, 6);
        }
      }
      p.setPipeline(P.pAd); p.setBindGroup(0, this.g.ad); p.dispatchWorkgroups(Math.ceil(L.total / 64));
      this.thetaSync(p);
    }
    p.end();
    if (prof) { e.resolveQuerySet(this.qs, 0, names.length * 2, this.qbuf, 0); e.copyBufferToBuffer(this.qbuf, 0, this.qread, 0, 256); this.profNames = names; }
    if (o.idx) o.idx.forEach((pi, b) => e.copyBufferToBuffer(B.hist, T * N * C * 4 + b * stateBytes, B.pool, pi * stateBytes, stateBytes));
    if (o.readLoss) e.copyBufferToBuffer(B.loss, 0, this.lossRead, 0, this.Npx * 4);
    d.queue.submit([e.finish()]);
    this.iter++;
  }
  // GPU milliseconds per phase of the last profiled iteration
  async profileRead() {
    await this.qread.mapAsync(GPUMapMode.READ);
    const t = new BigInt64Array(this.qread.getMappedRange().slice(0)); this.qread.unmap();
    return Object.fromEntries(this.profNames.map((n, i) => [n, Number(t[i * 2 + 1] - t[i * 2]) / 1e6]));
  }
  async loss() {
    await this.lossRead.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(this.lossRead.getMappedRange()); let s = 0; for (let i = 0; i < a.length; i++) s += a[i];
    this.lossRead.unmap(); return s;
  }
  samplePool() {
    const P = this.cfg.pool, B = this.cfg.B, idx = [];
    while (idx.length < B) { const k = Math.floor(Math.random() * P); if (!idx.includes(k)) idx.push(k); }
    return idx;
  }

  // ---- display simulation -----------------------------------------------------------------
  dispReset() { const e = this.dev.createCommandEncoder(); e.copyBufferToBuffer(this.b.seedDisp, 0, this.b.disp, 0, this.DG2 * C * 4);
    this.dev.queue.submit([e.finish()]); this.dispSlice = 0; this.dispT = 0; }
  dispStep(k = 1) {
    const c = this.cfg, d = this.dev, G8 = this.DG2 * 8;
    const f = new ArrayBuffer(80), u = new Uint32Array(f), fl = new Float32Array(f);
    for (let i = 0; i < k; i++) {
      // each step needs its own seed/offset uniforms, so one tiny submit per step
      u.set([1, this.DG, (Math.random() * 2 ** 31) >>> 0, 0, 0, this.DG2, 0, 0]); fl.set([c.updProb], 8);
      d.queue.writeBuffer(this.b.dimsDisp, 0, f);
      const s = this.dispSteps[this.dispSlice];
      d.queue.writeBuffer(s.u, 0, new Uint32Array([this.dispSlice * G8, (1 - this.dispSlice) * G8, this.dispT, 0, 0, 0, 0, 0]));
      const e = d.createCommandEncoder(), p = e.beginComputePass();
      this.fwd(p, s, 1, this.DG); p.end(); d.queue.submit([e.finish()]);
      this.dispSlice = 1 - this.dispSlice; this.dispT++;
    }
  }
  // erase a disc of the display state (damage); cy, cx in training-window cells
  damage(cy, cx, r) {   // zeros are written straight into the current state, no readback, so it is safe to call on every pointer move
    const G = this.DG, w = (v) => ((v + this.off) % G + G) % G, base = this.dispSlice * this.DG2; cy = w(cy); cx = w(cx);
    const zero = new Float32Array(Math.ceil(2 * r + 1) * C);
    for (let y = Math.floor(cy - r); y <= cy + r; y++) {
      const h = r * r - (y + 0.5 - cy) ** 2; if (h <= 0) continue;
      const x0 = Math.ceil(cx - Math.sqrt(h) - 0.5), x1 = Math.floor(cx + Math.sqrt(h) - 0.5), yy = ((y % G) + G) % G;
      for (let x = x0; x <= x1;) {   // one write per run that does not cross the wrap
        const xx = ((x % G) + G) % G, n = Math.min(x1 - x + 1, G - xx);
        this.dev.queue.writeBuffer(this.b.disp, (base + yy * G + xx) * C * 4, zero, 0, n * C); x += n;
      }
    }
  }
  // plant another seed cell in the display state (same values as the centre seed); cy, cx in training-window cells
  plant(cy, cx) {
    const G = this.DG, w = (v) => Math.floor(((v + this.off) % G + G) % G);
    this.dev.queue.writeBuffer(this.b.disp, (this.dispSlice * this.DG2 + w(cy) * G + w(cx)) * C * 4, this.seedCell);
  }
  // render n x n pixels at `scale` px per cell, lattice offset pan=[dy,dx] in cells
  encodeRender(n, scale, pan, mode) {
    const c = this.cfg, d = this.dev;
    const f = new ArrayBuffer(80), u = new Uint32Array(f), fl = new Float32Array(f);
    u.set([1, this.DG, 0, n, this.dispSlice * this.DG2 * 8, this.DG2, 0, mode]);
    fl.set([c.updProb, scale, pan[0] + this.off, pan[1] + this.off, scale], 8);
    d.queue.writeBuffer(this.b.dimsRender, 0, f);
    const e = d.createCommandEncoder(), p = e.beginComputePass();
    p.setPipeline(this.p.pR); p.setBindGroup(0, this.g.render); p.dispatchWorkgroups(Math.ceil(n / 8), Math.ceil(n / 8), 1);
    p.end();
    return e;
  }
  attachCanvas(canvas) {
    const d = this.dev, fmt = navigator.gpu.getPreferredCanvasFormat();
    this.ctx = canvas.getContext('webgpu'); this.ctx.configure({ device: d, format: fmt, alphaMode: 'opaque' });
    const m = d.createShaderModule({ code: blit });
    this.blitP = d.createRenderPipeline({ layout: 'auto', vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: [{ format: fmt }] } });
    this.blitG = d.createBindGroup({ layout: this.blitP.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.b.blit } }, { binding: 1, resource: { buffer: this.b.img } }] });
  }
  draw(pan = [0, 0], mode = 0, zoom = 1) {
    const n = this.ctx.canvas.width;   // canvas must be square, <= cfg.dispN
    const e = this.encodeRender(n, zoom * n / this.DG, [pan[0] - this.off, pan[1] - this.off], mode);   // pan [0,0]: the whole display grid
    this.dev.queue.writeBuffer(this.b.blit, 0, new Uint32Array([n, 0, 0, 0]));
    const r = e.beginRenderPass({ colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }] });
    r.setPipeline(this.blitP); r.setBindGroup(0, this.blitG); r.draw(3); r.end();
    this.dev.queue.submit([e.finish()]);
  }
  // truncated LPIPS (lpips.js) of the display state vs the target on the centre crop; lower is sharper / closer
  async lpips() {
    if (!this.lp) return NaN;
    const c = this.cfg, d = this.dev, M = Lpips3.N, [oy, ox] = this.cropOff[4], cf = new ArrayBuffer(80), cu = new Uint32Array(cf);
    cu.set([1, this.DG, 0, M, this.dispSlice * this.DG2 * 8, this.DG2, 0, 3]);
    new Float32Array(cf).set([c.updProb, c.S, oy / c.S + this.off, ox / c.S + this.off, c.S, 0, 0, 0], 8);
    d.queue.writeBuffer(this.b.dimsCrop, 0, cf);
    const e = d.createCommandEncoder(), p = e.beginComputePass();
    p.setPipeline(this.p.pR); p.setBindGroup(0, this.g.renderDispCrop); p.dispatchWorkgroups(M / 8, M / 8, 1);
    this.lp.encode(p, 4, 1); p.end(); d.queue.submit([e.finish()]);
    const ls = await this.read(this.lp.b.lossb, (M * M + M * M / 4 + M * M / 16) * 4);
    return ls.reduce((a, b) => a + b, 0);
  }
  // PSNR of the display state rendered at the target scale vs the target, over white, on the content box
  async psnr() {
    const c = this.cfg, n = c.G * c.S;
    this.dev.queue.submit([this.encodeRender(n, c.S, [0, 0], 0).finish()]);
    const img = await this.read(this.b.img, n * n * 16), t = this.target;
    let se = 0, cnt = 0; const lo = c.pad * c.S, hi = (c.G - c.pad) * c.S;
    for (let y = lo; y < hi; y++) for (let x = lo; x < hi; x++) {
      const i = (y * n + x) * 4, a = t[i + 3];
      for (let k = 0; k < 3; k++) { const dlt = img[i + k] - (t[i + k] + 1 - a); se += dlt * dlt; cnt++; }
    }
    return -10 * Math.log10(se / cnt + 1e-10);
  }
}

// image (any CanvasImageSource) -> premultiplied RGBA Float32Array [G*S, G*S, 4], fit inside the unpadded cells
export function makeTarget(image, G, pad, S) {
  const n = G * S, box = (G - 2 * pad) * S, cv = new OffscreenCanvas(n, n), x = cv.getContext('2d', { willReadFrequently: true });
  const w = image.naturalWidth || image.width, h = image.naturalHeight || image.height, k = box / Math.max(w, h);
  x.imageSmoothingQuality = 'high';
  x.drawImage(image, (n - w * k) / 2, (n - h * k) / 2, w * k, h * k);
  const px = x.getImageData(0, 0, n, n).data, out = new Float32Array(n * n * 4);
  for (let i = 0; i < n * n; i++) {
    const a = px[i * 4 + 3] / 255;
    out[i * 4] = px[i * 4] / 255 * a; out[i * 4 + 1] = px[i * 4 + 1] / 255 * a; out[i * 4 + 2] = px[i * 4 + 2] / 255 * a; out[i * 4 + 3] = a;
  }
  return out;
}
