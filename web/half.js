// ---- Half-precision storage (cfg.half). Phones are limited by memory traffic, not arithmetic: an iPhone runs the
// hidden-layer product 2.3x faster with f16 storage, and no faster with f16 arithmetic on f32 storage (an M3 Max gains
// nothing either way). So only storage changes: halfStore rewrites a kernel so the named arrays hold vec4<f16>, every
// load becomes vec4f(x)/scale and every store vec4<f16>(x*scale). The scale keeps gradients (~1e-6) inside f16's range;
// the cell state, the gradient w.r.t. it, the master weights and all sums stay f32.
export function halfStore(code, names) {
  const end = (t, i, open, close) => { for (let d = 0; i < t.length; i++) { if (t[i] === open) d++; else if (t[i] === close && --d === 0) return i; } throw new Error('unbalanced'); };
  const rewrite = (t, nm, sc) => {
    const re = new RegExp(`(?<![\\w.])${nm}\\[`, 'g'), inv = sc === 1 ? '' : `*${(1 / sc).toExponential(8)}`, mul = sc === 1 ? '' : `*${sc.toFixed(1)}`;
    let out = '', pos = 0, m;
    while ((m = re.exec(t))) {
      const j = end(t, m.index + nm.length, '[', ']'), ref = `${nm}[${rewrite(t.slice(m.index + nm.length + 1, j), nm, sc)}]`, load = `(vec4f(${ref})${inv})`;
      const as = /^\s*([+*-]?)=(?!=)/.exec(t.slice(j + 1));
      out += t.slice(pos, m.index);
      if (!as) { out += load; pos = j + 1; } else {
        const k = t.indexOf(';', j), rhs = rewrite(t.slice(j + 1 + as[0].length, k), nm, sc);
        out += `${ref} = vec4<f16>((${as[1] ? `${load} ${as[1]} (${rhs})` : rhs})${mul})`; pos = k;
      }
      re.lastIndex = pos;
    }
    return out + t.slice(pos);
  };
  for (const [nm, sc] of Object.entries(names)) {
    const decl = new RegExp(`(> ${nm}: array<)vec4f>`);
    if (!decl.test(code)) throw new Error(`halfStore: no vec4f storage array ${nm}`);
    code = rewrite(code.replace(decl, '$1vec4<f16>>'), nm, sc);
  }
  return 'enable f16;\n' + code;
}

// float32 -> IEEE half bits (truncating), for uploading CPU-side data into an f16 array
export function floatToHalf(f) {
  const out = new Uint16Array(f.length), fv = new Float32Array(1), iv = new Uint32Array(fv.buffer);
  for (let i = 0; i < f.length; i++) {
    fv[0] = f[i]; const x = iv[0], s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112, m = x & 0x7fffff;
    out[i] = e <= 0 ? s | (e < -10 ? 0 : ((m | 0x800000) >> (1 - e)) >> 13) : e >= 31 ? s | 0x7c00 : s | (e << 10) | (m >> 13);
  }
  return out;
}
