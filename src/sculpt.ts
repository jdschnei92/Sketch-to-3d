// Sculpted relief: a low/half relief built like a sculptor would.
//  1. Only thin dark strokes count as lines; grey shading never makes shapes.
//  2. Every shape the lines enclose puffs up smoothly like a balloon (no creases).
//  3. Fine light/dark changes inside a shape become folds and ripples.
//  4. Optional AI depth (from the original colour image) gives the layering: what is in front.
//  5. Everything is squashed toward a coin-flat relief, keeping detail but shrinking big depth.
import { components, Design, dilate, edt, erode, Gray, Mask } from './image';

export interface SculptSource {
  flat: Gray; // lighting-corrected drawing (lines)
  tone: Gray; // straightened image before lighting correction (shading)
  depth: Float32Array | null; // AI depth, 0..1, 1 = near, same size as the design
}

export interface SculptParams {
  heightMM: number; // relief height at the tallest point
  squash: number; // 0 = coin flat .. 1 = half relief
  foldsMM: number; // how much shading becomes folds
  depthMM: number; // how much the AI depth layering adds (0 = off)
}

/** Everything that doesn't depend on the sliders, kept between slider moves. */
export interface SculptBase {
  design: Design; // the design with a silhouette that includes light shading
  lines: Mask; // drawn lines inside the piece
  shape: Float32Array; // smooth balloon shapes, 0..~1
  folds: Float32Array; // high-pass shading, about -1..1
  depth: Float32Array | null; // squashed, de-tilted AI depth 0..1
}

// ---------- small helpers ----------
function grayMinMax(a: Float32Array, w: number, h: number, r: number, isMax: boolean): Float32Array {
  const t = new Float32Array(a.length), o = new Float32Array(a.length);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let v = a[row + x];
      const x0 = Math.max(0, x - r), x1 = Math.min(w - 1, x + r);
      if (isMax) for (let k = x0; k <= x1; k++) { if (a[row + k] > v) v = a[row + k]; }
      else for (let k = x0; k <= x1; k++) { if (a[row + k] < v) v = a[row + k]; }
      t[row + x] = v;
    }
  }
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r), y1 = Math.min(h - 1, y + r);
    for (let x = 0; x < w; x++) {
      let v = t[y * w + x];
      if (isMax) for (let k = y0; k <= y1; k++) { if (t[k * w + x] > v) v = t[k * w + x]; }
      else for (let k = y0; k <= y1; k++) { if (t[k * w + x] < v) v = t[k * w + x]; }
      o[y * w + x] = v;
    }
  }
  return o;
}

export function blur(src: Float32Array, w: number, h: number, r: number, passes = 3): Float32Array {
  const a = new Float32Array(src), t = new Float32Array(src.length);
  if (r < 1) return a;
  for (let p = 0; p < passes; p++) {
    for (let y = 0; y < h; y++) {
      const o = y * w;
      let acc = 0, c = 0;
      for (let x = -r; x < w; x++) {
        if (x + r < w) (acc += a[o + x + r]), c++;
        if (x - r - 1 >= 0) (acc -= a[o + x - r - 1]), c--;
        if (x >= 0) t[o + x] = acc / c;
      }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0, c = 0;
      for (let y = -r; y < h; y++) {
        if (y + r < h) (acc += t[(y + r) * w + x]), c++;
        if (y - r - 1 >= 0) (acc -= t[(y - r - 1) * w + x]), c--;
        if (y >= 0) a[y * w + x] = acc / c;
      }
    }
  }
  return a;
}

/** Blur that only mixes pixels inside the mask (so lines and background don't bleed in). */
function maskedBlur(v: Float32Array, m: Uint8Array, w: number, h: number, r: number): Float32Array {
  const a = new Float32Array(v.length), wt = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) if (m[i]) (a[i] = v[i]), (wt[i] = 1);
  const ab = blur(a, w, h, r), wb = blur(wt, w, h, r);
  for (let i = 0; i < v.length; i++) ab[i] = wb[i] > 1e-3 ? ab[i] / wb[i] : 0;
  return ab;
}

/**
 * Smooth "balloon" inflation: solve Laplace(u) = -1 inside every labelled region with u = 0 at
 * its border, then height = sqrt(u). Coarse-to-fine so it settles quickly. Regions never leak.
 */
function inflate(lab: Int32Array, w: number, h: number): Float32Array {
  let u = new Float32Array(w * h);
  for (const s of [8, 4, 2, 1]) {
    const cw = Math.ceil(w / s), ch = Math.ceil(h / s), cn = cw * ch;
    const cl = new Int32Array(cn);
    let cu = new Float32Array(cn);
    const half = s >> 1;
    for (let y = 0; y < ch; y++)
      for (let x = 0; x < cw; x++) {
        const i = Math.min(h - 1, y * s + half) * w + Math.min(w - 1, x * s + half);
        cl[y * cw + x] = lab[i];
        cu[y * cw + x] = u[i] / (s * s);
      }
    // neighbour links that stay inside the same region
    const nb = new Uint8Array(cn);
    for (let y = 0; y < ch; y++)
      for (let x = 0; x < cw; x++) {
        const i = y * cw + x, L = cl[i];
        if (L < 0) continue;
        let b = 0;
        if (x > 0 && cl[i - 1] === L) b |= 1;
        if (x < cw - 1 && cl[i + 1] === L) b |= 2;
        if (y > 0 && cl[i - cw] === L) b |= 4;
        if (y < ch - 1 && cl[i + cw] === L) b |= 8;
        nb[i] = b;
      }
    const it = s === 8 ? 300 : s === 1 ? 50 : 120;
    let nu = new Float32Array(cn);
    for (let k = 0; k < it; k++) {
      for (let i = 0; i < cn; i++) {
        if (cl[i] < 0) { nu[i] = 0; continue; }
        const b = nb[i];
        nu[i] = ((b & 1 ? cu[i - 1] : 0) + (b & 2 ? cu[i + 1] : 0) + (b & 4 ? cu[i - cw] : 0) + (b & 8 ? cu[i + cw] : 0) + 1) * 0.25;
      }
      const tmp = cu; cu = nu; nu = tmp;
    }
    // bilinear upsample to full size
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const fy = Math.min(ch - 1, Math.max(0, (y + 0.5) / s - 0.5));
      const y0 = Math.floor(fy), y1 = Math.min(ch - 1, y0 + 1), ty = fy - y0;
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (lab[i] < 0) continue;
        const fx = Math.min(cw - 1, Math.max(0, (x + 0.5) / s - 0.5));
        const x0 = Math.floor(fx), x1 = Math.min(cw - 1, x0 + 1), tx = fx - x0;
        // only blend coarse cells of the same region
        let acc = 0, wt = 0;
        const add = (j: number, f: number) => { if (f > 0 && cl[j] === lab[i]) (acc += cu[j] * f), (wt += f); };
        add(y0 * cw + x0, (1 - tx) * (1 - ty));
        add(y0 * cw + x1, tx * (1 - ty));
        add(y1 * cw + x0, (1 - tx) * ty);
        add(y1 * cw + x1, tx * ty);
        out[i] = wt > 0 ? (acc / wt) * s * s : 0;
      }
    }
    u = out;
  }
  return u;
}

function fillHoles(m: Mask): Mask {
  const { w, h } = m;
  const inv: Mask = { w, h, d: new Uint8Array(w * h) };
  for (let i = 0; i < w * h; i++) inv.d[i] = m.d[i] ? 0 : 1;
  const { lab } = components(inv);
  const border = new Set<number>();
  for (let x = 0; x < w; x++) border.add(lab[x]), border.add(lab[(h - 1) * w + x]);
  for (let y = 0; y < h; y++) border.add(lab[y * w]), border.add(lab[y * w + w - 1]);
  const out: Mask = { w, h, d: new Uint8Array(m.d) };
  for (let i = 0; i < w * h; i++) if (inv.d[i] && !border.has(lab[i])) out.d[i] = 1;
  return out;
}

function softMask(m: Mask, r: number): Mask {
  const f = new Float32Array(m.d.length);
  for (let i = 0; i < f.length; i++) f[i] = m.d[i];
  const b = blur(f, m.w, m.h, r);
  const d = new Uint8Array(f.length);
  for (let i = 0; i < f.length; i++) d[i] = b[i] >= 0.5 ? 1 : 0;
  return { w: m.w, h: m.h, d };
}

/** Stretch to 0..1 over the masked pixels (2nd..98th percentile). */
function normIn(a: Float32Array, m: Uint8Array): Float32Array {
  const vals: number[] = [];
  for (let i = 0; i < a.length; i += 5) if (m[i]) vals.push(a[i]);
  const out = new Float32Array(a.length);
  if (vals.length < 10) return out;
  vals.sort((p, q) => p - q);
  const lo = vals[Math.floor(vals.length * 0.02)], hi = vals[Math.floor(vals.length * 0.98)];
  const k = hi > lo ? 1 / (hi - lo) : 0;
  for (let i = 0; i < a.length; i++) out[i] = Math.max(0, Math.min(1, (a[i] - lo) * k));
  return out;
}

// ---------- the slow part: done once per drawing ----------
export function sculptBase(d: Design, src: SculptSource): SculptBase {
  const { w, h } = d;
  const n = w * h;
  const L = Math.max(w, h);
  const f = src.flat.d;

  // silhouette: the design's outline plus anything that clearly isn't paper (light shading,
  // shiny highlights inside an outline), gaps closed, holes filled, edge smoothed
  let sil: Mask = { w, h, d: new Uint8Array(n) };
  const b = Math.round(L * 0.012);
  for (let y = b; y < h - b; y++) for (let x = b; x < w - b; x++) { const i = y * w + x; sil.d[i] = f[i] < 0.88 || d.outer.d[i] ? 1 : 0; }
  {
    const { lab, sizes } = components(sil);
    for (let i = 0; i < n; i++) if (lab[i] >= 0 && sizes[lab[i]] < L * 0.4) sil.d[i] = 0;
  }
  const gap = Math.max(2, L * 0.005);
  sil = fillHoles(erode(dilate(sil, gap), gap));
  {
    const { lab, sizes } = components(sil);
    const big = Math.max(0, ...sizes);
    for (let i = 0; i < n; i++) if (lab[i] >= 0 && sizes[lab[i]] < big * 0.04) sil.d[i] = 0;
  }
  // trim pen strokes that stick out past the outline (motion lines, sparkles): they'd be fragile spikes
  {
    const r = Math.max(2, L * 0.0045);
    const opened = dilate(erode(sil, r), r + 0.5);
    const { lab, sizes } = components(opened);
    const big = Math.max(0, ...sizes);
    if (big > 0) for (let i = 0; i < n; i++) sil.d[i] = opened.d[i] && lab[i] >= 0 && sizes[lab[i]] >= big * 0.04 ? 1 : 0;
  }
  sil = softMask(sil, Math.max(2, Math.round(L * 0.003)));
  const solid: Mask = { w, h, d: new Uint8Array(n) };
  for (let i = 0; i < n; i++) solid.d[i] = sil.d[i] && !d.holes.d[i] ? 1 : 0;
  const notSil = new Uint8Array(n);
  for (let i = 0; i < n; i++) notSil[i] = sil.d[i] ? 0 : 1;
  const distOuter = edt(notSil, w, h);
  const notSolid = new Uint8Array(n);
  for (let i = 0; i < n; i++) notSolid[i] = solid.d[i] ? 0 : 1;
  const distEdge = edt(notSolid, w, h);
  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (sil.d[y * w + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (x1 < 0) (x0 = 0), (y0 = 0), (x1 = w - 1), (y1 = h - 1);
  const design: Design = { ...d, solid, outer: sil, distOuter, bbox: { x0, y0, x1: x1 + 1, y1: y1 + 1 } };

  // lines: thin dark strokes only (dark compared with what's around them, within a pen's width)
  const R = Math.max(3, Math.round(L * 0.009));
  const closeI = grayMinMax(grayMinMax(f, w, h, R, true), w, h, R, false);
  let lines: Mask = { w, h, d: new Uint8Array(n) };
  for (let i = 0; i < n; i++) lines.d[i] = solid.d[i] && closeI[i] - f[i] > 0.22 ? 1 : 0;
  {
    const { lab, sizes } = components(lines);
    const minN = Math.max(20, L * 0.06);
    for (let i = 0; i < n; i++) if (lab[i] >= 0 && sizes[lab[i]] < minN) lines.d[i] = 0;
  }
  // the outline itself is the edge of the piece, not a groove
  const rim = R * 1.2;
  for (let i = 0; i < n; i++) if (lines.d[i] && distEdge[i] <= rim) lines.d[i] = 0;
  lines = softMask(lines, 1);

  // shapes: areas the lines enclose, each inflated like a balloon, plus the whole piece
  const fat = dilate(lines, 1.5);
  const reg: Mask = { w, h, d: new Uint8Array(n) };
  for (let i = 0; i < n; i++) reg.d[i] = solid.d[i] && !fat.d[i] ? 1 : 0;
  const { lab, sizes } = components(reg);
  const minRegion = Math.max(60, L * L * 0.0004);
  const keep = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) if (lab[i] >= 0 && sizes[lab[i]] >= minRegion) keep[i] = lab[i];
  const u = inflate(keep, w, h);
  const umax = sizes.map(() => 0);
  for (let i = 0; i < n; i++) if (keep[i] >= 0 && u[i] > umax[keep[i]]) umax[keep[i]] = u[i];
  const Umax = Math.max(1e-6, ...umax);
  const pieceLab = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) if (solid.d[i]) pieceLab[i] = 0;
  const up = inflate(pieceLab, w, h);
  let upMax = 1e-6;
  for (let i = 0; i < n; i++) if (up[i] > upMax) upMax = up[i];
  const shape = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (!solid.d[i]) continue;
    let z = 0.45 * Math.sqrt(up[i] / upMax);
    const Lb = keep[i];
    if (Lb >= 0) z += 0.55 * Math.max(0.3, Math.pow(umax[Lb] / Umax, 0.25)) * Math.sqrt(u[i] / umax[Lb]);
    shape[i] = z;
  }

  // folds: fine light/dark changes inside each shape (lighter = higher), big lighting removed
  const t = src.tone.d;
  const small = maskedBlur(t, reg.d, w, h, Math.max(1, Math.round(L * 0.002)));
  const large = maskedBlur(t, reg.d, w, h, Math.max(4, Math.round(L * 0.02)));
  const folds = new Float32Array(n);
  for (let i = 0; i < n; i++) if (reg.d[i]) folds[i] = Math.max(-1, Math.min(1, (small[i] - large[i]) / 0.2));
  // fade folds out near lines and edges so they don't fight the shape borders
  const dLine = edt(Uint8Array.from(fat.d, (v, i) => (v || !solid.d[i] ? 1 : 0)), w, h);
  const fade = Math.max(2, L * 0.006);
  for (let i = 0; i < n; i++) folds[i] *= Math.min(1, dLine[i] / fade);

  // AI depth: layering. Remove the model's usual "bottom is nearer" tilt, then squash big steps.
  let depth: Float32Array | null = null;
  if (src.depth) {
    const dd = blur(src.depth, w, h, 1, 2);
    // least-squares plane over the piece
    let sx = 0, sy = 0, sz = 0, sxx = 0, syy = 0, sxy = 0, sxz = 0, syz = 0, c = 0;
    for (let y = 0; y < h; y += 2) for (let x = 0; x < w; x += 2) {
      const i = y * w + x; if (!solid.d[i]) continue;
      const X = x / L, Y = y / L, Z = dd[i];
      sx += X; sy += Y; sz += Z; sxx += X * X; syy += Y * Y; sxy += X * Y; sxz += X * Z; syz += Y * Z; c++;
    }
    if (c > 10) {
      const A = [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, c]], B = [sxz, syz, sz];
      const det3 = (m: number[][]) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
      const D = det3(A);
      if (Math.abs(D) > 1e-12) {
        const col = (k: number) => A.map((r, j) => r.map((v, q) => (q === k ? B[j] : v)));
        const a = det3(col(0)) / D, bb = det3(col(1)) / D;
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) dd[y * w + x] -= a * (x / L) + bb * (y / L);
      }
    }
    depth = normIn(dd, solid.d);
    for (let i = 0; i < n; i++) depth[i] = Math.sqrt(depth[i]); // squash: big steps shrink most
  }
  return { design, lines, shape, folds, depth };
}

// ---------- the fast part: re-run on every slider move ----------
/** Relief height (mm above the base top, before grooves) for each pixel of base.design. */
export function sculptHeight(base: SculptBase, p: SculptParams): Float32Array {
  const d = base.design;
  const { w, h } = d;
  const n = w * h;
  const L = Math.max(w, h);
  const raw = new Float32Array(n);
  const depthW = base.depth ? Math.max(0, p.depthMM) / Math.max(0.1, p.heightMM) : 0;
  for (let i = 0; i < n; i++) {
    if (!d.solid.d[i]) continue;
    raw[i] = base.shape[i] + (base.depth ? depthW * base.depth[i] : 0);
  }
  // squash: shrink the broad shape, keep the detail
  const s = 0.25 + 0.75 * Math.max(0, Math.min(1, p.squash));
  const low = maskedBlur(raw, d.solid.d, w, h, Math.max(4, Math.round(L * 0.04)));
  let mx = 1e-6;
  const z = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    if (!d.solid.d[i]) continue;
    z[i] = low[i] * s + (raw[i] - low[i]);
    if (z[i] > mx) mx = z[i];
  }
  const k = p.heightMM / mx;
  const fk = p.foldsMM * (0.6 + 0.4 * s);
  for (let i = 0; i < n; i++) if (d.solid.d[i]) z[i] = Math.max(0, z[i] * k + base.folds[i] * fk * 0.5);
  return z;
}
