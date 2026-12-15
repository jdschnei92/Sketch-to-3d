// Image pipeline: photo -> straightened grayscale -> ink mask -> silhouette / line masks -> contours.

export type Pt = [number, number];

export interface Gray {
  w: number;
  h: number;
  d: Float32Array; // 0..1
}

export interface Mask {
  w: number;
  h: number;
  d: Uint8Array; // 0/1
}

const WORK = 1000; // long side of the straightened working image, px

export async function loadBitmap(file: Blob): Promise<ImageBitmap> {
  try {
    return await createImageBitmap(file, { imageOrientation: 'from-image' } as ImageBitmapOptions);
  } catch {
    return await createImageBitmap(file);
  }
}

/** Draw a bitmap to an ImageData no larger than maxSide. */
export function bitmapToImageData(bmp: ImageBitmap | HTMLCanvasElement, maxSide = 1600): ImageData {
  const s = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
  const w = Math.max(1, Math.round(bmp.width * s));
  const h = Math.max(1, Math.round(bmp.height * s));
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const g = c.getContext('2d', { willReadFrequently: true })!;
  g.drawImage(bmp, 0, 0, w, h);
  return g.getImageData(0, 0, w, h);
}

export function toGray(img: ImageData): Gray {
  const { width: w, height: h, data } = img;
  const d = new Float32Array(w * h);
  for (let i = 0, j = 0; i < d.length; i++, j += 4) {
    d[i] = (0.299 * data[j] + 0.587 * data[j + 1] + 0.114 * data[j + 2]) / 255;
  }
  return { w, h, d };
}

export function otsu(values: Float32Array, step = 1): number {
  const hist = new Float64Array(256);
  let n = 0;
  for (let i = 0; i < values.length; i += step) {
    hist[Math.max(0, Math.min(255, Math.round(values[i] * 255)))]++;
    n++;
  }
  let sum = 0;
  for (let i = 0; i < 256; i++) sum += i * hist[i];
  let sumB = 0,
    wB = 0,
    best = 0,
    th = 128;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (!wB) continue;
    const wF = n - wB;
    if (!wF) break;
    sumB += t * hist[t];
    const mB = sumB / wB,
      mF = (sum - sumB) / wF;
    const v = wB * wF * (mB - mF) * (mB - mF);
    if (v > best) {
      best = v;
      th = t;
    }
  }
  return th / 255;
}

/** Guess the four paper corners (TL, TR, BR, BL) in image pixel coords. */
export function detectPaper(img: ImageData): Pt[] {
  const full: Pt[] = [
    [0, 0],
    [img.width, 0],
    [img.width, img.height],
    [0, img.height],
  ];
  const s = Math.min(1, 320 / Math.max(img.width, img.height));
  const w = Math.max(2, Math.round(img.width * s));
  const h = Math.max(2, Math.round(img.height * s));
  const g = toGray(img);
  const small = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) small[y * w + x] = g.d[Math.floor(y / s) * g.w + Math.floor(x / s)];
  const th = otsu(small);
  const bright = new Uint8Array(w * h);
  for (let i = 0; i < bright.length; i++) bright[i] = small[i] > th ? 1 : 0;
  // largest bright component
  const lab = new Int32Array(w * h).fill(-1);
  let bestLab = -1,
    bestN = 0;
  const stack: number[] = [];
  let id = 0;
  for (let i = 0; i < bright.length; i++) {
    if (!bright[i] || lab[i] >= 0) continue;
    let n = 0;
    stack.push(i);
    lab[i] = id;
    while (stack.length) {
      const p = stack.pop()!;
      n++;
      const x = p % w,
        y = (p - x) / w;
      if (x > 0 && bright[p - 1] && lab[p - 1] < 0) (lab[p - 1] = id), stack.push(p - 1);
      if (x < w - 1 && bright[p + 1] && lab[p + 1] < 0) (lab[p + 1] = id), stack.push(p + 1);
      if (y > 0 && bright[p - w] && lab[p - w] < 0) (lab[p - w] = id), stack.push(p - w);
      if (y < h - 1 && bright[p + w] && lab[p + w] < 0) (lab[p + w] = id), stack.push(p + w);
    }
    if (n > bestN) (bestN = n), (bestLab = id);
    id++;
  }
  const frac = bestN / (w * h);
  if (frac < 0.15 || frac > 0.97) return full;
  // does the paper touch most of the border? then the photo is all paper
  let tl: Pt = [0, 0],
    tr: Pt = [0, 0],
    br: Pt = [0, 0],
    bl: Pt = [0, 0];
  let a = Infinity,
    b = -Infinity,
    c = -Infinity,
    d = Infinity;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      if (lab[y * w + x] !== bestLab) continue;
      const sp = x + y,
        df = x - y;
      if (sp < a) (a = sp), (tl = [x, y]);
      if (sp > c) (c = sp), (br = [x, y]);
      if (df > b) (b = df), (tr = [x, y]);
      if (df < d) (d = df), (bl = [x, y]);
    }
  const pts = [tl, tr, br, bl].map(([x, y]) => [(x + 0.5) / s, (y + 0.5) / s] as Pt);
  // pull 1.5% toward the centre to skip the paper edge
  const cx = pts.reduce((t, p) => t + p[0], 0) / 4,
    cy = pts.reduce((t, p) => t + p[1], 0) / 4;
  return pts.map(([x, y]) => [x + (cx - x) * 0.03, y + (cy - y) * 0.03] as Pt);
}

function homography(src: Pt[], dst: Pt[]): number[] {
  // maps dst -> src (we sample src for each dst pixel). Solve 8x8.
  const A: number[][] = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = dst[i],
      [u, v] = src[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u]);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y, v]);
  }
  for (let c = 0; c < 8; c++) {
    let p = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = 0; r < 8; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      for (let k = c; k < 9; k++) A[r][k] -= f * A[c][k];
    }
  }
  const hm = A.map((r, i) => r[8] / r[i]);
  hm.push(1);
  return hm;
}

const dist = (a: Pt, b: Pt) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** Straighten the quad to a rectangle, returning grayscale at working resolution. */
export function warp(img: ImageData, q: Pt[]): Gray {
  const wq = Math.max(dist(q[0], q[1]), dist(q[3], q[2]));
  const hq = Math.max(dist(q[0], q[3]), dist(q[1], q[2]));
  const s = WORK / Math.max(wq, hq);
  const w = Math.max(8, Math.round(wq * s)),
    h = Math.max(8, Math.round(hq * s));
  const H = homography(q, [
    [0, 0],
    [w, 0],
    [w, h],
    [0, h],
  ]);
  const g = toGray(img);
  const d = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const X = x + 0.5,
        Y = y + 0.5;
      const z = H[6] * X + H[7] * Y + 1;
      const u = (H[0] * X + H[1] * Y + H[2]) / z - 0.5;
      const v = (H[3] * X + H[4] * Y + H[5]) / z - 0.5;
      const x0 = Math.max(0, Math.min(g.w - 2, Math.floor(u)));
      const y0 = Math.max(0, Math.min(g.h - 2, Math.floor(v)));
      const fx = Math.max(0, Math.min(1, u - x0)),
        fy = Math.max(0, Math.min(1, v - y0));
      const i = y0 * g.w + x0;
      d[y * w + x] =
        (g.d[i] * (1 - fx) + g.d[i + 1] * fx) * (1 - fy) + (g.d[i + g.w] * (1 - fx) + g.d[i + g.w + 1] * fx) * fy;
    }
  }
  return { w, h, d };
}

/** Divide out the paper's lighting so shadows and gradients vanish. */
export function flatten(g: Gray): Gray {
  const { w, h } = g;
  const f = Math.max(4, Math.round(Math.max(w, h) / 60));
  const sw = Math.ceil(w / f),
    sh = Math.ceil(h / f);
  let bg = new Float32Array(sw * sh);
  for (let y = 0; y < sh; y++)
    for (let x = 0; x < sw; x++) {
      // high percentile in the block (max, but robust to specks)
      let m1 = 0,
        m2 = 0;
      for (let yy = y * f; yy < Math.min(h, (y + 1) * f); yy++)
        for (let xx = x * f; xx < Math.min(w, (x + 1) * f); xx++) {
          const v = g.d[yy * w + xx];
          if (v > m1) (m2 = m1), (m1 = v);
          else if (v > m2) m2 = v;
        }
      bg[y * sw + x] = m2 || m1;
    }
  // dilate (max) once to bridge over thick ink, then box blur twice
  const dil = new Float32Array(bg.length);
  for (let y = 0; y < sh; y++)
    for (let x = 0; x < sw; x++) {
      let m = 0;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx,
            yy = y + dy;
          if (xx >= 0 && yy >= 0 && xx < sw && yy < sh) m = Math.max(m, bg[yy * sw + xx]);
        }
      dil[y * sw + x] = m;
    }
  bg = dil;
  for (let pass = 0; pass < 2; pass++) {
    const o = new Float32Array(bg.length);
    for (let y = 0; y < sh; y++)
      for (let x = 0; x < sw; x++) {
        let s = 0,
          n = 0;
        for (let dy = -1; dy <= 1; dy++)
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx,
              yy = y + dy;
            if (xx >= 0 && yy >= 0 && xx < sw && yy < sh) (s += bg[yy * sw + xx]), n++;
          }
        o[y * sw + x] = s / n;
      }
    bg = o;
  }
  const d = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const fy = Math.min(sh - 1.001, Math.max(0, (y + 0.5) / f - 0.5));
    const y0 = Math.floor(fy),
      ty = fy - y0;
    for (let x = 0; x < w; x++) {
      const fx = Math.min(sw - 1.001, Math.max(0, (x + 0.5) / f - 0.5));
      const x0 = Math.floor(fx),
        tx = fx - x0;
      const i = y0 * sw + x0;
      const b =
        (bg[i] * (1 - tx) + bg[Math.min(i + 1, bg.length - 1)] * tx) * (1 - ty) +
        (bg[Math.min(i + sw, bg.length - 1)] * (1 - tx) + bg[Math.min(i + sw + 1, bg.length - 1)] * tx) * ty;
      d[y * w + x] = Math.min(1, g.d[y * w + x] / Math.max(0.08, b));
    }
  }
  return { w, h, d };
}

/** Suggested ink threshold for a flattened image. */
export function autoThreshold(g: Gray): number {
  const t = otsu(g.d, 3);
  return Math.max(0.35, Math.min(0.9, t));
}

// ---------- mask helpers ----------

/** Exact Euclidean distance (px) from every pixel to the nearest pixel where feature=1. */
export function edt(feature: Uint8Array, w: number, h: number): Float32Array {
  const INF = 1e20;
  const f = new Float64Array(Math.max(w, h));
  const dOut = new Float64Array(Math.max(w, h));
  const v = new Int32Array(Math.max(w, h));
  const z = new Float64Array(Math.max(w, h) + 1);
  const grid = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) grid[i] = feature[i] ? 0 : INF;
  const pass = (n: number) => {
    let k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (let q = 1; q < n; q++) {
      let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (s <= z[k]) {
        k--;
        s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      }
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = INF;
    }
    k = 0;
    for (let q = 0; q < n; q++) {
      while (z[k + 1] < q) k++;
      dOut[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
    }
  };
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = grid[y * w + x];
    pass(h);
    for (let y = 0; y < h; y++) grid[y * w + x] = dOut[y];
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) f[x] = grid[y * w + x];
    pass(w);
    for (let x = 0; x < w; x++) grid[y * w + x] = dOut[x];
  }
  const out = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) out[i] = Math.sqrt(grid[i]);
  return out;
}

export function dilate(m: Mask, r: number): Mask {
  if (r <= 0) return m;
  const dd = edt(m.d, m.w, m.h);
  const d = new Uint8Array(m.d.length);
  for (let i = 0; i < d.length; i++) d[i] = dd[i] <= r ? 1 : 0;
  return { w: m.w, h: m.h, d };
}

export function erode(m: Mask, r: number): Mask {
  if (r <= 0) return m;
  const inv = new Uint8Array(m.d.length);
  for (let i = 0; i < inv.length; i++) inv[i] = m.d[i] ? 0 : 1;
  const dd = edt(inv, m.w, m.h);
  const d = new Uint8Array(m.d.length);
  for (let i = 0; i < d.length; i++) d[i] = m.d[i] && dd[i] > r ? 1 : 0;
  return { w: m.w, h: m.h, d };
}

/** Label 4-connected components of value 1. Returns labels (-1 = background) and sizes. */
export function components(m: Mask): { lab: Int32Array; sizes: number[] } {
  const { w, h, d } = m;
  const lab = new Int32Array(w * h).fill(-1);
  const sizes: number[] = [];
  const st: number[] = [];
  for (let i = 0; i < d.length; i++) {
    if (!d[i] || lab[i] >= 0) continue;
    const id = sizes.length;
    let n = 0;
    lab[i] = id;
    st.push(i);
    while (st.length) {
      const p = st.pop()!;
      n++;
      const x = p % w;
      if (x > 0 && d[p - 1] && lab[p - 1] < 0) (lab[p - 1] = id), st.push(p - 1);
      if (x < w - 1 && d[p + 1] && lab[p + 1] < 0) (lab[p + 1] = id), st.push(p + 1);
      if (p >= w && d[p - w] && lab[p - w] < 0) (lab[p - w] = id), st.push(p - w);
      if (p < d.length - w && d[p + w] && lab[p + w] < 0) (lab[p + w] = id), st.push(p + w);
    }
    sizes.push(n);
  }
  return { lab, sizes };
}

export interface DesignParams {
  threshold: number; // ink if flattened value < threshold
  gapFill: number; // px radius used to close gaps in the outline
  speck: number; // remove ink blobs smaller than this many px
  lineBoost: number; // px to thicken (+) or thin (-) the inner lines
  rimPx: number; // extra solid rim inside the outline, px
  tapHoles: Pt[]; // normalized (0..1) seed points of areas to cut through
  roundHoles: { c: Pt; rPx: number }[]; // round holes, centre normalized, radius px
}

export interface Design {
  w: number;
  h: number;
  ink: Mask;
  solid: Mask; // silhouette minus holes
  lines: Mask; // inner lines (grooves / ridges)
  holes: Mask;
  outer: Mask; // silhouette without user holes
  strokePx: number;
  bbox: { x0: number; y0: number; x1: number; y1: number };
  distOuter: Float32Array; // px distance to outside (ignores holes)
  tapRegions: number; // how many tap holes resolved
}

export function buildDesign(flat: Gray, p: DesignParams): Design {
  const { w, h } = flat;
  const n = w * h;
  let ink: Mask = { w, h, d: new Uint8Array(n) };
  const border = Math.round(Math.max(w, h) * 0.012);
  for (let y = border; y < h - border; y++)
    for (let x = border; x < w - border; x++) {
      const i = y * w + x;
      ink.d[i] = flat.d[i] < p.threshold ? 1 : 0;
    }
  // remove specks
  if (p.speck > 0) {
    const { lab, sizes } = components(ink);
    for (let i = 0; i < n; i++) if (lab[i] >= 0 && sizes[lab[i]] < p.speck) ink.d[i] = 0;
  }
  // stroke width estimate = 2 * area / perimeter
  let area = 0,
    per = 0;
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (!ink.d[i]) continue;
      area++;
      if (!ink.d[i - 1] || !ink.d[i + 1] || !ink.d[i - w] || !ink.d[i + w]) per++;
    }
  const strokePx = area ? Math.max(1, (2 * area) / Math.max(1, per)) : 2;

  // close gaps, then flood the outside from the border
  const closed = p.gapFill > 0 ? erode(dilate(ink, p.gapFill), p.gapFill) : ink;
  const outside = new Uint8Array(n);
  const st: number[] = [];
  const push = (i: number) => {
    if (!outside[i] && !closed.d[i]) {
      outside[i] = 1;
      st.push(i);
    }
  };
  for (let x = 0; x < w; x++) push(x), push((h - 1) * w + x);
  for (let y = 0; y < h; y++) push(y * w), push(y * w + w - 1);
  while (st.length) {
    const q = st.pop()!;
    const x = q % w;
    if (x > 0) push(q - 1);
    if (x < w - 1) push(q + 1);
    if (q >= w) push(q - w);
    if (q < n - w) push(q + w);
  }
  let outer: Mask = { w, h, d: new Uint8Array(n) };
  for (let i = 0; i < n; i++) outer.d[i] = outside[i] ? 0 : 1;
  // drop small separate pieces (< 4% of largest)
  {
    const { lab, sizes } = components(outer);
    const big = Math.max(0, ...sizes);
    for (let i = 0; i < n; i++) if (lab[i] >= 0 && sizes[lab[i]] < big * 0.04) outer.d[i] = 0;
  }
  // smooth the silhouette edge a touch (open by 1px)
  outer = dilate(erode(outer, 1), 1);

  // user holes
  const holes: Mask = { w, h, d: new Uint8Array(n) };
  let tapRegions = 0;
  if (p.tapHoles.length) {
    const open: Mask = { w, h, d: new Uint8Array(n) };
    for (let i = 0; i < n; i++) open.d[i] = outer.d[i] && !closed.d[i] ? 1 : 0;
    const { lab } = components(open);
    const want = new Set<number>();
    for (const [u, v] of p.tapHoles) {
      const x = Math.round(u * w),
        y = Math.round(v * h);
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      // nearest open pixel within a few px
      let found = -1;
      for (let r = 0; r < 12 && found < 0; r++)
        for (let dy = -r; dy <= r && found < 0; dy++)
          for (let dx = -r; dx <= r && found < 0; dx++) {
            const xx = x + dx,
              yy = y + dy;
            if (xx >= 0 && yy >= 0 && xx < w && yy < h && lab[yy * w + xx] >= 0) found = lab[yy * w + xx];
          }
      if (found >= 0) want.add(found);
    }
    tapRegions = want.size;
    for (let i = 0; i < n; i++) if (lab[i] >= 0 && want.has(lab[i])) holes.d[i] = 1;
    // grow tapped holes up to the middle of the surrounding pen line
    const g = dilate(holes, strokePx * 0.5);
    for (let i = 0; i < n; i++) if (g.d[i] && outer.d[i]) holes.d[i] = 1;
  }
  for (const rh of p.roundHoles) {
    const cx = rh.c[0] * w,
      cy = rh.c[1] * h,
      r2 = rh.rPx * rh.rPx;
    const r = Math.ceil(rh.rPx);
    for (let y = Math.max(0, Math.floor(cy - r)); y <= Math.min(h - 1, Math.ceil(cy + r)); y++)
      for (let x = Math.max(0, Math.floor(cx - r)); x <= Math.min(w - 1, Math.ceil(cx + r)); x++)
        if ((x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r2 && outer.d[y * w + x]) holes.d[y * w + x] = 1;
  }

  const solid: Mask = { w, h, d: new Uint8Array(n) };
  for (let i = 0; i < n; i++) solid.d[i] = outer.d[i] && !holes.d[i] ? 1 : 0;

  // distances to the outside (outline only) and to any edge (incl. holes)
  const outsideOuter = new Uint8Array(n);
  for (let i = 0; i < n; i++) outsideOuter[i] = outer.d[i] ? 0 : 1;
  const distOuter = edt(outsideOuter, w, h);
  const notSolid = new Uint8Array(n);
  for (let i = 0; i < n; i++) notSolid[i] = solid.d[i] ? 0 : 1;
  const distEdge = edt(notSolid, w, h);

  // inner lines: ink inside the piece, away from the outline stroke and rim
  let lines: Mask = { w, h, d: new Uint8Array(n) };
  for (let i = 0; i < n; i++) lines.d[i] = ink.d[i] && solid.d[i] ? 1 : 0;
  if (p.lineBoost > 0) lines = dilate(lines, p.lineBoost);
  else if (p.lineBoost < 0) lines = erode(lines, -p.lineBoost);
  const keep = strokePx * 1.0 + p.rimPx;
  for (let i = 0; i < n; i++) if (lines.d[i] && distEdge[i] <= keep) lines.d[i] = 0;
  // remove tiny line fragments left over
  {
    const { lab, sizes } = components(lines);
    const minN = Math.max(6, strokePx * strokePx * 2);
    for (let i = 0; i < n; i++) if (lab[i] >= 0 && sizes[lab[i]] < minN) lines.d[i] = 0;
  }

  let x0 = w,
    y0 = h,
    x1 = -1,
    y1 = -1;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if (outer.d[y * w + x]) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
  if (x1 < 0) (x0 = 0), (y0 = 0), (x1 = w - 1), (y1 = h - 1);
  return { w, h, ink, solid, lines, holes, outer, strokePx, bbox: { x0, y0, x1: x1 + 1, y1: y1 + 1 }, distOuter, tapRegions };
}

/** Fraction of mask pixels that belong to parts narrower than widthPx. */
export function thinFraction(m: Mask, widthPx: number): number {
  const r = widthPx * 0.4; // 20% tolerance for pixel rounding and tapered line ends
  if (r < 0.5) return 0;
  const opened = dilate(erode(m, r), r + 0.5);
  let tot = 0,
    thin = 0;
  for (let i = 0; i < m.d.length; i++)
    if (m.d[i]) {
      tot++;
      if (!opened.d[i]) thin++;
    }
  return tot ? thin / tot : 0;
}

/** Smallest metal distance (px) between a user hole and the outside edge. -1 if no holes. */
export function holeMargin(d: Design): number {
  let m = Infinity;
  for (let i = 0; i < d.holes.d.length; i++) if (d.holes.d[i]) m = Math.min(m, d.distOuter[i]);
  return m === Infinity ? -1 : m;
}

// ---------- contours ----------

/** Marching squares: closed loops (pixel coords, y down) around mask regions. */
export function contours(m: Mask): Pt[][] {
  const { w, h, d } = m;
  const W = w + 2,
    H = h + 2;
  const at = (x: number, y: number) => (x < 1 || y < 1 || x > w || y > h ? 0 : d[(y - 1) * w + (x - 1)]);
  // edge points keyed by edge id; segments link edge -> edge
  const next = new Map<number, number>();
  const ptOf = (key: number): Pt => {
    const horiz = key % 2 === 0;
    const k = Math.floor(key / 2);
    const x = k % (W + 1),
      y = Math.floor(k / (W + 1));
    // horizontal edge between (x,y)-(x+1,y) in grid-of-samples space
    return horiz ? [x, y - 0.5] : [x - 0.5, y];
  };
  const hk = (x: number, y: number) => (y * (W + 1) + x) * 2; // edge from sample (x,y) to (x+1,y)
  const vk = (x: number, y: number) => (y * (W + 1) + x) * 2 + 1; // edge from sample (x,y) to (x,y+1)
  for (let y = 0; y < H - 1; y++) {
    for (let x = 0; x < W - 1; x++) {
      const a = at(x, y),
        b = at(x + 1, y),
        c = at(x + 1, y + 1),
        e = at(x, y + 1);
      const idx = a * 8 + b * 4 + c * 2 + e;
      if (idx === 0 || idx === 15) continue;
      const T = hk(x, y),
        R = vk(x + 1, y),
        B = hk(x, y + 1),
        L = vk(x, y);
      // orientation: inside on the left when walking (screen coords)
      switch (idx) {
        case 1: next.set(L, B); break;
        case 2: next.set(B, R); break;
        case 3: next.set(L, R); break;
        case 4: next.set(R, T); break;
        case 5: next.set(L, T); next.set(R, B); break;
        case 6: next.set(B, T); break;
        case 7: next.set(L, T); break;
        case 8: next.set(T, L); break;
        case 9: next.set(T, B); break;
        case 10: next.set(T, R); next.set(B, L); break;
        case 11: next.set(T, R); break;
        case 12: next.set(R, L); break;
        case 13: next.set(R, B); break;
        case 14: next.set(B, L); break;
      }
    }
  }
  const loops: Pt[][] = [];
  const seen = new Set<number>();
  for (const start of next.keys()) {
    if (seen.has(start)) continue;
    const loop: Pt[] = [];
    let k: number | undefined = start;
    while (k !== undefined && !seen.has(k)) {
      seen.add(k);
      loop.push(ptOf(k));
      k = next.get(k);
    }
    if (loop.length >= 3) loops.push(loop);
  }
  return loops;
}

function dpSimplify(pts: Pt[], tol: number): Pt[] {
  if (pts.length < 4) return pts;
  const keep = new Uint8Array(pts.length);
  keep[0] = keep[pts.length - 1] = 1;
  const st: [number, number][] = [[0, pts.length - 1]];
  while (st.length) {
    const [a, b] = st.pop()!;
    const [ax, ay] = pts[a],
      [bx, by] = pts[b];
    const dx = bx - ax,
      dy = by - ay;
    const L = Math.hypot(dx, dy) || 1e-9;
    let md = 0,
      mi = -1;
    for (let i = a + 1; i < b; i++) {
      const d = Math.abs((pts[i][0] - ax) * dy - (pts[i][1] - ay) * dx) / L;
      if (d > md) (md = d), (mi = i);
    }
    if (md > tol && mi > 0) {
      keep[mi] = 1;
      st.push([a, mi], [mi, b]);
    }
  }
  return pts.filter((_, i) => keep[i]);
}

/** Simplify a closed loop: split at the far point so DP works on two open halves. */
export function simplifyLoop(loop: Pt[], tol: number): Pt[] {
  if (loop.length < 8) return loop;
  let far = 0,
    fd = 0;
  for (let i = 1; i < loop.length; i++) {
    const d = (loop[i][0] - loop[0][0]) ** 2 + (loop[i][1] - loop[0][1]) ** 2;
    if (d > fd) (fd = d), (far = i);
  }
  const a = dpSimplify(loop.slice(0, far + 1), tol);
  const b = dpSimplify([...loop.slice(far), loop[0]], tol);
  return [...a.slice(0, -1), ...b.slice(0, -1)];
}

export function loopArea(l: Pt[]): number {
  let s = 0;
  for (let i = 0; i < l.length; i++) {
    const [x1, y1] = l[i],
      [x2, y2] = l[(i + 1) % l.length];
    s += x1 * y2 - x2 * y1;
  }
  return s / 2;
}

/** Contours in mm, y up, origin at bbox centre. */
export function maskToPolygons(m: Mask, mmPerPx: number, cx: number, cy: number, tolPx = 0.6): Pt[][] {
  const out: Pt[][] = [];
  for (const loop of contours(m)) {
    const s = simplifyLoop(loop, tolPx);
    if (s.length < 3 || Math.abs(loopArea(s)) < 2) continue;
    out.push(s.map(([x, y]) => [(x - cx) * mmPerPx, (cy - y) * mmPerPx] as Pt));
  }
  return out;
}
