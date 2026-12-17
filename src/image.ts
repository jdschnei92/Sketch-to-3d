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
  // paper vs background: Otsu, then lowered toward the dark class so shadowed paper still counts as paper
  const t0 = otsu(small);
  let sd = 0, nd = 0;
  for (const v of small) if (v < t0) (sd += v), nd++;
  const th = nd ? (sd / nd) * 0.4 + t0 * 0.6 : t0;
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
  return warpGray(toGray(img), q);
}

/** Straightened colour copy (RGBA bytes) at the same size as warp(), for the AI depth model. */
export function warpRGB(img: ImageData, q: Pt[]): { w: number; h: number; data: Uint8ClampedArray } {
  const n = img.width * img.height;
  const ch = [0, 1, 2].map((c) => {
    const d = new Float32Array(n);
    for (let i = 0; i < n; i++) d[i] = img.data[i * 4 + c] / 255;
    return warpGray({ w: img.width, h: img.height, d }, q);
  });
  const { w, h } = ch[0];
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    data[i * 4] = ch[0].d[i] * 255;
    data[i * 4 + 1] = ch[1].d[i] * 255;
    data[i * 4 + 2] = ch[2].d[i] * 255;
    data[i * 4 + 3] = 255;
  }
  return { w, h, data };
}

function warpGray(g: Gray, q: Pt[]): Gray {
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
  gapFill: number; // px radius used to close gaps in the outline (minimum; raised automatically if nothing encloses)
  speck: number; // remove ink blobs smaller than this many px
  lineBoost: number; // px to thicken (+) or thin (-) the inner lines
  minLinePx?: number; // thicken inner lines to at least this width
  rimPx: number; // extra solid rim inside the outline, px
  smoothPx: number; // smoothing radius for outline and shapes, px
  snap: boolean; // snap near-circles and ovals to clean shapes
  autoFill: boolean; // raise closed shapes inside the piece (all but the main background area)
  tapHoles: Pt[]; // normalized (0..1) seed points of areas to cut through
  tapRaise: Pt[]; // areas forced raised
  tapFlat: Pt[]; // areas forced flat
  tapSink?: Pt[]; // areas pressed in instead of raised
  roundHoles: { c: Pt; rPx: number }[]; // round holes, centre normalized, radius px
  fillMode?: 'raised' | 'cut' | 'flat'; // what solidly coloured-in areas become
  editOuter?: Pt[][] | null; // hand-edited outline: closed curves of control points, normalized
  editRaised?: Pt[][] | null; // hand-edited raised shapes
}

export interface Design {
  w: number;
  h: number;
  ink: Mask;
  solid: Mask; // silhouette minus holes
  lines: Mask; // inner lines (grooves / ridges)
  raised: Mask; // filled shapes standing proud of the base
  filled: Mask; // coloured-in ink areas
  sunk: Mask; // the shapes (within raised) that press in instead
  holes: Mask;
  outer: Mask; // silhouette without user holes
  regions: Int32Array; // closed areas inside the piece (-1 = none)
  strokePx: number;
  gapUsed: number;
  lineBoostUsed: number;
  bbox: { x0: number; y0: number; x1: number; y1: number };
  distOuter: Float32Array; // px distance to outside (ignores holes)
  tapRegions: number; // how many tap holes resolved
}

/** Gaussian-ish blur (3 box passes) of a mask, re-thresholded at 0.5. */
export function smoothMask(m: Mask, r: number): Mask {
  if (r < 0.75) return m;
  const { w, h } = m;
  let a = new Float32Array(m.d.length);
  for (let i = 0; i < a.length; i++) a[i] = m.d[i];
  const k = Math.max(1, Math.round(r * 0.8));
  const tmp = new Float32Array(a.length);
  for (let pass = 0; pass < 3; pass++) {
    for (let y = 0; y < h; y++) {
      let s = 0;
      const row = y * w;
      for (let x = -k; x <= k; x++) s += a[row + Math.min(w - 1, Math.max(0, x))];
      for (let x = 0; x < w; x++) {
        tmp[row + x] = s / (2 * k + 1);
        s += a[row + Math.min(w - 1, x + k + 1)] - a[row + Math.max(0, x - k)];
      }
    }
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let y = -k; y <= k; y++) s += tmp[Math.min(h - 1, Math.max(0, y)) * w + x];
      for (let y = 0; y < h; y++) {
        a[y * w + x] = s / (2 * k + 1);
        s += tmp[Math.min(h - 1, y + k + 1) * w + x] - tmp[Math.max(0, y - k) * w + x];
      }
    }
  }
  const d = new Uint8Array(m.d.length);
  for (let i = 0; i < d.length; i++) d[i] = a[i] >= 0.5 ? 1 : 0;
  return { w, h, d };
}

/** Replace each component that is close to an ellipse with a clean ellipse. */
export function snapEllipses(m: Mask, minPx = 60, iouMin = 0.93, spurPx = 0): Mask {
  const { w, h } = m;
  const { lab, sizes } = components(m);
  // thin stray bits (pen overshoot, a doubled stroke) are ignored when judging the shape
  const core = spurPx > 0 ? dilate(erode(m, spurPx), spurPx).d : m.d;
  const out: Mask = { w, h, d: new Uint8Array(m.d) };
  const S = sizes.map(() => ({ n: 0, sx: 0, sy: 0, sxx: 0, syy: 0, sxy: 0, x0: w, y0: h, x1: 0, y1: 0 }));
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const L = lab[y * w + x];
      if (L < 0 || !core[y * w + x]) continue;
      const s = S[L];
      s.n++; s.sx += x; s.sy += y; s.sxx += x * x; s.syy += y * y; s.sxy += x * y;
      if (x < s.x0) s.x0 = x; if (x > s.x1) s.x1 = x; if (y < s.y0) s.y0 = y; if (y > s.y1) s.y1 = y;
    }
  S.forEach((s, L) => {
    if (s.n < minPx) return;
    const cx = s.sx / s.n, cy = s.sy / s.n;
    const a = s.sxx / s.n - cx * cx, c = s.syy / s.n - cy * cy, b = s.sxy / s.n - cx * cy;
    const tr = a + c, det = a * c - b * b;
    const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
    const l1 = tr / 2 + disc, l2 = tr / 2 - disc;
    if (l2 <= 0) return;
    let R1 = 2 * Math.sqrt(l1), R2 = 2 * Math.sqrt(l2);
    // keep the area: scale radii so the ellipse holds as many pixels as the shape
    const f = Math.sqrt(s.n / (Math.PI * R1 * R2));
    R1 *= f; R2 *= f;
    // a near-circle becomes a true circle
    if (R2 / R1 > 0.94) R1 = R2 = Math.sqrt(R1 * R2);
    const th = 0.5 * Math.atan2(2 * b, a - c);
    const ct = Math.cos(th), st = Math.sin(th);
    const pad = Math.ceil(Math.max(R1, R2)) + 2;
    const X0 = Math.max(0, Math.floor(cx - pad)), X1 = Math.min(w - 1, Math.ceil(cx + pad));
    const Y0 = Math.max(0, Math.floor(cy - pad)), Y1 = Math.min(h - 1, Math.ceil(cy + pad));
    const inE = (x: number, y: number) => {
      const dx = x - cx, dy = y - cy;
      const u = dx * ct + dy * st, v = -dx * st + dy * ct;
      return (u * u) / (R1 * R1) + (v * v) / (R2 * R2) <= 1;
    };
    let inter = 0, uni = 0;
    for (let y = Y0; y <= Y1; y++)
      for (let x = X0; x <= X1; x++) {
        const A = lab[y * w + x] === L && core[y * w + x] === 1, B = inE(x, y);
        if (A && B) inter++;
        if (A || B) uni++;
      }
    if (uni === 0 || inter / uni < iouMin) return;
    for (let i = 0; i < w * h; i++) if (lab[i] === L) out.d[i] = 0;
    for (let y = Y0; y <= Y1; y++)
      for (let x = X0; x <= X1; x++) if (inE(x, y)) out.d[y * w + x] = 1;
  });
  return out;
}

/** Snap the enclosed gaps inside a mask (like the inside of a ring) to clean circles and ovals. */
export function snapHoles(m: Mask, minPx = 200): Mask {
  const { w, h } = m;
  const inv: Mask = { w, h, d: new Uint8Array(m.d.length) };
  for (let i = 0; i < inv.d.length; i++) inv.d[i] = m.d[i] ? 0 : 1;
  const { lab } = components(inv);
  const edge = new Set<number>();
  for (let x = 0; x < w; x++) edge.add(lab[x]), edge.add(lab[(h - 1) * w + x]);
  for (let y = 0; y < h; y++) edge.add(lab[y * w]), edge.add(lab[y * w + w - 1]);
  for (let i = 0; i < inv.d.length; i++) if (edge.has(lab[i])) inv.d[i] = 0;
  // judge each gap by its outer edge, with anything sitting inside it (a tree in a ring) filled in
  const full = floodOutside(inv);
  const snapped = snapEllipses(full, minPx);
  const out: Mask = { w, h, d: new Uint8Array(m.d) };
  for (let i = 0; i < out.d.length; i++) {
    if (full.d[i] && !snapped.d[i]) out.d[i] = 1; // bump poking into the ring
    else if (snapped.d[i] && !full.d[i]) out.d[i] = 0; // dent in the clean circle
  }
  return out;
}

function floodOutside(closed: Mask): Mask {
  const { w, h } = closed;
  const n = w * h;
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
  const d = new Uint8Array(n);
  for (let i = 0; i < n; i++) d[i] = outside[i] ? 0 : 1;
  return { w, h, d };
}

/** Label of the region at a normalized point, searching a few px around it. */
function regionAt(lab: Int32Array, w: number, h: number, [u, v]: Pt, reach = 12): number {
  const x = Math.round(u * w), y = Math.round(v * h);
  for (let r = 0; r < reach; r++)
    for (let dy = -r; dy <= r; dy++)
      for (let dx = -r; dx <= r; dx++) {
        const xx = x + dx, yy = y + dy;
        if (xx >= 0 && yy >= 0 && xx < w && yy < h && lab[yy * w + xx] >= 0) return lab[yy * w + xx];
      }
  return -1;
}

/** Closed Catmull-Rom curve through control points, sampled. */
export function splinePoints(ctrl: Pt[], perSeg = 12): Pt[] {
  const n = ctrl.length;
  if (n < 3) return ctrl.slice();
  const out: Pt[] = [];
  for (let i = 0; i < n; i++) {
    const p0 = ctrl[(i - 1 + n) % n], p1 = ctrl[i], p2 = ctrl[(i + 1) % n], p3 = ctrl[(i + 2) % n];
    for (let k = 0; k < perSeg; k++) {
      const t = k / perSeg, t2 = t * t, t3 = t2 * t;
      out.push([
        0.5 * (2 * p1[0] + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
        0.5 * (2 * p1[1] + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
      ]);
    }
  }
  return out;
}

/** Fill closed curves (normalized control points) into a mask, even-odd. */
export function rasterCurves(curves: Pt[][], w: number, h: number): Mask {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const g = c.getContext('2d', { willReadFrequently: true })!;
  g.fillStyle = '#000';
  g.beginPath();
  for (const ctrl of curves) {
    const pts = splinePoints(ctrl);
    pts.forEach(([u, v], i) => (i ? g.lineTo(u * w, v * h) : g.moveTo(u * w, v * h)));
    g.closePath();
  }
  g.fill('evenodd');
  const a = g.getImageData(0, 0, w, h).data;
  const d = new Uint8Array(w * h);
  for (let i = 0; i < d.length; i++) d[i] = a[i * 4 + 3] > 127 ? 1 : 0;
  return { w, h, d };
}

/** Editable control points for a mask's outlines (normalized), largest first. */
export function maskToControls(m: Mask, maxPts = 48): Pt[][] {
  const loops = contours(m)
    .map((l) => ({ l, a: Math.abs(loopArea(l)) }))
    .filter((o) => o.a > m.w * m.h * 0.0004)
    .sort((x, y) => y.a - x.a)
    .slice(0, 12);
  return loops.map(({ l }) => {
    let tol = Math.max(1.5, Math.max(m.w, m.h) * 0.004);
    let s = simplifyLoop(l, tol);
    while (s.length > maxPts) {
      tol *= 1.4;
      s = simplifyLoop(l, tol);
    }
    // drop points crowded together so each handle can be grabbed
    const gap = Math.max(m.w, m.h) * 0.025;
    const kept: Pt[] = [];
    for (const q of s) {
      const last = kept[kept.length - 1];
      if (!last || Math.hypot(q[0] - last[0], q[1] - last[1]) >= gap) kept.push(q);
    }
    while (kept.length > 3 && Math.hypot(kept[0][0] - kept[kept.length - 1][0], kept[0][1] - kept[kept.length - 1][1]) < gap) kept.pop();
    return (kept.length >= 3 ? kept : s).map(([x, y]) => [x / m.w, y / m.h] as Pt);
  });
}

export function buildDesign(flat: Gray, p: DesignParams): Design {
  const { w, h } = flat;
  const n = w * h;
  const ink: Mask = { w, h, d: new Uint8Array(n) };
  const border = Math.round(Math.max(w, h) * 0.012);
  for (let y = border; y < h - border; y++)
    for (let x = border; x < w - border; x++) {
      const i = y * w + x;
      ink.d[i] = flat.d[i] < p.threshold ? 1 : 0;
    }
  if (p.speck > 0) {
    const { lab, sizes } = components(ink);
    for (let i = 0; i < n; i++) if (lab[i] >= 0 && sizes[lab[i]] < p.speck) ink.d[i] = 0;
  }
  // coloured-in areas: ink much wider than a pen line
  // patchy colouring is bridged first, so streaks and missed specks read as one solid area
  const patch = Math.max(2, Math.max(w, h) * 0.004);
  const inkC = erode(dilate(ink, patch), patch);
  const inkEdt = edt((() => { const z = new Uint8Array(n); for (let i = 0; i < n; i++) z[i] = inkC.d[i] ? 0 : 1; return z; })(), w, h);
  const fillR = Math.max(w, h) * 0.011;
  const core: Mask = { w, h, d: new Uint8Array(n) };
  for (let i = 0; i < n; i++) core.d[i] = inkEdt[i] >= fillR ? 1 : 0;
  const filled = dilate(core, fillR + 1);
  for (let i = 0; i < n; i++) filled.d[i] = filled.d[i] && inkC.d[i] ? 1 : 0;
  // fill small unpainted islands left inside a coloured area
  {
    const gapsIn: Mask = { w, h, d: new Uint8Array(n) };
    for (let i = 0; i < n; i++) gapsIn.d[i] = filled.d[i] ? 0 : 1;
    const { lab, sizes } = components(gapsIn);
    const small = fillR * fillR * 6;
    for (let i = 0; i < n; i++) if (lab[i] >= 0 && sizes[lab[i]] < small) filled.d[i] = 1;
    for (let i = 0; i < n; i++) if (filled.d[i]) ink.d[i] = 1;
  }
  // stroke width estimate = 2 * area / perimeter, over pen lines only
  let area = 0, per = 0;
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (!ink.d[i] || filled.d[i]) continue;
      area++;
      if (!ink.d[i - 1] || !ink.d[i + 1] || !ink.d[i - w] || !ink.d[i + w]) per++;
    }
  const strokePx = area ? Math.max(1, (2 * area) / Math.max(1, per)) : 2;

  // close gaps, then flood the outside from the border. If the outline still encloses
  // nothing (the piece is just its own pen lines), close bigger gaps automatically.
  let gap = p.gapFill;
  const closedSmall = gap > 0 ? erode(dilate(ink, gap), gap) : ink;
  let closed = closedSmall;
  let outer = floodOutside(closed);
  const maxGap = Math.max(w, h) * 0.05;
  // the outline is closed when no sizeable part of the piece is just bare pen line
  const enclosedEnough = (o: Mask) => {
    const { lab, sizes } = components(o);
    const inkIn = sizes.map(() => 0);
    let tot = 0;
    let inkAll = 0;
    for (let i = 0; i < n; i++) if (lab[i] >= 0) { tot++; if (ink.d[i]) { inkAll++; if (!filled.d[i]) inkIn[lab[i]]++; } }
    if (tot < inkAll * 1.05 + area * 1.2) return false;
    let bare = 0;
    sizes.forEach((s, L) => { if (inkIn[L] > s * 0.6) bare += inkIn[L]; });
    return bare < area * 0.12;
  };
  while (area > 0 && !enclosedEnough(outer) && gap < maxGap) {
    gap = Math.min(maxGap, Math.max(gap * 1.6, gap + 3));
    closed = erode(dilate(ink, gap), gap);
    outer = floodOutside(closed);
  }
  // drop small separate pieces (< 4% of largest)
  {
    const { lab, sizes } = components(outer);
    const big = Math.max(0, ...sizes);
    for (let i = 0; i < n; i++) if (lab[i] >= 0 && sizes[lab[i]] < big * 0.04) outer.d[i] = 0;
  }
  outer = smoothMask(dilate(erode(outer, 1), 1), p.smoothPx);
  if (p.snap) outer = snapHoles(snapEllipses(outer, 400, 0.93, Math.max(2, Math.round(Math.max(w, h) * 0.006))));
  if (p.editOuter?.length) outer = rasterCurves(p.editOuter, w, h);

  // closed areas inside the piece
  const open: Mask = { w, h, d: new Uint8Array(n) };
  // inner areas use only the user's gap setting, so a big automatic outline fix can't split them
  for (let i = 0; i < n; i++) open.d[i] = outer.d[i] && !closedSmall.d[i] ? 1 : 0;
  const { lab: regions, sizes: rsizes } = components(open);
  let bg = -1;
  rsizes.forEach((s, i) => (bg < 0 || s > rsizes[bg] ? (bg = i) : 0));
  const minRegion = Math.max(30, strokePx * strokePx * 4);
  const state: number[] = rsizes.map((s, i) => (p.autoFill && i !== bg && s >= minRegion ? 1 : 0)); // 1 raised, 0 flat, 2 hole
  for (const pt of p.tapFlat) { const L = regionAt(regions, w, h, pt); if (L >= 0) state[L] = 0; }
  for (const pt of p.tapRaise) { const L = regionAt(regions, w, h, pt); if (L >= 0) state[L] = 1; }
  for (const pt of p.tapSink ?? []) { const L = regionAt(regions, w, h, pt); if (L >= 0) state[L] = 3; }
  let tapRegions = 0;
  for (const pt of p.tapHoles) { const L = regionAt(regions, w, h, pt); if (L >= 0) { state[L] = 2; tapRegions++; } }

  // holes: tapped areas grown to the middle of the surrounding pen line, plus round holes
  let holes: Mask = { w, h, d: new Uint8Array(n) };
  for (let i = 0; i < n; i++) if (regions[i] >= 0 && state[regions[i]] === 2) holes.d[i] = 1;
  if (tapRegions) {
    holes = smoothMask(holes, p.smoothPx);
    if (p.snap) holes = snapEllipses(holes);
    const g = dilate(holes, strokePx * 0.5);
    for (let i = 0; i < n; i++) holes.d[i] = g.d[i] && outer.d[i] ? 1 : 0;
  }
  for (const rh of p.roundHoles) {
    const cx = rh.c[0] * w, cy = rh.c[1] * h, r2 = rh.rPx * rh.rPx;
    const r = Math.ceil(rh.rPx);
    for (let y = Math.max(0, Math.floor(cy - r)); y <= Math.min(h - 1, Math.ceil(cy + r)); y++)
      for (let x = Math.max(0, Math.floor(cx - r)); x <= Math.min(w - 1, Math.ceil(cx + r)); x++)
        if ((x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= r2 && outer.d[y * w + x]) holes.d[y * w + x] = 1;
  }

  const solid: Mask = { w, h, d: new Uint8Array(n) };
  for (let i = 0; i < n; i++) solid.d[i] = outer.d[i] && !holes.d[i] ? 1 : 0;

  // raised shapes: each raised area takes in the pen line around it, so the drawn object stands up whole
  let raised: Mask = { w, h, d: new Uint8Array(n) };
  let sunk: Mask = { w, h, d: new Uint8Array(n) };
  for (let i = 0; i < n; i++) if (regions[i] >= 0 && (state[regions[i]] === 1 || state[regions[i]] === 3)) raised.d[i] = 1;
  for (let i = 0; i < n; i++) if (regions[i] >= 0 && state[regions[i]] === 3) sunk.d[i] = 1;
  if (p.snap) raised = snapEllipses(raised);
  raised = smoothMask(dilate(raised, strokePx * 1.0 + 0.5), p.smoothPx * 0.6);
  sunk = smoothMask(dilate(sunk, strokePx * 1.0 + 0.5), p.smoothPx * 0.6);
  if ((p.fillMode ?? 'raised') === 'raised') for (let i = 0; i < n; i++) if (filled.d[i] && outer.d[i] && !holes.d[i]) raised.d[i] = 1;
  // a tap right on a coloured or inked area raises (or flattens) that whole area
  const onInk = (pt: Pt) => {
    const x = Math.round(pt[0] * w), y = Math.round(pt[1] * h);
    return x >= 0 && y >= 0 && x < w && y < h && closedSmall.d[y * w + x] ? y * w + x : -1;
  };
  const tapSink = p.tapSink ?? [];
  if ([...p.tapRaise, ...p.tapFlat, ...tapSink].some((q) => onInk(q) >= 0)) {
    const area = erode(dilate(closedSmall, patch * 1.5), patch * 1.5);
    const { lab } = components(area);
    const lr = new Set<number>(), lf = new Set<number>();
    for (const q of p.tapRaise) { const i = onInk(q); if (i >= 0 && lab[i] >= 0) lr.add(lab[i]); }
    for (const q of p.tapFlat) { const i = onInk(q); if (i >= 0 && lab[i] >= 0) lf.add(lab[i]); }
    const ls = new Set<number>();
    for (const q of tapSink) { const i = onInk(q); if (i >= 0 && lab[i] >= 0) ls.add(lab[i]); }
    for (let i = 0; i < n; i++) {
      if (lab[i] < 0 || !outer.d[i] || holes.d[i]) continue;
      if (ls.has(lab[i])) (raised.d[i] = 1), (sunk.d[i] = 1);
      else if (lr.has(lab[i])) (raised.d[i] = 1), (sunk.d[i] = 0);
      else if (lf.has(lab[i])) (raised.d[i] = 0), (sunk.d[i] = 0);
    }
  }
  raised = erode(dilate(raised, patch * 3), patch * 3); // close small notches between raised parts
  if (p.snap) raised = snapHoles(raised);
  for (let i = 0; i < n; i++) if (!raised.d[i]) sunk.d[i] = 0;
  if (p.editRaised) raised = p.editRaised.length ? rasterCurves(p.editRaised, w, h) : { w, h, d: new Uint8Array(n) };

  const outsideOuter = new Uint8Array(n);
  for (let i = 0; i < n; i++) outsideOuter[i] = outer.d[i] ? 0 : 1;
  const distOuter = edt(outsideOuter, w, h);
  const notSolid = new Uint8Array(n);
  for (let i = 0; i < n; i++) notSolid[i] = solid.d[i] ? 0 : 1;
  const distEdge = edt(notSolid, w, h);
  // keep raised shapes off the outline rim and out of holes
  for (let i = 0; i < n; i++) if (raised.d[i] && (!solid.d[i] || distEdge[i] <= strokePx * 0.5 + p.rimPx * 0.5)) raised.d[i] = 0;
  const notRaised = new Uint8Array(n);
  for (let i = 0; i < n; i++) notRaised[i] = raised.d[i] ? 0 : 1;
  const distInRaised = edt(notRaised, w, h);
  const outsideRaisedDist = edt(raised.d, w, h);

  // inner lines: ink inside the piece, away from the outline, and not the pen line that bounds a raised shape
  let lines: Mask = { w, h, d: new Uint8Array(n) };
  for (let i = 0; i < n; i++) lines.d[i] = ink.d[i] && solid.d[i] ? 1 : 0;
  lines = smoothMask(lines, Math.min(p.smoothPx, strokePx * 0.45));
  // widen only the parts of the pen lines that are thinner than the thinnest line the mode allows
  let autoBoost = 0;
  if (p.minLinePx && p.minLinePx > 1.5) {
    const r = p.minLinePx / 2;
    const opened = dilate(erode(lines, r * 0.8), r * 0.8 + 0.5);
    const thin: Mask = { w, h, d: new Uint8Array(n) };
    let any = 0;
    for (let i = 0; i < n; i++) if (lines.d[i] && !opened.d[i]) (thin.d[i] = 1), any++;
    if (any) {
      const g = dilate(thin, r * 0.75);
      for (let i = 0; i < n; i++) if (g.d[i] && solid.d[i]) lines.d[i] = 1;
      autoBoost = r * 0.75;
    }
  }
  const boost = autoBoost + p.lineBoost;
  if (p.lineBoost > 0) lines = dilate(lines, p.lineBoost);
  else if (p.lineBoost < 0) lines = erode(lines, -p.lineBoost);
  const keep = strokePx * 1.0 + p.rimPx;
  const band = strokePx * 1.2 + p.rimPx * 0.5;
  for (let i = 0; i < n; i++) {
    if (!lines.d[i]) continue;
    if (distEdge[i] <= keep) lines.d[i] = 0;
    else if (raised.d[i] ? distInRaised[i] <= band : outsideRaisedDist[i] <= band) lines.d[i] = 0;
  }
  if ((p.fillMode ?? 'raised') !== 'cut') {
    const f = dilate(filled, 1.5);
    for (let i = 0; i < n; i++) if (f.d[i]) lines.d[i] = 0;
  }
  {
    const { lab, sizes } = components(lines);
    const minN = Math.max(6, strokePx * strokePx * 2);
    for (let i = 0; i < n; i++) if (lab[i] >= 0 && sizes[lab[i]] < minN) lines.d[i] = 0;
  }

  let x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if (outer.d[y * w + x]) {
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
  if (x1 < 0) (x0 = 0), (y0 = 0), (x1 = w - 1), (y1 = h - 1);
  return {
    w, h, ink, solid, lines, raised, filled, sunk, holes, outer, regions, strokePx, gapUsed: gap, lineBoostUsed: boost,
    bbox: { x0, y0, x1: x1 + 1, y1: y1 + 1 }, distOuter, tapRegions,
  };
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
export function contours(m: Mask, field?: Float32Array): Pt[][] {
  const { w, h, d } = m;
  const W = w + 2,
    H = h + 2;
  // with a soft field (0..1), points sit where it crosses 0.5, so the outline follows smooth curves, not pixel steps
  const fv = (x: number, y: number) => (x < 1 || y < 1 || x > w || y > h ? 0 : field![(y - 1) * w + (x - 1)]);
  const at = field
    ? (x: number, y: number) => (fv(x, y) >= 0.5 ? 1 : 0)
    : (x: number, y: number) => (x < 1 || y < 1 || x > w || y > h ? 0 : d[(y - 1) * w + (x - 1)]);
  // edge points keyed by edge id; segments link edge -> edge
  const next = new Map<number, number>();
  const ptOf = (key: number): Pt => {
    const horiz = key % 2 === 0;
    const k = Math.floor(key / 2);
    const x = k % (W + 1),
      y = Math.floor(k / (W + 1));
    // horizontal edge between (x,y)-(x+1,y) in grid-of-samples space
    if (!field) return horiz ? [x, y - 0.5] : [x - 0.5, y];
    // a horizontal key runs from sample (x,y) to (x+1,y), a vertical one from (x,y) to (x,y+1);
    // points are reported half a sample up-left, like the pixel-edge points above
    if (horiz) {
      const a = fv(x, y), b = fv(x + 1, y);
      const t = Math.abs(b - a) > 1e-6 ? Math.max(0, Math.min(1, (0.5 - a) / (b - a))) : 0.5;
      return [x + t - 0.5, y - 0.5];
    }
    const a = fv(x, y), b = fv(x, y + 1);
    const t = Math.abs(b - a) > 1e-6 ? Math.max(0, Math.min(1, (0.5 - a) / (b - a))) : 0.5;
    return [x - 0.5, y + t - 0.5];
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
function blurField(a: Float32Array, w: number, h: number, r: number): Float32Array {
  const t = new Float32Array(a.length);
  let s = new Float32Array(a);
  for (let p = 0; p < 2; p++) {
    for (let y = 0; y < h; y++) {
      let acc = 0, c = 0;
      for (let x = -r; x < w; x++) {
        if (x + r < w) (acc += s[y * w + x + r]), c++;
        if (x - r - 1 >= 0) (acc -= s[y * w + x - r - 1]), c--;
        if (x >= 0) t[y * w + x] = acc / c;
      }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0, c = 0;
      for (let y = -r; y < h; y++) {
        if (y + r < h) (acc += t[(y + r) * w + x]), c++;
        if (y - r - 1 >= 0) (acc -= t[(y - r - 1) * w + x]), c--;
        if (y >= 0) s[y * w + x] = acc / c;
      }
    }
  }
  return s;
}

/**
 * Pixel outlines turned into smooth curves, in pixel coordinates (pixel i's centre is at i).
 * The staircase is resampled evenly, then smoothed without shrinking (Taubin), so edges come out
 * like a vector drawing instead of following the pixel grid.
 */
export function smoothLoops(m: Mask, strength = 1): Pt[][] {
  const out: Pt[][] = [];
  // trace where a softened copy of the mask crosses half-way: this already irons out the pixel steps
  let field: Float32Array | undefined;
  if (strength > 0) {
    const f = new Float32Array(m.d.length);
    for (let i = 0; i < f.length; i++) f[i] = m.d[i];
    field = blurField(f, m.w, m.h, Math.max(1, Math.round(strength * 0.8)));
  }
  for (const raw of contours(m, field)) {
    // contour points are reported half a pixel off the pixel index: shift to pixel-centre coordinates
    let loop: Pt[] = raw.map(([x, y]) => [x - 0.5, y - 0.5] as Pt);
    // even spacing of about 1 px along the loop
    const per: number[] = [0];
    for (let i = 1; i <= loop.length; i++) {
      const a = loop[i - 1], b = loop[i % loop.length];
      per.push(per[i - 1] + Math.hypot(b[0] - a[0], b[1] - a[1]));
    }
    const len = per[per.length - 1];
    if (len < 6) continue;
    // stronger smoothing also samples the outline more coarsely, which irons out small wiggles
    const spacing = 1 + Math.max(0, strength - 1) * 0.5;
    const N = Math.max(8, Math.round(len / spacing));
    const rs: Pt[] = [];
    let j = 0;
    for (let k = 0; k < N; k++) {
      const t = (k / N) * len;
      while (per[j + 1] < t) j++;
      const a = loop[j], b = loop[(j + 1) % loop.length];
      const f = (t - per[j]) / Math.max(1e-9, per[j + 1] - per[j]);
      rs.push([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]);
    }
    loop = rs;
    // Taubin smoothing: shrink then grow, so curves smooth out without the shape getting smaller
    const iters = Math.round(Math.max(0, Math.min(80, 10 * strength * Math.min(1, len / (60 * spacing)))));
    const n = loop.length;
    let x = Float64Array.from(loop, (q) => q[0]), y = Float64Array.from(loop, (q) => q[1]);
    let nx = new Float64Array(n), ny = new Float64Array(n);
    for (let it = 0; it < iters * 2; it++) {
      const k = it % 2 === 0 ? 0.5 : -0.53;
      for (let i = 0; i < n; i++) {
        const a = (i + n - 1) % n, b = (i + 1) % n;
        nx[i] = x[i] + k * ((x[a] + x[b]) / 2 - x[i]);
        ny[i] = y[i] + k * ((y[a] + y[b]) / 2 - y[i]);
      }
      [x, nx] = [nx, x];
      [y, ny] = [ny, y];
    }
    out.push(Array.from(x, (v, i) => [v, y[i]] as Pt));
  }
  return out;
}

export function maskToPolygons(m: Mask, mmPerPx: number, cx: number, cy: number, tolPx = 0.6, strength = 1): Pt[][] {
  const out: Pt[][] = [];
  for (const loop of smoothLoops(m, strength)) {
    const s = simplifyLoop(loop, tolPx);
    if (s.length < 3 || Math.abs(loopArea(s)) < 2) continue;
    out.push(s.map(([x, y]) => [(x - cx) * mmPerPx, (cy - y) * mmPerPx] as Pt));
  }
  return out;
}

/**
 * Distance (px) from each pixel centre to the nearest of the given curves, exact within maxPx;
 * further away it falls back to the pixel distance in `far`.
 */
export function loopDistance(loops: Pt[][], w: number, h: number, maxPx: number, far: Float32Array): Float32Array {
  const out = new Float32Array(far);
  const R = Math.ceil(maxPx + 1.5);
  for (let i = 0; i < out.length; i++) if (out[i] <= R + 2) out[i] = R + 2;
  for (const l of loops) {
    for (let k = 0; k < l.length; k++) {
      const [ax, ay] = l[k], [bx, by] = l[(k + 1) % l.length];
      const dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy || 1e-12;
      const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - R)), x1 = Math.min(w - 1, Math.ceil(Math.max(ax, bx) + R));
      const y0 = Math.max(0, Math.floor(Math.min(ay, by) - R)), y1 = Math.min(h - 1, Math.ceil(Math.max(ay, by) + R));
      for (let y = y0; y <= y1; y++)
        for (let x = x0; x <= x1; x++) {
          const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / L2));
          const ex = x - ax - t * dx, ey = y - ay - t * dy;
          const d = Math.sqrt(ex * ex + ey * ey);
          const i = y * w + x;
          if (d < out[i]) out[i] = d;
        }
    }
  }
  // pixels the curves never came near keep their own distance
  for (let i = 0; i < out.length; i++) if (out[i] >= R + 2) out[i] = Math.max(far[i], R + 2);
  return out;
}
