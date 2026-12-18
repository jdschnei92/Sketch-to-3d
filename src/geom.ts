// Solid building with manifold-3d (WebAssembly): always watertight output.
import Module from 'manifold-3d';
import wasmUrl from 'manifold-3d/manifold.wasm?url';
import type { CrossSection as CS, Manifold as M } from 'manifold-3d';
import { components, Design, edt, loopDistance, Mask, maskToPolygons, Pt, smoothLoops } from './image';

type Wasm = Awaited<ReturnType<typeof Module>>;
let wasm: Wasm | null = null;

export async function initGeom(): Promise<void> {
  if (wasm) return;
  const w = await Module({ locateFile: () => wasmUrl });
  w.setup();
  wasm = w;
}

export interface ReliefParams {
  mode: 'cast' | 'print';
  widthMM: number; // finished width (before shrinkage scale-up)
  thickMM: number; // base plate total thickness
  lineDepthMM: number; // groove depth or ridge height, per face
  raisedMM: number; // height of filled raised shapes above the base
  style: 'dome' | 'flat' | 'sculpt'; // domed pillows, crisp flat steps, or sculpted relief
  sculptZ?: Float32Array | null; // sculpted style: height (mm) above the base top per design pixel
  sculptLines?: Mask | null; // sculpted style: the drawn lines to cut in
  bulgeMM: number; // dome height of the biggest shape
  bgBulge?: number; // how much the piece itself domes, as a share of bulgeMM
  depthMap?: Float32Array | null; // optional 0..1 extra height per design pixel (AI depth / shading)
  depthMM?: number; // how much the depth map adds at its highest
  edge?: 'square' | 'round' | 'full' | 'chamfer'; // outer edge profile (domed style)
  finishMM?: number; // final smoothing radius over the whole surface (domed style)
  edgeMM?: number; // round-over / chamfer size on the outer edge
  holeEdges?: boolean;
  edgeSmooth?: number; // how strongly outlines are smoothed into curves (1 = light) // give cut-through holes the same edge profile as the outside
  raised: boolean;
  backing?: 'outline' | 'plate'; // cut to the drawing's outline, or sit on a flat rectangle
  plateMM?: number; // rectangle plate thickness (per face when double-sided: total)
  plateMarginMM?: number; // border of plate around the design
  plateCornerMM?: number; // corner radius of the plate
  doubleSided: boolean;
  draftDeg: number;
  shrinkPct: number;
  minMetalMM: number;
}

export interface Built {
  solid: M;
  sizeX: number;
  sizeY: number;
  sizeZ: number;
  volume: number; // mm^3
  depthUsed: number;
  depthClamped: boolean;
  mmPerPx: number;
}

const track: { delete(): void }[] = [];
function t<T extends { delete(): void }>(o: T): T {
  track.push(o);
  return o;
}
function freeTracked(keep: unknown[]) {
  for (const o of track.splice(0)) if (!keep.includes(o)) o.delete();
}

/** Solid whose section is cs at zWide and cs offset inward by |dz|*tan(draft) at zNarrow. */
function drafted(cs: CS, zWide: number, zNarrow: number, draftDeg: number): M {
  const { Manifold } = wasm!;
  const H = Math.abs(zNarrow - zWide);
  const dir = Math.sign(zNarrow - zWide) || 1;
  const delta = H * Math.tan((draftDeg * Math.PI) / 180);
  const N = delta > 0.004 ? Math.min(6, Math.max(2, Math.ceil(delta / 0.025))) : 1;
  const h = H / N;
  const parts: M[] = [];
  for (let k = 0; k < N; k++) {
    const sec = k === 0 ? cs : t(cs.offset((-delta * (k + 0.5)) / N, 'Miter', 2).simplify(0.005));
    if (sec.isEmpty()) break;
    const z0 = dir > 0 ? zWide + k * h : zWide - (k + 1) * h;
    parts.push(t(t(sec.extrude(h)).translate([0, 0, z0])));
  }
  return parts.length === 1 ? parts[0] : t(Manifold.union(parts));
}

export function buildSolid(d: Design, p: ReliefParams): Built {
  if (p.style === 'dome' || p.style === 'sculpt') return buildDomed(d, p);
  const { CrossSection, Manifold } = wasm!;
  const bw = d.bbox.x1 - d.bbox.x0;
  const mmPerPx = p.widthMM / Math.max(1, bw);
  const cx = (d.bbox.x0 + d.bbox.x1) / 2,
    cy = (d.bbox.y0 + d.bbox.y1) / 2;
  const tol = Math.max(0.15, Math.min(0.5, 0.015 / mmPerPx)); // the curves are already smooth: keep them close
  const S = t(CrossSection.evenOdd(maskToPolygons(d.solid, mmPerPx, cx, cy, tol, p.edgeSmooth ?? 1) as Pt[][]));
  const linesPoly = maskToPolygons(d.lines, mmPerPx, cx, cy, Math.min(tol, 0.7));
  const draft = p.mode === 'cast' ? p.draftDeg : 0;
  const T = Math.max(0.4, p.thickMM);

  // depth limit so the metal between grooves (or under a groove) stays thick enough
  let depth = Math.max(0, p.lineDepthMM);
  let clamped = false;
  if (!p.raised) {
    const maxD = p.doubleSided ? (T - p.minMetalMM) / 2 : T - p.minMetalMM;
    if (depth > maxD) {
      depth = Math.max(0, maxD);
      clamped = true;
    }
  }
  const zTop = p.doubleSided ? T / 2 : T;

  let body: M;
  if (p.doubleSided) {
    const half = drafted(S, 0, zTop, draft);
    body = t(Manifold.union(half, t(half.mirror([0, 0, 1]))));
  } else {
    body = drafted(S, 0, zTop, draft);
  }

  // raised shapes stand up from the base
  const zRaise = zTop + Math.max(0, p.raisedMM);
  let R: CS | null = null;
  const raisedPoly = maskToPolygons(d.raised, mmPerPx, cx, cy, tol, p.edgeSmooth ?? 1);
  if (raisedPoly.length && p.raisedMM > 0.01) {
    R = t(t(CrossSection.evenOdd(raisedPoly as Pt[][])).intersect(S));
    if (R.isEmpty()) R = null;
    else {
      const add = drafted(R, zTop - 0.05, zRaise, draft);
      body = t(body.add(add));
      if (p.doubleSided) body = t(body.add(t(add.mirror([0, 0, 1]))));
    }
  }

  if (linesPoly.length && depth > 0.01) {
    let L = t(CrossSection.evenOdd(linesPoly as Pt[][]));
    L = t(L.intersect(t(S.offset(-0.05, 'Miter', 2))));
    // lines on a raised shape work from its top surface; the rest from the base
    const parts: [CS, number][] = [];
    if (R) {
      parts.push([t(L.intersect(R)), zRaise]);
      parts.push([t(L.subtract(R)), zTop]);
    } else parts.push([L, zTop]);
    for (const [part, z] of parts) {
      if (part.isEmpty()) continue;
      if (p.raised) {
        const add = drafted(part, z - 0.05, z + depth, draft);
        body = t(body.add(add));
        if (p.doubleSided) body = t(body.add(t(add.mirror([0, 0, 1]))));
      } else {
        const cut = drafted(part, z + 0.05, z - depth, draft);
        body = t(body.subtract(cut));
        if (p.doubleSided) body = t(body.subtract(t(cut.mirror([0, 0, 1]))));
      }
    }
  }

  // outer round-over for the flat style: trim the body with a rounded envelope
  {
    // fully round: the half-round spans the whole height, raised shapes included
    let anyRaised = false;
    for (let i = 0; i < d.raised.d.length && !anyRaised; i++) if (d.raised.d[i]) anyRaised = true;
    const zRef = p.edge === 'full' && anyRaised ? zTop + Math.max(0, p.raisedMM) : zTop;
    const { r, drop, floor } = edgeProfile(p, zRef, Math.min(zTop * 0.5, p.doubleSided ? p.minMetalMM / 2 : p.minMetalMM));
    if (r > 0.05) {
      const n = d.w * d.h;
      const ze = new Float32Array(n).fill(zTop + 60);
      const de = smoothEdgeDist(d, mmPerPx, !!p.holeEdges, r, p.edgeSmooth ?? 1);
      const inset = 0;
      for (let i = 0; i < n; i++) {
        const dd = Math.max(0, de[i] - inset);
        if (dd < r) ze[i] = Math.max(floor, zRef - drop(dd));
      }
      const pad = 3;
      const dPad = { ...d, bbox: { x0: Math.max(0, d.bbox.x0 - pad), y0: Math.max(0, d.bbox.y0 - pad), x1: Math.min(d.w, d.bbox.x1 + pad), y1: Math.min(d.h, d.bbox.y1 + pad) } };
      const longest = Math.max(d.bbox.x1 - d.bbox.x0, d.bbox.y1 - d.bbox.y0);
      const step = Math.max(1, Math.round(Math.max(0.12 / mmPerPx, longest / 420)));
      let env = t(heightBlock(ze, dPad as Design, mmPerPx, cx, cy, step));
      env = p.doubleSided ? t(Manifold.union(env, t(env.mirror([0, 0, 1])))) : t(env.translate([0, 0, -1]));
      // the envelope only needs to bite near the rim: keep everything further in as it was
      body = t(body.intersect(env));
    }
  }

  if (p.backing === 'plate') body = addPlate(body, S, d, p, mmPerPx, cx, cy, tol, draft);
  const k = 1 + Math.max(0, p.shrinkPct) / 100;
  let solid = k !== 1 ? t(body.scale(k)) : body;
  // rest on the bed
  const bb = solid.boundingBox();
  solid = t(solid.translate([0, 0, -bb.min[2]]));
  freeTracked([solid]);
  const b2 = solid.boundingBox();
  return {
    solid,
    sizeX: b2.max[0] - b2.min[0],
    sizeY: b2.max[1] - b2.min[1],
    sizeZ: b2.max[2] - b2.min[2],
    volume: solid.volume(),
    depthUsed: depth,
    depthClamped: clamped,
    mmPerPx,
  };
}

/**
 * Put the finished relief on a flat rectangle plate (like a plaque) instead of cutting it to the outline.
 * One-sided: the plate is the flat back and the relief stands on it. Double-sided: the plate is the middle
 * and each face's relief stands on its own side. Cut-through holes go through the plate too.
 */
function addPlate(body: M, S: CS, d: Design, p: ReliefParams, mmPerPx: number, cx: number, cy: number, tol: number, draft: number): M {
  const { CrossSection, Manifold } = wasm!;
  const P = Math.max(0.4, p.plateMM ?? 2);
  const margin = Math.max(0, p.plateMarginMM ?? 5);
  const b = S.bounds();
  const w = b.max[0] - b.min[0] + 2 * margin, h = b.max[1] - b.min[1] + 2 * margin;
  const r = Math.min(Math.max(0, p.plateCornerMM ?? 0), w / 2 - 0.1, h / 2 - 0.1);
  let rect = t(CrossSection.square([w - 2 * r, h - 2 * r], true));
  if (r > 0.01) rect = t(rect.offset(r, 'Round', 2, 48));
  rect = t(rect.translate([(b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2]));
  const holePoly = maskToPolygons(d.holes, mmPerPx, cx, cy, tol, p.edgeSmooth ?? 1);
  const holes = holePoly.length ? t(CrossSection.evenOdd(holePoly as Pt[][])) : null;
  if (holes && !holes.isEmpty()) rect = t(rect.subtract(holes));
  const ov = 0.02; // overlap so the union is one solid
  if (!p.doubleSided) {
    const plate = drafted(rect, 0, P, draft);
    return t(Manifold.union(plate, t(body.translate([0, 0, P - ov]))));
  }
  const halfP = P / 2;
  const plateTop = drafted(rect, 0, halfP, draft);
  const plate = t(Manifold.union(plateTop, t(plateTop.mirror([0, 0, 1]))));
  const [top, bottom] = body.splitByPlane([0, 0, 1], 0);
  t(top);
  t(bottom);
  return t(Manifold.union([plate, t(top.translate([0, 0, halfP - ov])), t(bottom.translate([0, 0, -(halfP - ov)]))]));
}

/** Two flat-backed halves of a double-sided piece, laid side by side, flat faces down. */
export function splitHalves(b: Built, gap = 6): M {
  const { Manifold } = wasm!;
  const mid = b.sizeZ / 2;
  const centred = t(b.solid.translate([0, 0, -mid]));
  const [top, bottom] = centred.splitByPlane([0, 0, 1], 0);
  t(top);
  t(bottom);
  const flipped = t(bottom.mirror([0, 0, 1]));
  // lay them along the shorter side
  const alongX = b.sizeX <= b.sizeY;
  const off = (alongX ? b.sizeX : b.sizeY) / 2 + gap / 2;
  const a = t(top.translate(alongX ? [-off, 0, 0] : [0, off, 0]));
  const c = t(flipped.translate(alongX ? [off, 0, 0] : [0, -off, 0]));
  // mirror the back half so it reads the same way round when flipped onto the bed
  const out = Manifold.union(a, c);
  freeTracked([out]);
  return out;
}

export interface MeshData {
  pos: Float32Array; // xyz per vertex
  idx: Uint32Array; // triangles
}

export function meshOf(m: M): MeshData {
  const mesh = m.getMesh();
  const np = mesh.numProp;
  const nv = mesh.vertProperties.length / np;
  const pos = new Float32Array(nv * 3);
  for (let i = 0; i < nv; i++) {
    pos[i * 3] = mesh.vertProperties[i * np];
    pos[i * 3 + 1] = mesh.vertProperties[i * np + 1];
    pos[i * 3 + 2] = mesh.vertProperties[i * np + 2];
  }
  return { pos, idx: new Uint32Array(mesh.triVerts) };
}

export function freeSolid(m: M | null | undefined) {
  try {
    m?.delete();
  } catch {
    /* already freed */
  }
}


// ---------------- domed (contoured) relief ----------------

/** Height (mm above the base top) for every design pixel: pillows over shapes, grooves cut in. */
export function heightMap(d: Design, p: ReliefParams, mmPerPx: number, zTop: number): { z: Float32Array; depth: number; clamped: boolean } {
  const { w, h } = d;
  const n = w * h;
  const z = new Float32Array(n).fill(zTop);
  const sculpt = p.style === 'sculpt' && p.sculptZ && p.sculptZ.length === n;
  const minMetal = p.minMetalMM;
  if (sculpt) {
    for (let i = 0; i < n; i++) if (d.solid.d[i]) z[i] += p.sculptZ![i];
  } else {
  // shapes to dome: the raised shapes, or the whole piece when there are none
  let any = false;
  for (let i = 0; i < n; i++) if (d.raised.d[i]) { any = true; break; }
  const shapes = any ? d.raised : d.solid;
  const notShape = new Uint8Array(n);
  for (let i = 0; i < n; i++) notShape[i] = shapes.d[i] ? 0 : 1;
  const dist = edt(notShape, w, h);
  const { lab, sizes } = components(shapes);
  const R = sizes.map(() => 0);
  for (let i = 0; i < n; i++) if (lab[i] >= 0 && dist[i] > R[lab[i]]) R[lab[i]] = dist[i];
  const Rmax = Math.max(1, ...R);
  const H = Math.max(0, p.bulgeMM);
  const lip = Math.min(0.4, H * 0.15); // a small crisp step so each shape reads clearly
  const maxSink = Math.max(0, zTop - (p.doubleSided ? minMetal / 2 : minMetal));
  for (let i = 0; i < n; i++) {
    const L = lab[i];
    if (L < 0) continue;
    const r = Math.max(1, R[L]);
    const Hi = H * Math.max(0.35, Math.sqrt(r / Rmax));
    // height grows from the edge to the middle: steep at the edge, flat on top, no undercuts
    const t = Math.min(1, dist[i] / r);
    const f = 1 - (1 - t) * (1 - t);
    let dz = any ? lip + (Hi - lip) * f : Hi * f;
    if (d.sunk.d[i]) dz = -Math.min(maxSink, dz);
    z[i] += dz;
  }
  // the piece itself swells gently too, so a plain outline (a bell) becomes a dome
  if (any && p.bgBulge !== 0) {
    const notSolid = new Uint8Array(n);
    for (let i = 0; i < n; i++) notSolid[i] = d.solid.d[i] ? 0 : 1;
    const ds = edt(notSolid, w, h);
    const sl = components(d.solid);
    const Rs = sl.sizes.map(() => 0);
    for (let i = 0; i < n; i++) if (sl.lab[i] >= 0 && ds[i] > Rs[sl.lab[i]]) Rs[sl.lab[i]] = ds[i];
    const Hb = H * (p.bgBulge ?? 0.6);
    for (let i = 0; i < n; i++) {
      const L = sl.lab[i];
      if (L < 0) continue;
      const t = Math.min(1, ds[i] / Math.max(1, Rs[L]));
      z[i] += Hb * (1 - (1 - t) * (1 - t));
    }
  }
  // optional depth map (AI depth or shading) adds shape inside the piece
  if (p.depthMap && p.depthMM) for (let i = 0; i < n; i++) if (d.solid.d[i]) z[i] += p.depthMap[i] * p.depthMM;
  }
  // soften the pillows a touch so the dome has no pixel steps
  blurInPlace(z, w, h, 1);
  // pen lines: grooves (or ridges) following the surface
  let depth = Math.max(0, p.lineDepthMM);
  let clamped = false;
  const lineIdx: number[] = [];
  const lines = sculpt && p.sculptLines ? p.sculptLines : d.lines;
  for (let i = 0; i < n; i++) if (lines.d[i]) lineIdx.push(i);
  if (lineIdx.length && depth > 0.01) {
    const notLine = new Uint8Array(n);
    for (let i = 0; i < n; i++) notLine[i] = lines.d[i] ? 0 : 1;
    const dl = edt(notLine, w, h);
    const draft = p.mode === 'cast' ? p.draftDeg : 0;
    const wall = depth * Math.tan((draft * Math.PI) / 180) + mmPerPx * 0.7; // horizontal run of the groove wall
    const floor = p.doubleSided ? minMetal / 2 : minMetal;
    for (const i of lineIdx) {
      const k = Math.min(1, (dl[i] * mmPerPx) / wall);
      if (p.raised) z[i] += depth * k;
      else {
        const lim = Math.max(0, z[i] - floor);
        if (depth > lim) clamped = true;
        z[i] -= Math.min(depth, lim) * k;
      }
    }
    if (clamped) depth = Math.min(depth, zTop - floor);
  }
  // final smoothing pass: blur the finished surface inside the piece only
  const fr = Math.round((p.finishMM || 0) / mmPerPx);
  if (fr >= 1) {
    const m = new Float32Array(n), zm = new Float32Array(n);
    for (let i = 0; i < n; i++) if (d.solid.d[i]) (m[i] = 1), (zm[i] = z[i]);
    const r1 = Math.max(1, Math.round(fr * 0.6));
    for (let pass = 0; pass < 2; pass++) (boxBlurFast(zm, w, h, r1), boxBlurFast(m, w, h, r1));
    for (let i = 0; i < n; i++) if (d.solid.d[i] && m[i] > 1e-4) z[i] = zm[i] / m[i];
  }
  // outer edge profile: soften the rim where the face meets the side
  {
    const { r, drop, floor } = edgeProfile(p, zTop, Math.min(zTop * 0.5, p.doubleSided ? minMetal / 2 : minMetal));
    if (r > 0) {
      const de = smoothEdgeDist(d, mmPerPx, !!p.holeEdges, r, p.edgeSmooth ?? 1);
      const full = p.edge === 'full';
      const inset = 0;
      for (let i = 0; i < n; i++) {
        if (!d.solid.d[i]) {
          // just outside the pixels but maybe inside the smooth curve: match the edge height there
          z[i] = full ? floor : Math.max(floor, Math.min(z[i], zTop - drop(0)));
          continue;
        }
        const dd = Math.max(0, de[i] - inset);
        if (dd >= r) continue;
        z[i] = Math.max(Math.min(z[i], floor + 0.05), z[i] - drop(dd));
      }
    }
  }
  return { z, depth, clamped };
}

/** Size of the outer round-over and how far a point at distance dd from the edge drops. */
function edgeProfile(p: ReliefParams, zTop: number, floor: number) {
  const kind = p.edge || 'square';
  const room = Math.max(0, zTop - floor);
  const r = kind === 'square' ? 0 : kind === 'full' ? zTop : Math.min(room, Math.max(0, p.edgeMM ?? 0.6));
  const drop = (dd: number) => (dd >= r ? 0 : kind === 'chamfer' ? r - dd : r - Math.sqrt(Math.max(0, r * r - (r - dd) * (r - dd))));
  // fully round wraps the whole side: the faces meet at a thin seam, so no flat wall is left
  return { r, drop, floor: kind === 'full' ? 0.02 : floor };
}

/** Distance to the outer edge (and holes, if asked) in mm, measured to the smooth traced curves. */
function smoothEdgeDist(d: Design, mmPerPx: number, holes = false, maxMM = 3, strength = 1): Float32Array {
  const m = holes ? d.solid : d.outer;
  const notIn = new Uint8Array(d.w * d.h);
  for (let i = 0; i < notIn.length; i++) notIn[i] = m.d[i] ? 0 : 1;
  const far = edt(notIn, d.w, d.h);
  const a = loopDistance(smoothLoops(m, strength), d.w, d.h, maxMM / mmPerPx + 2, far);
  for (let i = 0; i < a.length; i++) a[i] *= mmPerPx;
  return a;
}

/** Box blur in place, sliding window (cost does not grow with r). */
function boxBlurFast(a: Float32Array, w: number, h: number, r: number) {
  const tmp = new Float32Array(a.length);
  for (let y = 0; y < h; y++) {
    let acc = 0, cnt = 0;
    const o = y * w;
    for (let x = -r; x < w; x++) {
      if (x + r < w) (acc += a[o + x + r]), cnt++;
      if (x - r - 1 >= 0) (acc -= a[o + x - r - 1]), cnt--;
      if (x >= 0) tmp[o + x] = acc / cnt;
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = 0, cnt = 0;
    for (let y = -r; y < h; y++) {
      if (y + r < h) (acc += tmp[(y + r) * w + x]), cnt++;
      if (y - r - 1 >= 0) (acc -= tmp[(y - r - 1) * w + x]), cnt--;
      if (y >= 0) a[y * w + x] = acc / cnt;
    }
  }
}

function blurInPlace(a: Float32Array, w: number, h: number, r: number) {
  const tmp = new Float32Array(a.length);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0, c = 0;
      for (let k = -r; k <= r; k++) {
        const xx = x + k;
        if (xx >= 0 && xx < w) (s += a[y * w + xx]), c++;
      }
      tmp[y * w + x] = s / c;
    }
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0, c = 0;
      for (let k = -r; k <= r; k++) {
        const yy = y + k;
        if (yy >= 0 && yy < h) (s += tmp[yy * w + x]), c++;
      }
      a[y * w + x] = s / c;
    }
}

/** Closed block whose top follows the height map, over the design's bounding box. */
function heightBlock(z: Float32Array, d: Design, mmPerPx: number, cx: number, cy: number, step: number): M {
  const { Manifold, Mesh } = wasm! as any;
  const { x0, y0, x1, y1 } = d.bbox;
  const gx0 = Math.max(0, x0 - step), gy0 = Math.max(0, y0 - step);
  const nx = Math.ceil((Math.min(d.w - 1, x1 + step) - gx0) / step) + 1;
  const ny = Math.ceil((Math.min(d.h - 1, y1 + step) - gy0) / step) + 1;
  const sample = (px: number, py: number) => {
    // max over the cell so thin peaks are kept; grooves use min so they are kept too
    const X = Math.min(d.w - 1, Math.max(0, Math.round(px))), Y = Math.min(d.h - 1, Math.max(0, Math.round(py)));
    return Math.max(0.05, z[Y * d.w + X]);
  };
  const nTop = nx * ny;
  const verts = new Float32Array((nTop + 1) * 3 + nTop * 0);
  const pos: number[] = [];
  for (let j = 0; j < ny; j++)
    for (let i = 0; i < nx; i++) {
      const px = gx0 + i * step, py = gy0 + j * step;
      pos.push((px - cx) * mmPerPx, (cy - py) * mmPerPx, sample(px, py));
    }
  // bottom: perimeter copies at z=0 plus a centre point
  const perim: number[] = [];
  for (let i = 0; i < nx; i++) perim.push(i);
  for (let j = 1; j < ny; j++) perim.push(j * nx + nx - 1);
  for (let i = nx - 2; i >= 0; i--) perim.push((ny - 1) * nx + i);
  for (let j = ny - 2; j >= 1; j--) perim.push(j * nx);
  const bottomStart = pos.length / 3;
  for (const v of perim) pos.push(pos[v * 3], pos[v * 3 + 1], 0);
  const centre = pos.length / 3;
  pos.push((pos[0] + pos[(nx - 1) * 3]) / 2, (pos[1] + pos[((ny - 1) * nx) * 3 + 1]) / 2, 0);
  void verts;
  const tri: number[] = [];
  // top surface: x grows right, y grows down in the grid but up in mm, so wind accordingly (normal +z)
  for (let j = 0; j < ny - 1; j++)
    for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i, b = a + 1, c = a + nx, e = c + 1;
      tri.push(a, c, b, b, c, e);
    }
  // walls and bottom
  const P = perim.length;
  for (let k = 0; k < P; k++) {
    const t0 = perim[k], t1 = perim[(k + 1) % P];
    const b0 = bottomStart + k, b1 = bottomStart + ((k + 1) % P);
    tri.push(t0, t1, b1, t0, b1, b0);
    tri.push(centre, b0, b1);
  }
  const mesh = new Mesh({ numProp: 3, vertProperties: new Float32Array(pos), triVerts: new Uint32Array(tri) });
  return new Manifold(mesh);
}

function buildDomed(d: Design, p: ReliefParams): Built {
  const { CrossSection, Manifold } = wasm!;
  const bw = d.bbox.x1 - d.bbox.x0;
  const mmPerPx = p.widthMM / Math.max(1, bw);
  const cx = (d.bbox.x0 + d.bbox.x1) / 2, cy = (d.bbox.y0 + d.bbox.y1) / 2;
  const tol = Math.max(0.15, Math.min(0.5, 0.015 / mmPerPx)); // the curves are already smooth: keep them close
  const S = t(CrossSection.evenOdd(maskToPolygons(d.solid, mmPerPx, cx, cy, tol, p.edgeSmooth ?? 1) as Pt[][]));
  const draft = p.mode === 'cast' ? p.draftDeg : 0;
  const T = Math.max(0.4, p.thickMM);
  const zTop = p.doubleSided ? T / 2 : T;
  const hm = heightMap(d, p, mmPerPx, zTop);
  let zmax = 0;
  for (let i = 0; i < hm.z.length; i++) if (d.solid.d[i] && hm.z[i] > zmax) zmax = hm.z[i];
  // grid step: about 0.15 mm, at most ~420 cells across
  const longest = Math.max(bw, d.bbox.y1 - d.bbox.y0);
  const step = Math.max(1, Math.round(Math.max(0.15 / mmPerPx, longest / 420)));
  const block = t(heightBlock(hm.z, d, mmPerPx, cx, cy, step));
  const prism = drafted(S, 0, zmax + 0.5, draft);
  let half = t(block.intersect(prism));
  half = t(half.simplify(0.01));
  let body = half;
  if (p.doubleSided) body = t(Manifold.union(half, t(half.mirror([0, 0, 1]))));
  if (p.backing === 'plate') body = addPlate(body, S, d, p, mmPerPx, cx, cy, tol, draft);
  const k = 1 + Math.max(0, p.shrinkPct) / 100;
  let solid = k !== 1 ? t(body.scale(k)) : body;
  const bb = solid.boundingBox();
  solid = t(solid.translate([0, 0, -bb.min[2]]));
  freeTracked([solid]);
  const b2 = solid.boundingBox();
  return {
    solid, sizeX: b2.max[0] - b2.min[0], sizeY: b2.max[1] - b2.min[1], sizeZ: b2.max[2] - b2.min[2],
    volume: solid.volume(), depthUsed: hm.depth, depthClamped: hm.clamped, mmPerPx,
  };
}
