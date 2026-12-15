// Solid building with manifold-3d (WebAssembly): always watertight output.
import Module from 'manifold-3d';
import wasmUrl from 'manifold-3d/manifold.wasm?url';
import type { CrossSection as CS, Manifold as M } from 'manifold-3d';
import { Design, maskToPolygons, Pt } from './image';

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
  raised: boolean;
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
  const { CrossSection, Manifold } = wasm!;
  const bw = d.bbox.x1 - d.bbox.x0;
  const mmPerPx = p.widthMM / Math.max(1, bw);
  const cx = (d.bbox.x0 + d.bbox.x1) / 2,
    cy = (d.bbox.y0 + d.bbox.y1) / 2;
  const tol = Math.max(0.5, Math.min(1.2, 0.05 / mmPerPx));
  const S = t(CrossSection.evenOdd(maskToPolygons(d.solid, mmPerPx, cx, cy, tol) as Pt[][]));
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
  const raisedPoly = maskToPolygons(d.raised, mmPerPx, cx, cy, tol);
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
