import './style.css';
import {
  autoThreshold, bitmapToImageData, buildDesign, components, Design, DesignParams, detectPaper, flatten,
  Gray, holeMargin, loadBitmap, maskToControls, Pt, splinePoints, thinFraction, warp, warpRGB,
} from './image';
import { sculptBase, SculptBase, sculptHeight, blur as sBlur } from './sculpt';
import { buildSolid, Built, freeSolid, initGeom, meshOf, ReliefParams, splitHalves } from './geom';
import { to3MF, toOBJ, toSTL } from './export';
import { Preview } from './preview';
import { sampleCanvas } from './sample';
import { aiDepth } from './ai';
import { aiShade, cleanUp, getKey, getModel, setKey, setModel, suggest } from './gemini';

declare const __APP_VERSION__: string;
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const IN = 25.4;

// ---------------- persisted settings ----------------
interface Settings {
  units: 'mm' | 'in';
  bed: [number, number, number];
  mode: 'cast' | 'print';
  widthMM: number;
  thickMM: number;
  depthMM: number;
  raisedMM: number;
  style: 'dome' | 'flat' | 'sculpt';
  bulgeMM: number;
  squashPct: number;
  foldsMM: number;
  bgBulgePct: number;
  aiOn: boolean;
  edge: 'square' | 'round' | 'full' | 'chamfer';
  finishMM: number;
  edgeMM: number;
  holeEdges: boolean;
  edgeSmooth: number;
  aiShadeOn: boolean;
  aiShadeMM: number;
  aiMM: number;
  shadeMM: number;
  raised: boolean;
  backing: 'outline' | 'plate';
  plateMM: number;
  plateMarginMM: number;
  plateCornerMM: number;
  doubleSided: boolean;
  draftDeg: number;
  shrinkPct: number;
  minMetalMM: number;
  minLineMM: number;
  fmt: 'stl' | 'obj' | '3mf';
  piece: 'whole' | 'halves';
}
const DEFAULTS: Settings = {
  units: 'mm', bed: [180, 180, 180], mode: 'cast', widthMM: 60, thickMM: 4, depthMM: 1, raisedMM: 1, style: 'sculpt', bulgeMM: 2.5, squashPct: 50, foldsMM: 0.8, bgBulgePct: 60, aiOn: false, edge: 'round', finishMM: 0.6, edgeMM: 0.6, holeEdges: true, edgeSmooth: 2, aiShadeOn: true, aiShadeMM: 2, aiMM: 2, shadeMM: 0, raised: false, backing: 'outline', plateMM: 2, plateMarginMM: 5, plateCornerMM: 2,
  doubleSided: true, draftDeg: 3, shrinkPct: 0, minMetalMM: 1.3, minLineMM: 0.8, fmt: 'stl', piece: 'whole',
};
const KEY = 'sketch-to-cast:v1';
let S: Settings = { ...DEFAULTS };
try {
  const raw = localStorage.getItem(KEY);
  if (raw) S = { ...DEFAULTS, ...JSON.parse(raw) };
} catch { /* storage unavailable */ }
const save = () => {
  try { localStorage.setItem(KEY, JSON.stringify(S)); } catch { /* ignore */ }
};

// ---------------- working state ----------------
let photo: ImageData | null = null;
let corners: Pt[] = [];
let flat: Gray | null = null;
let warped: Gray | null = null; // straightened image before lighting correction (keeps shading)
let warpedRGB: { w: number; h: number; data: Uint8ClampedArray } | null = null;
let origFlat: Gray | null = null;
let shadeMap: Float32Array | null = null; // Gemini height map (0..1) for the current drawing
let shadeFor: Gray | null = null; // the photo's own drawing while a cleaned-up version is in use
let design: Design | null = null;
const dp: DesignParams = {
  fillMode: 'raised', threshold: 0.6, gapFill: 5, speck: 60, lineBoost: 0, rimPx: 6, smoothPx: 4, snap: true, autoFill: true,
  tapHoles: [], tapRaise: [], tapFlat: [], tapSink: [], roundHoles: [],
};
let built: Built | null = null;
let preview: Preview | null = null;
let drawView: 'paper' | 'design' | 'edit' = 'design';
let editWhat: 'outer' | 'raised' = 'outer';
let editCtrl: Pt[][] = [];
const designImg = document.createElement('canvas');
let tool: 'look' | 'raise' | 'hole' | 'round' = 'look';
let roundDiaMM = 3;
let userBoost = 0; // px, from the Line width slider
let autoBoostPx = 0;

// ---------------- helpers ----------------
const toast = (msg: string, ms = 2600) => {
  const t = $('toast');
  t.textContent = msg;
  t.classList.add('on');
  clearTimeout((toast as any)._t);
  (toast as any)._t = setTimeout(() => t.classList.remove('on'), ms);
};
const uName = () => (S.units === 'mm' ? 'mm' : 'in');
const toU = (mm: number) => (S.units === 'mm' ? mm : mm / IN);
const fromU = (v: number) => (S.units === 'mm' ? v : v * IN);
const fmtU = (mm: number, dec?: number) => {
  const v = toU(mm);
  const d = dec ?? (S.units === 'mm' ? (v < 10 ? 2 : 1) : 3);
  return `${(+v.toFixed(d)).toString()} ${uName()}`;
};
const numVal = (id: string) => parseFloat(($(id) as HTMLInputElement).value);
const setNum = (id: string, mm: number) => {
  const v = toU(mm);
  ($(id) as HTMLInputElement).value = (+v.toFixed(S.units === 'mm' ? 2 : 3)).toString();
};
function debounce<T extends (...a: any[]) => void>(fn: T, ms: number) {
  let h: any;
  return (...a: Parameters<T>) => {
    clearTimeout(h);
    h = setTimeout(() => fn(...a), ms);
  };
}
const segSet = (id: string, attr: string, val: string) => {
  for (const b of $(id).querySelectorAll<HTMLButtonElement>('button')) b.classList.toggle('on', b.dataset[attr] === val);
};

// ---------------- steps ----------------
function go(step: 'photo' | 'drawing' | 'relief') {
  if (step !== 'photo' && !flat) {
    toast('Take or choose a photo first.');
    return;
  }
  for (const s of document.querySelectorAll('.screen')) s.classList.toggle('on', s.id === 's-' + step);
  segSet('steps', 'step', step);
  window.scrollTo({ top: 0 });
  if (step === 'drawing') requestAnimationFrame(drawStage);
  if (step === 'relief') {
    ensureAI();
    if (!preview) preview = new Preview($('viewer'));
    requestAnimationFrame(() => preview!.resize());
    rebuildSolid();
  }
}
$('steps').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (b?.dataset.step) go(b.dataset.step as any);
});

// ---------------- step 1: photo ----------------
async function useImage(src: Blob | HTMLCanvasElement) {
  try {
    toast('Reading photo…', 1500);
    const bmp = src instanceof Blob ? await loadBitmap(src) : src;
    photo = bitmapToImageData(bmp, 1800);
    corners = detectPaper(photo);
    dp.tapHoles = [];
    $("aiDesc").hidden = true;
    dp.tapRaise = [];
    dp.tapFlat = [];
    dp.tapSink = [];
    dp.roundHoles = [];
    dp.editOuter = null;
    dp.editRaised = null;
    processPaper(true);
    drawView = 'design';
    segSet('drawView', 'v', 'design');
    go('drawing');
    syncDrawView();
  } catch (err) {
    console.error(err);
    toast('Could not read that image. Try another photo.');
  }
}
for (const id of ['inCamera', 'inGallery']) {
  $(id).addEventListener('change', (e) => {
    const f = (e.target as HTMLInputElement).files?.[0];
    if (f) useImage(f);
    (e.target as HTMLInputElement).value = '';
  });
}
$('btnSample').addEventListener('click', () => useImage(sampleCanvas()));
// prompts for cleaning a drawing up in the free Gemini app before bringing it in
const PROMPTS: Record<string, string> = {
  btnCopyLines: 'Redraw this as black and white line art, coloring-book style: bold clean black outlines of even thickness, every shape closed, no shading, no grey, no texture, plain white background, one simple outer outline, nothing outside the outline. Keep my design and proportions the same.',
  btnCopyClay: 'Turn this drawing into a photo of a matte white clay bas-relief sculpture seen straight on: soft light from the top left, no shiny highlights, plain white background, same outline and proportions as my drawing.',
};
for (const id of Object.keys(PROMPTS))
  $(id).addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(PROMPTS[id]);
      toast('Prompt copied. Paste it into the Gemini app with your photo.');
    } catch {
      window.prompt('Copy this prompt:', PROMPTS[id]);
    }
  });

// in-app camera: opens the rear camera directly (some phones send a file input's camera request to the gallery)
let camStream: MediaStream | null = null;
function closeCam() {
  camStream?.getTracks().forEach((t) => t.stop());
  camStream = null;
  $('cam').hidden = true;
}
$('btnCamera').addEventListener('click', async () => {
  const md = navigator.mediaDevices;
  if (!md?.getUserMedia) return $('inCamera').click();
  try {
    camStream = await md.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 3840 }, height: { ideal: 2160 } },
    });
  } catch (err) {
    console.warn(err);
    const name = (err as Error).name;
    if (name === 'NotAllowedError') toast('Camera permission was refused. Allow it in the browser’s site settings, or use Choose from gallery.', 5000);
    else $('inCamera').click();
    return;
  }
  const v = $('camVideo') as HTMLVideoElement;
  v.srcObject = camStream;
  $('cam').hidden = false;
  try { await v.play(); } catch { /* autoplay muted should work */ }
  const track = camStream.getVideoTracks()[0];
  const caps = (track.getCapabilities?.() ?? {}) as any;
  $('camTorch').hidden = !caps.torch;
  try {
    if (caps.focusMode?.includes('continuous')) await track.applyConstraints({ advanced: [{ focusMode: 'continuous' } as any] });
  } catch { /* optional */ }
});
let torchOn = false;
$('camTorch').addEventListener('click', async () => {
  const track = camStream?.getVideoTracks()[0];
  if (!track) return;
  torchOn = !torchOn;
  try { await track.applyConstraints({ advanced: [{ torch: torchOn } as any] }); } catch { /* not supported */ }
});
$('camCancel').addEventListener('click', closeCam);
$('camShoot').addEventListener('click', async () => {
  const v = $('camVideo') as HTMLVideoElement;
  const track = camStream?.getVideoTracks()[0];
  let shot: Blob | HTMLCanvasElement | null = null;
  // a full-resolution still where the browser supports it
  const IC = (window as any).ImageCapture;
  if (IC && track) {
    try { shot = await new IC(track).takePhoto(); } catch { shot = null; }
  }
  if (!shot) {
    const c = document.createElement('canvas');
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext('2d')!.drawImage(v, 0, 0);
    shot = c;
  }
  closeCam();
  useImage(shot);
});

function processPaper(resetThreshold: boolean) {
  if (!photo) return;
  warped = warp(photo, corners);
  warpedRGB = null;
  flat = flatten(warped);
  origFlat = null;
  $('btnUnclean').hidden = true;
  design = null;
  dp.editOuter = null; // hand edits belong to the old straightening
  dp.editRaised = null;
  if (resetThreshold) {
    dp.threshold = autoThreshold(flat);
    ($('thr') as HTMLInputElement).value = String(dp.threshold);
  }
  rebuildDesign();
}

// ---------------- step 2: drawing ----------------
const cv = $('cv2') as HTMLCanvasElement;
const ctx = cv.getContext('2d')!;
let paperScale = 1;

function fitCanvas(w: number, h: number) {
  cv.width = w;
  cv.height = h;
  const maxW = $('stage2').clientWidth || 340;
  const maxH = window.innerHeight * 0.62;
  const s = Math.min(maxW / w, maxH / h);
  cv.style.width = `${Math.floor(w * s)}px`;
  cv.style.height = `${Math.floor(h * s)}px`;
}

function mmPerPx(): number {
  if (!design) return 0.1;
  return S.widthMM / Math.max(1, design.bbox.x1 - design.bbox.x0);
}

function rebuildDesign() {
  if (!flat) return;
  // rim of solid metal kept inside the outline, in px
  const prevMm = design ? mmPerPx() : S.widthMM / flat.w;
  const run = (m: number) => {
    dp.rimPx = Math.max(1, (S.mode === 'cast' ? 1.0 : 0.6) / m);
    // inner lines are widened to the thinnest line the mode allows, plus the user's own adjustment
    design = buildDesign(flat!, { ...dp, lineBoost: userBoost, minLinePx: S.minLineMM / m });
    autoBoostPx = design.lineBoostUsed - userBoost;
  };
  void prevMm;
  if (!design || design.w !== flat.w || design.h !== flat.h) design = buildDesign(flat, { ...dp, lineBoost: userBoost });
  const m0 = mmPerPx();
  run(m0);
  if (Math.abs(mmPerPx() - m0) > m0 * 0.03) run(mmPerPx()); // again if the outline (and so the scale) changed
  updateDrawLabels();
  syncReliefInputs();
  (window as any).__dbg = { design, thinFraction, autoBoostPx, userBoost, mm: mmPerPx() };
  drawStage();
  solidDirty = true;
}
const rebuildDesignSoon = debounce(rebuildDesign, 120);

function drawStage() {
  if (!$('s-drawing').classList.contains('on')) return;
  if (drawView === 'paper') drawPaper();
  else if (drawView === 'edit') drawEdit(true);
  else drawDesign();
}

function drawPaper() {
  if (!photo) return;
  const s = Math.min(1, 1000 / Math.max(photo.width, photo.height));
  paperScale = s;
  const w = Math.round(photo.width * s),
    h = Math.round(photo.height * s);
  fitCanvas(w, h);
  const tmp = document.createElement('canvas');
  tmp.width = photo.width;
  tmp.height = photo.height;
  tmp.getContext('2d')!.putImageData(photo, 0, 0);
  ctx.drawImage(tmp, 0, 0, w, h);
  ctx.fillStyle = '#0007';
  ctx.beginPath();
  ctx.rect(0, 0, w, h);
  const q = corners.map(([x, y]) => [x * s, y * s]);
  ctx.moveTo(q[0][0], q[0][1]);
  for (const p of [q[3], q[2], q[1]]) ctx.lineTo(p[0], p[1]);
  ctx.closePath();
  ctx.fill('evenodd');
  ctx.strokeStyle = '#e5532d';
  ctx.lineWidth = Math.max(2, w / 300);
  ctx.beginPath();
  q.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
  ctx.closePath();
  ctx.stroke();
  const r = cssToCanvas(18);
  for (const p of q) {
    ctx.beginPath();
    ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
    ctx.fillStyle = '#e5532dcc';
    ctx.fill();
    ctx.lineWidth = Math.max(2, r / 6);
    ctx.strokeStyle = '#fff';
    ctx.stroke();
  }
  $('hint2').textContent = 'Drag the corners onto the paper';
}

function cssToCanvas(px: number) {
  const rw = cv.getBoundingClientRect().width || cv.width;
  return (px * cv.width) / rw;
}

function drawDesign() {
  if (!design) return;
  const { w, h } = design;
  fitCanvas(w, h);
  const img = ctx.createImageData(w, h);
  const D = img.data;
  const sh = flat!.d;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x,
        j = i * 4;
      let r = 42, g = 50, b = 56;
      if (design.holes.d[i]) {
        if (((x + y) >> 2) & 1) (r = 229), (g = 83), (b = 45);
      } else if (design.lines.d[i]) (r = 58), (g = 65), (b = 72);
      else if (design.sunk.d[i]) {
        const t = 0.9 + 0.1 * sh[i];
        (r = 108 * t), (g = 115 * t), (b = 122 * t);
      } else if (design.raised.d[i]) {
        const t = 0.9 + 0.1 * sh[i];
        (r = 228 * t), (g = 231 * t), (b = 234 * t);
      } else if (design.solid.d[i]) {
        const t = 0.88 + 0.12 * sh[i];
        (r = 158 * t), (g = 164 * t), (b = 170 * t);
      } else if (design.ink.d[i]) (r = 90), (g = 98), (b = 105);
      D[j] = r; D[j + 1] = g; D[j + 2] = b; D[j + 3] = 255;
    }
  ctx.putImageData(img, 0, 0);
  designImg.width = w;
  designImg.height = h;
  designImg.getContext('2d')!.drawImage(cv, 0, 0);
  if (drawView === 'edit') return;
  const area = design.solid.d.reduce((a, v) => a + v, 0);
  let hint = '';
  if (area < w * h * 0.01) hint = 'No closed outline found. Try “Close outline gaps” or “Ink darkness”.';
  else if (tool === 'raise') hint = 'Tap an area: raised, then sunk in, then flat.';
  else if (tool === 'hole') hint = 'Tap a closed area to cut it through. Tap a hole again to fill it.';
  else if (tool === 'round') hint = 'Tap where a round hole should go. Tap it again to remove it.';
  else hint = `${fmtU(S.widthMM)} wide · lines ${design.lines.d.some((v) => v) ? 'found' : 'none found'}`;
  $('hint2').textContent = hint;
}

function updateDrawLabels() {
  const m = mmPerPx();
  $('thrOut').textContent = `${Math.round(dp.threshold * 100)}%`;
  $('gapOut').textContent = dp.gapFill ? fmtU(dp.gapFill * 2 * m) : 'off';
  $('boostOut').textContent =
    userBoost === 0 ? `at least ${fmtU(S.minLineMM)}` : `${userBoost > 0 ? '+' : '−'}${fmtU(Math.abs(userBoost) * 2 * m)}`;
  $('smoothOut').textContent = dp.smoothPx ? fmtU(dp.smoothPx * m) : 'off';
  $('speckOut').textContent = dp.speck ? `${dp.speck} px` : 'off';
  $('rdiaOut').textContent = fmtU(roundDiaMM);
}

function syncDrawView() {
  segSet('drawView', 'v', drawView);
  $('paperPanel').hidden = drawView !== 'paper';
  $('designPanel').hidden = drawView !== 'design';
  $('editPanel').hidden = drawView !== 'edit';
  if (drawView === 'edit') startEdit();
  drawStage();
}
$('drawView').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (!b?.dataset.v) return;
  if (drawView === 'paper' && b.dataset.v !== 'paper') processPaper(false);
  drawView = b.dataset.v as any;
  syncDrawView();
});
$('btnAuto').addEventListener('click', () => {
  if (!photo) return;
  corners = detectPaper(photo);
  drawStage();
});
$('btnWhole').addEventListener('click', () => {
  if (!photo) return;
  corners = [[0, 0], [photo.width, 0], [photo.width, photo.height], [0, photo.height]];
  drawStage();
});
$('btnCornersDone').addEventListener('click', () => {
  processPaper(false);
  drawView = 'design';
  syncDrawView();
});
$('tool2').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (!b?.dataset.t) return;
  tool = b.dataset.t as any;
  segSet('tool2', 't', tool);
  $('roundCtl').hidden = tool !== 'round';
  drawStage();
});

// ---------- outline editor ----------
function startEdit() {
  if (!design) return;
  segSet('editWhat', 'e', editWhat);
  const saved = editWhat === 'outer' ? dp.editOuter : dp.editRaised;
  editCtrl = saved ? saved.map((l) => l.map((p) => [...p] as Pt)) : maskToControls(editWhat === 'outer' ? design.outer : design.raised);
}
function drawEdit(full = false) {
  if (!design) return;
  if (full || designImg.width !== design.w) drawDesign();
  else {
    if (cv.width !== design.w) fitCanvas(design.w, design.h);
    ctx.drawImage(designImg, 0, 0);
  }
  ctx.fillStyle = '#0006';
  ctx.fillRect(0, 0, cv.width, cv.height);
  const W = cv.width, H = cv.height;
  const col = editWhat === 'outer' ? '#e5532d' : '#3fb6ff';
  ctx.lineWidth = cssToCanvas(2.5);
  ctx.strokeStyle = col;
  for (const loop of editCtrl) {
    const pts = splinePoints(loop);
    ctx.beginPath();
    pts.forEach(([u, v], i) => (i ? ctx.lineTo(u * W, v * H) : ctx.moveTo(u * W, v * H)));
    ctx.closePath();
    ctx.stroke();
  }
  const r = cssToCanvas(7);
  for (const loop of editCtrl)
    for (const [u, v] of loop) {
      ctx.beginPath();
      ctx.arc(u * W, v * H, r, 0, Math.PI * 2);
      ctx.fillStyle = '#fff';
      ctx.fill();
      ctx.lineWidth = cssToCanvas(2);
      ctx.strokeStyle = col;
      ctx.stroke();
    }
  $('hint2').textContent = editCtrl.length
    ? `${editCtrl.reduce((a, l) => a + l.length, 0)} points`
    : editWhat === 'raised' ? 'No raised shapes. Turn on “Fill closed shapes” or use Raise / flatten.' : 'No outline found.';
}
function commitEdit() {
  const copy = editCtrl.filter((l) => l.length >= 3).map((l) => l.map((p) => [...p] as Pt));
  if (editWhat === 'outer') dp.editOuter = copy;
  else dp.editRaised = copy;
  rebuildDesign();
}
$('editWhat').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (!b?.dataset.e) return;
  editWhat = b.dataset.e as any;
  startEdit();
  drawEdit();
});
$('btnEditReset').addEventListener('click', () => {
  if (editWhat === 'outer') dp.editOuter = null;
  else dp.editRaised = null;
  rebuildDesign();
  startEdit();
  drawEdit(true);
});
$('btnEditDone').addEventListener('click', () => {
  drawView = 'design';
  syncDrawView();
});
let editDrag: { li: number; pi: number } | null = null;
let holdTimer: any = null;
let downAt: [number, number] = [0, 0];
function editPointerDown(e: PointerEvent) {
  const [x, y] = canvasPt(e);
  const W = cv.width, H = cv.height;
  const grab = cssToCanvas(24);
  let best: { li: number; pi: number } | null = null, bd = Infinity;
  editCtrl.forEach((l, li) => l.forEach(([u, v], pi) => {
    const d = Math.hypot(u * W - x, v * H - y);
    if (d < bd) (bd = d), (best = { li, pi });
  }));
  downAt = [x, y];
  if (best && bd < grab) {
    editDrag = best;
    cv.setPointerCapture(e.pointerId);
    clearTimeout(holdTimer);
    const target = best as { li: number; pi: number };
    holdTimer = setTimeout(() => {
      const loop = editCtrl[target.li];
      if (loop.length > 3) {
        loop.splice(target.pi, 1);
        editDrag = null;
        drawEdit();
        commitEdit();
        toast('Point removed');
      }
    }, 550);
    return;
  }
  // tap near the curve: add a point there
  let ins: { li: number; at: number } | null = null, id = Infinity;
  editCtrl.forEach((l, li) => {
    const pts = splinePoints(l);
    pts.forEach(([u, v], k) => {
      const d = Math.hypot(u * W - x, v * H - y);
      if (d < id) (id = d), (ins = { li, at: Math.floor(k / 12) + 1 });
    });
  });
  if (ins && id < cssToCanvas(18)) {
    const t = ins as { li: number; at: number };
    editCtrl[t.li].splice(t.at, 0, [x / W, y / H]);
    editDrag = { li: t.li, pi: t.at };
    cv.setPointerCapture(e.pointerId);
    drawEdit();
  }
}
function editPointerMove(e: PointerEvent) {
  if (!editDrag) return;
  const [x, y] = canvasPt(e);
  if (Math.hypot(x - downAt[0], y - downAt[1]) > cssToCanvas(6)) clearTimeout(holdTimer);
  editCtrl[editDrag.li][editDrag.pi] = [Math.min(1, Math.max(0, x / cv.width)), Math.min(1, Math.max(0, y / cv.height))];
  drawEdit();
}
function editPointerUp() {
  clearTimeout(holdTimer);
  if (editDrag) {
    editDrag = null;
    commitEdit();
  }
}

// pointer handling on the stage canvas
let dragIdx = -1;
function canvasPt(e: PointerEvent): [number, number] {
  const r = cv.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * cv.width, ((e.clientY - r.top) / r.height) * cv.height];
}
cv.addEventListener('pointerdown', (e) => {
  if (drawView === 'edit') return editPointerDown(e);
  const [x, y] = canvasPt(e);
  if (drawView === 'paper') {
    const rr = cssToCanvas(34);
    let best = -1, bd = Infinity;
    corners.forEach(([cx, cy], i) => {
      const d = Math.hypot(cx * paperScale - x, cy * paperScale - y);
      if (d < bd) (bd = d), (best = i);
    });
    if (bd < rr) {
      dragIdx = best;
      cv.setPointerCapture(e.pointerId);
    }
    return;
  }
  if (!design || tool === 'look') return;
  const u = x / design.w, v = y / design.h;
  const px = Math.floor(x), py = Math.floor(y);
  if (px < 0 || py < 0 || px >= design.w || py >= design.h) return;
  const i = py * design.w + px;
  if (tool === 'raise') {
    if (!design.outer.d[i]) return toast('That spot is outside the piece.');
    const near = (p: Pt) => Math.hypot((p[0] - u) * design!.w, (p[1] - v) * design!.h) < 3;
    // each tap steps the area along: raised -> sunk -> flat -> raised
    const clear = () => {
      dp.tapRaise = dp.tapRaise.filter((p) => !near(p));
      dp.tapFlat = dp.tapFlat.filter((p) => !near(p));
      dp.tapSink = dp.tapSink!.filter((p) => !near(p));
    };
    clear();
    let msg: string;
    if (design.sunk.d[i]) (dp.tapFlat.push([u, v]), (msg = 'Flat'));
    else if (design.raised.d[i]) (dp.tapSink!.push([u, v]), (msg = 'Sunk in'));
    else (dp.tapRaise.push([u, v]), (msg = 'Raised'));
    rebuildDesign();
    toast(msg, 1200);
    return;
  }
  if (design.holes.d[i]) {
    const { lab } = components(design.holes);
    const L = lab[i];
    const inL = (p: Pt) => {
      const xx = Math.min(design!.w - 1, Math.max(0, Math.round(p[0] * design!.w)));
      const yy = Math.min(design!.h - 1, Math.max(0, Math.round(p[1] * design!.h)));
      return lab[yy * design!.w + xx] === L;
    };
    dp.tapHoles = dp.tapHoles.filter((p) => !inL(p));
    dp.roundHoles = dp.roundHoles.filter((r) => !inL(r.c));
    toast('Hole removed');
  } else if (!design.outer.d[i]) {
    toast('That spot is outside the piece.');
    return;
  } else if (tool === 'hole') {
    dp.tapHoles.push([u, v]);
  } else {
    dp.roundHoles.push({ c: [u, v], rPx: roundDiaMM / 2 / mmPerPx() });
  }
  rebuildDesign();
  if (tool === 'hole' && design && dp.tapHoles.length && design.tapRegions < dp.tapHoles.length) {
    dp.tapHoles.pop();
    rebuildDesign();
    toast('Tap inside an area enclosed by lines. Use Round hole for open areas.');
  }
});
cv.addEventListener('pointermove', (e) => {
  if (drawView === 'edit') return editPointerMove(e);
  if (dragIdx < 0 || !photo) return;
  const [x, y] = canvasPt(e);
  corners[dragIdx] = [
    Math.max(0, Math.min(photo.width, x / paperScale)),
    Math.max(0, Math.min(photo.height, y / paperScale)),
  ];
  drawPaper();
});
const endDrag = () => {
  dragIdx = -1;
  if (drawView === 'edit') editPointerUp();
};
cv.addEventListener('pointerup', endDrag);
cv.addEventListener('pointercancel', endDrag);

const bindRange = (id: string, apply: (v: number) => void) => {
  $(id).addEventListener('input', (e) => {
    apply(parseFloat((e.target as HTMLInputElement).value));
    updateDrawLabels();
    rebuildDesignSoon();
  });
};
bindRange('thr', (v) => (dp.threshold = v));
bindRange('gap', (v) => (dp.gapFill = v));
bindRange('boost', (v) => (userBoost = v));
bindRange('speck', (v) => (dp.speck = v));
bindRange('smooth', (v) => (dp.smoothPx = v));
$('fillMode').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (!b?.dataset.f) return;
  dp.fillMode = b.dataset.f as any;
  segSet('fillMode', 'f', dp.fillMode!);
  rebuildDesign();
});
for (const id of ['snap', 'autoFill'] as const)
  $(id).addEventListener('change', (e) => {
    dp[id] = (e.target as HTMLInputElement).checked;
    rebuildDesign();
  });
$('btnGoPaper').addEventListener('click', () => {
  drawView = 'paper';
  syncDrawView();
  window.scrollTo({ top: 0 });
});
$('btnGoEdit').addEventListener('click', () => {
  drawView = 'edit';
  syncDrawView();
  window.scrollTo({ top: 0 });
});
$('btnRoundTool').addEventListener('click', () => {
  tool = 'round';
  segSet('tool2', 't', '');
  $('roundCtl').hidden = false;
  drawStage();
  toast('Tap where the round hole should go');
});
$('btnClearHoles').addEventListener('click', () => {
  dp.tapRaise = [];
  dp.tapFlat = [];
  dp.tapSink = [];
  dp.tapHoles = [];
  dp.roundHoles = [];
  rebuildDesign();
});

$('btnToRelief').addEventListener('click', () => go('relief'));
window.addEventListener('resize', debounce(drawStage, 150));

// ---------------- step 3: relief ----------------
let solidDirty = true;
let building = false;
let queued = false;

function reliefParams(): ReliefParams {
  return {
    mode: S.mode, widthMM: S.widthMM, thickMM: S.thickMM, lineDepthMM: S.depthMM, raisedMM: S.raisedMM, style: S.style, bulgeMM: S.bulgeMM, bgBulge: S.bgBulgePct / 100, depthMap: extraHeight(), depthMM: 1, edge: S.edgeMM > 0 || S.edge === 'full' ? (S.edge === 'square' ? 'round' : S.edge) : 'square', edgeMM: S.edgeMM, holeEdges: S.holeEdges, edgeSmooth: S.edgeSmooth, finishMM: S.finishMM, raised: S.raised, backing: S.backing, plateMM: S.plateMM, plateMarginMM: S.plateMarginMM, plateCornerMM: S.plateCornerMM,
    doubleSided: S.doubleSided, draftDeg: S.draftDeg, shrinkPct: S.mode === 'cast' ? S.shrinkPct : 0,
    minMetalMM: S.minMetalMM,
  };
}

// ---- sculpted style: slow base once per drawing, fast height per slider move ----
let sculptCache: { design: Design; flat: Gray; depth: Float32Array | null; base: SculptBase } | null = null;
function getSculptBase(): SculptBase | null {
  if (!design || !flat || flat.w !== design.w || flat.h !== design.h) return null;
  const depth = S.aiOn && aiMap && aiFor === flat && S.aiMM > 0 ? aiMap : null;
  if (sculptCache && sculptCache.design === design && sculptCache.flat === flat && sculptCache.depth === depth) return sculptCache.base;
  // shading comes from the photo itself; a cleaned-up drawing has none, so it uses the clean lines
  const tone = !origFlat && warped && warped.w === flat.w && warped.h === flat.h ? warped : flat;
  const base = sculptBase(design, { flat, tone, depth });
  sculptCache = { design, flat, depth, base };
  return base;
}
function sculptZ(base: SculptBase): Float32Array {
  const z = sculptHeight(base, { heightMM: S.bulgeMM, squash: S.squashPct / 100, foldsMM: S.foldsMM, depthMM: S.aiMM });
  // Gemini AI shading, when made, adds its shape on top
  if (S.aiShadeOn && shadeMap && shadeFor === flat && S.aiShadeMM > 0 && shadeMap.length === z.length) {
    const d = base.design;
    const sm = sBlur(shadeMap, d.w, d.h, Math.max(1, Math.round(Math.max(d.w, d.h) * 0.008)));
    const k = S.aiShadeMM * (0.25 + 0.75 * S.squashPct / 100);
    for (let i = 0; i < z.length; i++) if (d.solid.d[i]) z[i] += sm[i] * k;
  }
  return z;
}

async function rebuildSolid() {
  if (!design) return;
  if (building) {
    queued = true;
    return;
  }
  building = true;
  $('busy').hidden = false;
  try {
    await initGeom();
    await new Promise((r) => setTimeout(r, 16));
    const rp = reliefParams();
    let d = design;
    if (S.style === 'sculpt') {
      const base = getSculptBase();
      if (base) {
        d = base.design;
        rp.sculptZ = sculptZ(base);
        rp.sculptLines = base.lines;
        rp.depthMap = null;
      }
    }
    const next = buildSolid(d, rp);
    freeSolid(built?.solid);
    built = next;
    preview?.setMesh(meshOf(built.solid));
    solidDirty = false;
    renderFacts();
  } catch (err) {
    console.error(err);
    toast('Could not build that shape. Try different settings.');
  } finally {
    building = false;
    $('busy').hidden = true;
    if (queued) {
      queued = false;
      rebuildSolid();
    }
  }
}
const rebuildSolidSoon = debounce(() => {
  if ($('s-relief').classList.contains('on')) rebuildSolid();
}, 300);

function aspect() {
  if (!design) return 1;
  return (design.bbox.y1 - design.bbox.y0) / Math.max(1, design.bbox.x1 - design.bbox.x0);
}

function syncReliefInputs() {
  for (const el of document.querySelectorAll('.u')) el.textContent = `(${uName()})`;
  setNum('width', S.widthMM);
  setNum('height', S.widthMM * aspect());
  setNum('thick', S.thickMM);
  setNum('depth', S.depthMM);
  setNum('raisedH', S.raisedMM);
  setNum('minMetal', S.minMetalMM);
  setNum('minLine', S.minLineMM);
  ($('draft') as HTMLInputElement).value = String(S.draftDeg);
  ($('shrink') as HTMLInputElement).value = String(S.shrinkPct);
  ($('double') as HTMLInputElement).checked = S.doubleSided;
  ($('fmt') as HTMLSelectElement).value = S.fmt;
  ($('piece') as HTMLSelectElement).value = S.piece;
  $('pieceCtl').style.visibility = S.doubleSided ? 'visible' : 'hidden';
  segSet('mode', 'm', S.mode);
  segSet('style', 's', S.style);
  segSet('edge', 'e', S.edge);
  segSet('backing', 'b', S.backing);
  $('plateBox').hidden = S.backing !== 'plate';
  setNum('plateT', S.plateMM);
  setNum('plateM', S.plateMarginMM);
  setNum('plateC', S.plateCornerMM);
  const bv = S.style !== 'flat' ? S.bulgeMM : S.raisedMM;
  const bs = $('bulge') as HTMLInputElement;
  if (S.units === 'in') Object.assign(bs, { max: '0.32', step: '0.005' });
  else Object.assign(bs, { max: '8', step: '0.1' });
  bs.value = String(+toU(bv).toFixed(3));
  $('bulge').previousElementSibling!.firstChild!.textContent = S.style === 'sculpt' ? 'Height ' : S.style === 'dome' ? 'Bulge ' : 'Raised shapes ';
  $('sculptBox').hidden = S.style !== 'sculpt';
  ($('squash') as HTMLInputElement).value = String(S.squashPct);
  $('squashOut').textContent = S.squashPct < 20 ? 'coin flat' : S.squashPct > 80 ? 'half relief' : `${S.squashPct}%`;
  const fo = $('folds') as HTMLInputElement;
  if (S.units === 'in') Object.assign(fo, { max: '0.12', step: '0.002' });
  else Object.assign(fo, { max: '3', step: '0.05' });
  fo.value = String(+toU(S.foldsMM).toFixed(3));
  $('foldsOut').textContent = S.foldsMM > 0 ? fmtU(S.foldsMM) : 'off';
  $('bulgeOut').textContent = fmtU(bv);
  $('raisedHCtl').hidden = S.style !== 'flat';
  $('bgCtl').hidden = S.style !== 'dome';
  ($('bgBulge') as HTMLInputElement).value = String(S.bgBulgePct);
  const es = $('edgeR') as HTMLInputElement;
  if (S.units === 'in') Object.assign(es, { max: '0.12', step: '0.002' });
  else Object.assign(es, { max: '3', step: '0.05' });
  es.value = String(+toU(S.edgeMM).toFixed(3));
  es.disabled = S.edge === 'full';
  ($('holeEdges') as HTMLInputElement).checked = S.holeEdges;
  ($('edgeSmooth') as HTMLInputElement).value = String(S.edgeSmooth);
  $('edgeSmoothOut').textContent = smoothLabel(S.edgeSmooth);
  $('edgeROut').textContent = S.edge === 'full' ? 'fully round' : S.edgeMM > 0 ? fmtU(S.edgeMM) : 'square';
  $('finishCtl').hidden = S.style === 'flat';
  $('aiShadeBox').hidden = !(shadeMap && shadeFor === flat);
  ($('aiShadeOn') as HTMLInputElement).checked = S.aiShadeOn;
  const ss = $('aiShadeAmt') as HTMLInputElement;
  if (S.units === 'in') Object.assign(ss, { max: '0.32', step: '0.005' });
  else Object.assign(ss, { max: '8', step: '0.1' });
  ss.value = String(+toU(S.aiShadeMM).toFixed(3));
  $('aiShadeOut').textContent = fmtU(S.aiShadeMM);
  const fs = $('finish') as HTMLInputElement;
  if (S.units === 'in') Object.assign(fs, { max: '0.12', step: '0.002' });
  else Object.assign(fs, { max: '3', step: '0.05' });
  fs.value = String(+toU(S.finishMM).toFixed(3));
  $('finishOut').textContent = S.finishMM > 0 ? fmtU(S.finishMM) : 'off';
  ($('aiOn') as HTMLInputElement).checked = S.aiOn;
  $('aiCtl').hidden = !S.aiOn;
  const as = $('aiAmt') as HTMLInputElement;
  if (S.units === 'in') Object.assign(as, { max: '0.24', step: '0.005' });
  else Object.assign(as, { max: '6', step: '0.1' });
  as.value = String(+toU(S.aiMM).toFixed(3));
  $('aiOut').textContent = fmtU(S.aiMM);
  setNum('shade', S.shadeMM);
  segSet('lineKind', 'k', S.raised ? 'raised' : 'cut');
  segSet('units', 'u', S.units);
  $('depthLbl').firstChild!.textContent = S.raised ? 'Line height ' : 'Line depth ';
  ($('draft') as HTMLInputElement).disabled = S.mode !== 'cast';
  ($('shrink') as HTMLInputElement).disabled = S.mode !== 'cast';
  $('modeNote').textContent =
    S.mode === 'cast'
      ? 'Casting mode: walls get draft so the master releases from the mould, and thin metal is flagged.'
      : 'Print mode: straight walls and finer detail for printing finished pieces directly.';
  ($('bedX') as HTMLInputElement).value = String(S.bed[0]);
  ($('bedY') as HTMLInputElement).value = String(S.bed[1]);
  ($('bedZ') as HTMLInputElement).value = String(S.bed[2]);
}

// ---- extra height: free on-device AI depth + pencil shading ----
let aiFor: Gray | null = null;
let aiMap: Float32Array | null = null;
let aiBusy = false;
function boxBlur(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const a = new Float32Array(src), b = new Float32Array(w * h);
  for (let pass = 0; pass < 2; pass++) {
    for (let y = 0; y < h; y++) {
      let acc = 0, cnt = 0;
      for (let x = -r; x < w + r; x++) {
        if (x + r < w) (acc += a[y * w + x + r]), cnt++;
        if (x - r - 1 >= 0) (acc -= a[y * w + x - r - 1]), cnt--;
        if (x >= 0 && x < w) b[y * w + x] = acc / cnt;
      }
    }
    for (let x = 0; x < w; x++) {
      let acc = 0, cnt = 0;
      for (let y = -r; y < h + r; y++) {
        if (y + r < h) (acc += b[(y + r) * w + x]), cnt++;
        if (y - r - 1 >= 0) (acc -= b[(y - r - 1) * w + x]), cnt--;
        if (y >= 0 && y < h) a[y * w + x] = acc / cnt;
      }
    }
  }
  return a;
}
/** Stretch a map to 0..1 over the piece (2nd to 98th percentile). */
function normalizeIn(m: Float32Array, solid: Uint8Array): Float32Array {
  const vals: number[] = [];
  for (let i = 0; i < m.length; i += 7) if (solid[i]) vals.push(m[i]);
  if (!vals.length) return m;
  vals.sort((p, q) => p - q);
  const lo = vals[Math.floor(vals.length * 0.02)], hi = vals[Math.floor(vals.length * 0.98)];
  const out = new Float32Array(m.length);
  const k = hi > lo ? 1 / (hi - lo) : 0;
  for (let i = 0; i < m.length; i++) out[i] = Math.max(0, Math.min(1, (m[i] - lo) * k));
  return out;
}
function extraHeight(): Float32Array | null {
  if (!design || !flat || flat.w !== design.w || flat.h !== design.h) return null;
  const useAI = S.aiOn && aiMap && aiFor === flat && S.aiMM > 0;
  const useShade = S.aiShadeOn && shadeMap && shadeFor === flat && S.aiShadeMM > 0;
  if (!useAI && !useShade && !(S.shadeMM > 0)) return null;
  const n = design.w * design.h;
  const out = new Float32Array(n);
  const r = Math.max(1, Math.round(Math.max(design.w, design.h) * 0.004));
  if (useAI) {
    const a = normalizeIn(boxBlur(aiMap!, design.w, design.h, r), design.solid.d);
    for (let i = 0; i < n; i++) out[i] += a[i] * S.aiMM;
  }
  if (useShade) {
    const sm = boxBlur(shadeMap!, design.w, design.h, r * 2);
    for (let i = 0; i < n; i++) out[i] += sm[i] * S.aiShadeMM;
  }
  if (S.shadeMM > 0) {
    // darker pencil shading rises; pen lines are blurred away into soft tone
    const dark = new Float32Array(n);
    for (let i = 0; i < n; i++) dark[i] = 1 - flat.d[i];
    const sh = normalizeIn(boxBlur(dark, design.w, design.h, r * 4), design.solid.d);
    for (let i = 0; i < n; i++) out[i] += sh[i] * S.shadeMM;
  }
  return out;
}
async function ensureAI() {
  if (!S.aiOn || !flat || (aiFor === flat && aiMap) || aiBusy) return;
  aiBusy = true;
  const note = $('aiNote');
  note.hidden = false;
  note.textContent = 'Starting AI depth… the first time it downloads about 27 MB, then it works offline.';
  const g = flat;
  try {
    // the model sees the original colour image (shine and shadow tell it the most), unless a cleaned-up drawing is in use
    let rgb: { w: number; h: number; data: Uint8ClampedArray } | null = null;
    if (!origFlat && photo && warped && warped.w === g.w && warped.h === g.h) rgb = warpedRGB ||= warpRGB(photo, corners);
    const m = await aiDepth(g, (pct) => (note.textContent = `Downloading AI depth model… ${pct}%`), rgb);
    aiMap = m;
    aiFor = g;
    note.hidden = true;
    solidDirty = true;
    rebuildSolidSoon();
  } catch (e) {
    console.error(e);
    note.textContent = 'AI depth could not start (it needs internet the first time). Everything else still works.';
  } finally {
    aiBusy = false;
  }
}
$('aiOn').addEventListener('change', (e) => {
  S.aiOn = (e.target as HTMLInputElement).checked;
  changed();
  ensureAI();
});
$('edgeR').addEventListener('input', (e) => {
  S.edgeMM = fromU(parseFloat((e.target as HTMLInputElement).value));
  $('edgeROut').textContent = S.edgeMM > 0 ? fmtU(S.edgeMM) : 'square';
  save();
  solidDirty = true;
  rebuildSolidSoon();
});
function smoothLabel(v: number) { return v <= 0 ? 'off' : v < 1.5 ? 'light' : v < 3 ? 'medium' : 'strong'; }
$('edgeSmooth').addEventListener('input', (e) => {
  S.edgeSmooth = parseFloat((e.target as HTMLInputElement).value);
  $('edgeSmoothOut').textContent = smoothLabel(S.edgeSmooth);
  save();
  solidDirty = true;
  rebuildSolidSoon();
});
$('holeEdges').addEventListener('change', (e) => {
  S.holeEdges = (e.target as HTMLInputElement).checked;
  save();
  solidDirty = true;
  rebuildSolidSoon();
});
$('finish').addEventListener('input', (e) => {
  S.finishMM = fromU(parseFloat((e.target as HTMLInputElement).value));
  $('finishOut').textContent = S.finishMM > 0 ? fmtU(S.finishMM) : 'off';
  save();
  solidDirty = true;
  rebuildSolidSoon();
});
$('aiAmt').addEventListener('input', (e) => {
  S.aiMM = fromU(parseFloat((e.target as HTMLInputElement).value));
  $('aiOut').textContent = fmtU(S.aiMM);
  save();
  solidDirty = true;
  rebuildSolidSoon();
});
function changed(rebuildDesignToo = false) {
  save();
  syncReliefInputs();
  if (rebuildDesignToo) rebuildDesign();
  solidDirty = true;
  rebuildSolidSoon();
}

const onNum = (id: string, apply: (mm: number) => void, isLen = true) => {
  $(id).addEventListener('change', () => {
    const v = numVal(id);
    if (!isFinite(v) || v < 0) return syncReliefInputs();
    apply(isLen ? fromU(v) : v);
    changed(id === 'width' || id === 'height' || id === 'minMetal');
  });
};
onNum('width', (mm) => (S.widthMM = Math.max(2, mm)));
onNum('height', (mm) => (S.widthMM = Math.max(2, mm / aspect())));
onNum('thick', (mm) => (S.thickMM = Math.max(0.3, mm)));
onNum('depth', (mm) => (S.depthMM = mm));
onNum('raisedH', (mm) => (S.raisedMM = mm));
onNum('shade', (mm) => (S.shadeMM = mm));
onNum('bgBulge', (v) => (S.bgBulgePct = Math.min(150, v)), false);
$('edge').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (!b?.dataset.e) return;
  S.edge = b.dataset.e as any;
  changed();
});
$('backing').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (!b?.dataset.b || b.dataset.b === S.backing) return;
  S.backing = b.dataset.b as any;
  // a plate is normally a plaque with a flat back (still switchable under Advanced)
  if (S.backing === 'plate') (S.doubleSided = false), (S.piece = 'whole');
  changed();
});
onNum('plateT', (mm) => (S.plateMM = Math.max(0.4, mm)));
onNum('plateM', (mm) => (S.plateMarginMM = Math.max(0, mm)));
onNum('plateC', (mm) => (S.plateCornerMM = Math.max(0, mm)));
$('style').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (!b?.dataset.s) return;
  S.style = b.dataset.s as any;
  changed();
});
$('bulge').addEventListener('input', (e) => {
  const v = parseFloat((e.target as HTMLInputElement).value);
  if (S.style !== 'flat') S.bulgeMM = fromU(v);
  else S.raisedMM = fromU(v);
  $('bulgeOut').textContent = fmtU(fromU(v));
  save();
  solidDirty = true;
  rebuildSolidSoon();
});
$('squash').addEventListener('input', (e) => {
  S.squashPct = parseFloat((e.target as HTMLInputElement).value);
  $('squashOut').textContent = S.squashPct < 20 ? 'coin flat' : S.squashPct > 80 ? 'half relief' : `${S.squashPct}%`;
  save();
  solidDirty = true;
  rebuildSolidSoon();
});
$('folds').addEventListener('input', (e) => {
  S.foldsMM = fromU(parseFloat((e.target as HTMLInputElement).value));
  $('foldsOut').textContent = S.foldsMM > 0 ? fmtU(S.foldsMM) : 'off';
  save();
  solidDirty = true;
  rebuildSolidSoon();
});
onNum('minMetal', (mm) => (S.minMetalMM = Math.max(0.1, mm)));
onNum('minLine', (mm) => (S.minLineMM = Math.max(0.05, mm)));
onNum('draft', (v) => (S.draftDeg = Math.min(10, v)), false);
onNum('shrink', (v) => (S.shrinkPct = Math.min(15, v)), false);
$('double').addEventListener('change', (e) => {
  S.doubleSided = (e.target as HTMLInputElement).checked;
  if (!S.doubleSided) S.piece = 'whole';
  changed();
});
$('mode').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (!b?.dataset.m || b.dataset.m === S.mode) return;
  S.mode = b.dataset.m as any;
  S.minMetalMM = S.mode === 'cast' ? 1.3 : 0.6;
  S.minLineMM = S.mode === 'cast' ? 0.8 : 0.4;
  changed(true);
});
$('lineKind').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (!b?.dataset.k) return;
  S.raised = b.dataset.k === 'raised';
  changed();
});
$('fmt').addEventListener('change', (e) => {
  S.fmt = (e.target as HTMLSelectElement).value as any;
  save();
});
$('piece').addEventListener('change', (e) => {
  S.piece = (e.target as HTMLSelectElement).value as any;
  save();
  renderFacts();
});
$('viewer').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (b?.dataset.view) preview?.view(b.dataset.view as any);
});

function fitsBed(x: number, y: number, z: number) {
  const [bx, by, bz] = S.bed;
  return z <= bz && ((x <= bx && y <= by) || (x <= by && y <= bx));
}

function renderFacts() {
  if (!built || !design) return;
  const b = built;
  const grams = (b.volume / 1000) * 7.3; // pewter ~7.3 g/cm3
  const pla = (b.volume / 1000) * 1.24;
  const facts: [string, string][] = [
    [`${fmtU(b.sizeX)} × ${fmtU(b.sizeY)}`, 'finished size'],
    [fmtU(b.sizeZ), S.doubleSided ? 'total thickness' : 'thickness'],
    S.mode === 'cast'
      ? [`${Math.round(grams)} g`, `pewter, about ${(grams / 28.35).toFixed(1)} oz`]
      : [`${Math.round(pla)} g`, 'PLA, solid'],
  ];
  $('facts').innerHTML = facts.map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join('');

  const w: string[] = [];
  const m = b.mmPerPx;
  const metal = S.minMetalMM;
  if (b.depthClamped)
    w.push(
      S.doubleSided
        ? `Line depth was limited to ${fmtU(b.depthUsed)} on each face so at least ${fmtU(metal)} of metal stays between the front and back grooves. Make the base thicker for deeper lines.`
        : `Line depth was limited to ${fmtU(b.depthUsed)} so at least ${fmtU(metal)} of metal stays under each groove.`,
    );
  if (S.thickMM < metal) w.push(`The base is thinner than ${fmtU(metal)}. ${S.mode === 'cast' ? 'Pewter may not fill it.' : 'It may be fragile.'}`);
  const hasLines = S.style === 'sculpt' || design.lines.d.some((v) => v);
  if (!hasLines) w.push('No inner lines were found, so the piece is a plain shape. Check “Ink darkness” under Advanced in step 2.');
  else {
    const thin = thinFraction(S.style === 'sculpt' && sculptCache?.design === design ? sculptCache.base.lines : design.lines, S.minLineMM / m);
    if (thin > 0.04) {
      const pct = Math.round(thin * 100);
      const why =
        S.mode === 'print'
          ? 'they may not show in the print.'
          : S.raised
            ? 'pewter may not fill ridges that thin.'
            : 'grooves that thin leave fragile slivers in the mould and may not show in the metal.';
      w.push(`About ${pct}% of the line work is thinner than ${fmtU(S.minLineMM)}: ${why} Raise “Line width” under Advanced in step 2, or make the piece bigger.`);
    }
  }
  const hm = holeMargin(design);
  if (S.backing !== 'plate' && hm >= 0 && hm * m * (1 + (S.mode === 'cast' ? S.shrinkPct / 100 : 0)) < (S.mode === 'cast' ? 1.5 : 1.0))
    w.push(`A hole is only ${fmtU(hm * m)} from the edge. Leave at least ${fmtU(S.mode === 'cast' ? 1.5 : 1.0)} of metal around holes.`);
  let ex = { x: b.sizeX, y: b.sizeY, z: b.sizeZ };
  if (S.doubleSided && S.piece === 'halves') {
    const alongX = b.sizeX <= b.sizeY;
    ex = alongX ? { x: b.sizeX * 2 + 6, y: b.sizeY, z: b.sizeZ / 2 } : { x: b.sizeX, y: b.sizeY * 2 + 6, z: b.sizeZ / 2 };
  }
  if (!fitsBed(ex.x, ex.y, ex.z))
    w.push(
      `Too big for the printer (${S.bed.join(' × ')} mm). ${S.piece === 'halves' ? 'Two halves side by side measure' : 'The piece measures'} ${ex.x.toFixed(0)} × ${ex.y.toFixed(0)} × ${ex.z.toFixed(1)} mm. Make it smaller${S.piece === 'halves' ? ' or export the whole piece' : ''}.`,
    );
  if (S.doubleSided && S.mode === 'cast' && S.piece === 'whole')
    w.push('Double-sided pieces print best as “Two flat halves” (no supports), or standing on edge.');
  const ul = $('warnings');
  ul.innerHTML = '';
  if (!w.length) {
    const li = document.createElement('li');
    li.className = 'ok';
    li.textContent = S.mode === 'cast' ? 'Ready: walls are drafted, metal is thick enough, and it fits the printer.' : 'Ready: it fits the printer.';
    ul.append(li);
  }
  for (const t of w) {
    const li = document.createElement('li');
    li.textContent = t;
    ul.append(li);
  }
}

// ---------------- export ----------------
function exportBytes(): { bytes: Uint8Array; name: string; mime: string } | null {
  if (!built) return null;
  const base = (($('fname') as HTMLInputElement).value.trim() || 'drawing').replace(/[^\w\- ]+/g, '').replace(/\s+/g, '-');
  let solid = built.solid;
  let tmp = null;
  const halves = S.doubleSided && S.piece === 'halves';
  if (halves) solid = tmp = splitHalves(built);
  const mesh = meshOf(solid);
  if (tmp) freeSolid(tmp);
  const nm = halves ? `${base}-halves` : base;
  if (S.fmt === 'obj') return { bytes: toOBJ(mesh, nm), name: `${nm}.obj`, mime: 'text/plain' };
  if (S.fmt === '3mf') return { bytes: to3MF(mesh, nm), name: `${nm}.3mf`, mime: 'model/3mf' };
  return { bytes: toSTL(mesh, nm), name: `${nm}.stl`, mime: 'model/stl' };
}

async function saveFile() {
  if (solidDirty || building) await rebuildSolid();
  const out = exportBytes();
  if (!out) return;
  const claude = (window as any).claude;
  if (claude?.use) {
    try {
      const dl = await claude.use('downloads');
      if (dl) {
        await dl.save({ filename: out.name, data: new Blob([out.bytes as BlobPart], { type: out.mime }) });
        $('saveNote').textContent = `Saved ${out.name}.`;
        return;
      }
    } catch (err) {
      console.warn(err);
    }
  }
  const url = URL.createObjectURL(new Blob([out.bytes as BlobPart], { type: 'application/octet-stream' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = out.name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
  $('saveNote').textContent = `Saved ${out.name} (${(out.bytes.length / 1024 / 1024).toFixed(1)} MB) to your downloads.`;
}
$('btnSave').addEventListener('click', saveFile);

if ('share' in navigator && 'canShare' in navigator) {
  try {
    const probe = new File([new Uint8Array(1)], 'x.stl', { type: 'model/stl' });
    if (navigator.canShare({ files: [probe] })) $('btnShare').hidden = false;
  } catch { /* no file sharing */ }
}
$('btnShare').addEventListener('click', async () => {
  if (solidDirty || building) await rebuildSolid();
  const out = exportBytes();
  if (!out) return;
  try {
    await navigator.share({ files: [new File([out.bytes as BlobPart], out.name, { type: out.mime })], title: out.name });
  } catch (err) {
    if ((err as Error).name !== 'AbortError') toast('Sharing did not work here. Use Save file instead.');
  }
});

// ---------------- settings ----------------
$('btnSettings').addEventListener('click', () => {
  ($('gemKey') as HTMLInputElement).value = getKey();
  ($('gemModel') as HTMLInputElement).value = getModel();
  ($('settings') as HTMLDialogElement).showModal();
});
$('gemKey').addEventListener('change', (e) => {
  setKey((e.target as HTMLInputElement).value);
  syncSuggest();
});
$('gemModel').addEventListener('change', (e) => setModel((e.target as HTMLInputElement).value));
function syncSuggest() {
  $('btnSuggest').hidden = !getKey();
  $('btnClean').hidden = !getKey();
  $('btnShade').hidden = !getKey();
}
function grayToCanvas(g: Gray, c: HTMLCanvasElement) {
  const sc = Math.min(1, 600 / Math.max(g.w, g.h));
  c.width = Math.round(g.w * sc);
  c.height = Math.round(g.h * sc);
  const ctx = c.getContext('2d')!;
  const im = ctx.createImageData(c.width, c.height);
  for (let y = 0; y < c.height; y++)
    for (let x = 0; x < c.width; x++) {
      const v = 255 * g.d[Math.min(g.h - 1, Math.floor(y / sc)) * g.w + Math.min(g.w - 1, Math.floor(x / sc))];
      const o = (y * c.width + x) * 4;
      im.data[o] = im.data[o + 1] = im.data[o + 2] = v;
      im.data[o + 3] = 255;
    }
  ctx.putImageData(im, 0, 0);
}
function swapFlat(g: Gray) {
  flat = g;
  dp.editOuter = null;
  dp.editRaised = null;
  rebuildDesign();
  drawStage();
  solidDirty = true;
}
$('btnClean').addEventListener('click', async () => {
  if (!flat) return;
  const b = $('btnClean') as HTMLButtonElement;
  b.disabled = true;
  b.textContent = 'Cleaning up… (can take 20–60 s)';
  try {
    const src = origFlat || flat;
    const res = await cleanUp(src);
    grayToCanvas(src, $('cleanBefore') as HTMLCanvasElement);
    grayToCanvas(res.gray, $('cleanAfter') as HTMLCanvasElement);
    $('cleanTitle').textContent = 'Cleaned-up drawing';
    $('cleanCap').textContent = 'Cleaned up';
    $('cleanUse').textContent = 'Use cleaned';
    $('cleanNote').textContent = res.note || '';
    const dlg = $('cleanDlg') as HTMLDialogElement;
    dlg.returnValue = '';
    dlg.showModal();
    dlg.addEventListener('close', () => {
      if (dlg.returnValue !== 'use') return;
      if (!origFlat) origFlat = flat;
      swapFlat(res.gray);
      $('btnUnclean').hidden = false;
      toast('Using the cleaned-up drawing');
    }, { once: true });
  } catch (e: any) {
    console.error(e);
    toast(`Clean-up didn't work: ${e?.message || e}`, 5000);
  } finally {
    b.disabled = false;
    b.textContent = '✨ Clean up drawing (AI)';
  }
});
$('btnShade').addEventListener('click', async () => {
  if (!flat) return;
  const b = $('btnShade') as HTMLButtonElement;
  b.disabled = true;
  b.textContent = 'Shading… (can take 20–60 s)';
  try {
    const src = flat; // the drawing in use: cleaned-up if you chose that, else yours
    const res = await aiShade(src);
    grayToCanvas(src, $('cleanBefore') as HTMLCanvasElement);
    grayToCanvas(res.height, $('cleanAfter') as HTMLCanvasElement);
    $('cleanTitle').textContent = 'AI shading (brighter = higher)';
    $('cleanCap').textContent = 'Height map';
    $('cleanUse').textContent = 'Use shading';
    $('cleanNote').textContent = res.note || '';
    const dlg = $('cleanDlg') as HTMLDialogElement;
    dlg.returnValue = '';
    dlg.showModal();
    dlg.addEventListener('close', () => {
      if (dlg.returnValue !== 'use' || flat !== src) return;
      shadeMap = res.height.d;
      shadeFor = src;
      S.aiShadeOn = true;
      changed();
      toast('AI shading added. Adjust its height on the 3D step.');
    }, { once: true });
  } catch (e: any) {
    console.error(e);
    toast(`AI shading didn't work: ${e?.message || e}`, 5000);
  } finally {
    b.disabled = false;
    b.textContent = '✨ AI shading (3D shape)';
  }
});
$('aiShadeOn').addEventListener('change', (e) => {
  S.aiShadeOn = (e.target as HTMLInputElement).checked;
  changed();
});
$('aiShadeAmt').addEventListener('input', (e) => {
  S.aiShadeMM = fromU(parseFloat((e.target as HTMLInputElement).value));
  $('aiShadeOut').textContent = fmtU(S.aiShadeMM);
  save();
  solidDirty = true;
  rebuildSolidSoon();
});
$('btnUnclean').addEventListener('click', () => {
  if (!origFlat) return;
  const g = origFlat;
  origFlat = null;
  $('btnUnclean').hidden = true;
  swapFlat(g);
  toast('Back to your original drawing');
});
syncSuggest();
$('btnSuggest').addEventListener('click', async () => {
  if (!flat || !design) return;
  const b = $('btnSuggest') as HTMLButtonElement;
  const desc = $('aiDesc');
  b.disabled = true;
  b.textContent = 'Asking Gemini…';
  try {
    const sg = await suggest(flat);
    // keep the user's own hole taps; replace shape choices with the suggestion
    const inside = (p: Pt) => {
      const x = Math.floor(p[0] * design!.w), y = Math.floor(p[1] * design!.h);
      return x >= 0 && y >= 0 && x < design!.w && y < design!.h && design!.outer.d[y * design!.w + x] === 1;
    };
    dp.tapRaise = sg.raise.filter(inside);
    dp.tapSink = sg.sink.filter(inside);
    dp.tapFlat = [];
    for (const h of sg.holes.filter(inside)) dp.tapHoles.push(h);
    rebuildDesign();
    desc.hidden = false;
    desc.textContent = `${sg.title ? sg.title + ': ' : ''}${sg.description} (${dp.tapRaise.length} raised, ${dp.tapSink!.length} sunk${sg.holes.length ? `, ${sg.holes.length} hole` : ''}. Tap areas to change.)`;
  } catch (e: any) {
    console.error(e);
    desc.hidden = false;
    desc.textContent = `AI suggest didn't work: ${e?.message || e}. Check the key in Settings, or try again later (the free tier has a daily limit).`;
  } finally {
    b.disabled = false;
    b.textContent = '✨ AI suggest (Gemini)';
  }
});
$('units').addEventListener('click', (e) => {
  const b = (e.target as HTMLElement).closest('button');
  if (!b?.dataset.u) return;
  S.units = b.dataset.u as any;
  roundDiaMM = S.units === 'in' ? 3.175 : 3;
  const r = $('rdia') as HTMLInputElement;
  if (S.units === 'in') Object.assign(r, { min: '0.03', max: '0.5', step: '0.01', value: '0.125' });
  else Object.assign(r, { min: '1', max: '12', step: '0.5', value: '3' });
  changed();
  updateDrawLabels();
  renderFacts();
  drawStage();
});
for (const [i, id] of ['bedX', 'bedY', 'bedZ'].entries())
  $(id).addEventListener('change', () => {
    const v = numVal(id);
    if (isFinite(v) && v > 5) S.bed[i] = v;
    changed();
    renderFacts();
  });
$('btnResetDefaults').addEventListener('click', () => {
  S = { ...DEFAULTS, bed: [...DEFAULTS.bed] as Settings['bed'] };
  changed(true);
  toast('Settings reset');
});
$('ver').textContent = `Version ${__APP_VERSION__}. Works offline once installed.`;
// round-hole slider uses display units
$('rdia').addEventListener('input', (e) => {
  roundDiaMM = fromU(parseFloat((e.target as HTMLInputElement).value));
  updateDrawLabels();
});

syncReliefInputs();
updateDrawLabels();
if (S.units === 'in') {
  Object.assign($('rdia') as HTMLInputElement, { min: '0.03', max: '0.5', step: '0.01', value: '0.125' });
  roundDiaMM = 3.175;
}

// offline install (only works on a normal web host, not inside a sandboxed frame)
if ('serviceWorker' in navigator && location.protocol === 'https:' && window.top === window) {
  window.addEventListener('load', () => navigator.serviceWorker.register('sw.js', { updateViaCache: 'none' }).then((r) => r.update()).catch(() => {}));
  // a new version took over: reload once so it shows straight away
  let reloaded = false;
  const hadController = !!navigator.serviceWorker.controller;
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    if (!hadController || reloaded) return;
    reloaded = true;
    location.reload();
  });
}
// start loading the geometry engine early
initGeom().catch((e) => console.warn('geometry engine', e));
