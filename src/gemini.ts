// Optional drawing analysis with Google's Gemini API (free tier).
// The key is the user's own: it is kept only in this browser and sent only to Google.
import type { Gray } from './image';

const KEY = 'sketch-to-cast:gemini-key';
const MODEL_KEY = 'sketch-to-cast:gemini-model';
export const DEFAULT_MODELS = ['gemini-3.8-flash', 'gemini-3.5-flash-lite'];

export const getKey = () => localStorage.getItem(KEY) || '';
export const setKey = (k: string) => (k ? localStorage.setItem(KEY, k.trim()) : localStorage.removeItem(KEY));
export const getModel = () => localStorage.getItem(MODEL_KEY) || '';
export const setModel = (m: string) => (m ? localStorage.setItem(MODEL_KEY, m.trim()) : localStorage.removeItem(MODEL_KEY));

export interface Suggestion {
  title: string;
  description: string;
  raise: [number, number][]; // [u, v] 0..1 across the image
  sink: [number, number][];
  holes: [number, number][];
}

const PROMPT = `This is a photo of a hand drawing (pen or pencil on paper). It will become a metal relief (like a coin or ornament) cast in pewter.
Look at what the drawing shows and answer in JSON with:
- "title": a short name for the subject (2-5 words)
- "description": one or two plain sentences describing what is drawn
- "raise": points on the main subjects that should stand up as raised, domed shapes (one point inside each such closed shape)
- "sink": points inside closed shapes that should press into the surface instead (for example eyes, windows, pockets), usually few or none
- "holes": points where a real hole through the piece is clearly intended (for example a hanging hole), usually none
Points are [y, x] scaled 0-1000 over the image. Put every point well inside a closed drawn shape, never on a line. Leave the plain background out.`;

// plain JSON Schema (Interactions API structured output)
const pointList = { type: 'array', items: { type: 'array', items: { type: 'number' } } };
const schema = {
  type: 'object',
  properties: { title: { type: 'string' }, description: { type: 'string' }, raise: pointList, sink: pointList, holes: pointList },
  required: ['title', 'description', 'raise', 'sink', 'holes'],
};
// the same schema in the older generateContent style (fallback only)
const upper = (o: any): any =>
  Array.isArray(o) ? o.map(upper) : o && typeof o === 'object'
    ? Object.fromEntries(Object.entries(o).map(([k, v]) => [k, k === 'type' ? String(v).toUpperCase() : upper(v)]))
    : o;

function grayToJpeg(g: Gray): { data: string; w: number; h: number } {
  const sc = Math.min(1, 1024 / Math.max(g.w, g.h));
  const w = Math.round(g.w * sc), h = Math.round(g.h * sc);
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d')!;
  const im = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const v = Math.round(255 * g.d[Math.min(g.h - 1, Math.floor(y / sc)) * g.w + Math.min(g.w - 1, Math.floor(x / sc))]);
      const o = (y * w + x) * 4;
      im.data[o] = im.data[o + 1] = im.data[o + 2] = v;
      im.data[o + 3] = 255;
    }
  ctx.putImageData(im, 0, 0);
  return { data: c.toDataURL('image/jpeg', 0.85).split(',')[1], w, h };
}

const API = 'https://generativelanguage.googleapis.com/v1beta';

async function post(url: string, key: string, body: unknown, extra: Record<string, string> = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key, ...extra },
    body: JSON.stringify(body),
  });
  const json = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(json?.error?.message || res.statusText || 'Request failed') as Error & { status: number };
    err.status = res.status;
    throw err;
  }
  return json;
}

// Interactions API (current); store:false so Google doesn't keep the drawing as a saved interaction
async function callInteractions(model: string, key: string, img: string, prompt: string, sch: object) {
  const out = await post(`${API}/interactions`, key, {
    model,
    store: false,
    input: [
      { type: 'text', text: prompt },
      { type: 'image', data: img, mime_type: 'image/jpeg' },
    ],
    response_format: { type: 'text', mime_type: 'application/json', schema: sch },
  }, { 'Api-Revision': '2026-05-20' });
  if (typeof out.output_text === 'string') return JSON.parse(out.output_text);
  const steps: any[] = out.steps || [];
  const last = [...steps].reverse().find((st) => st.type === 'model_output');
  const text = (last?.content || []).filter((c: any) => c.type === 'text').map((c: any) => c.text).join('');
  return JSON.parse(text);
}

// older generateContent API, used only if the call above is refused
async function callLegacy(model: string, key: string, img: string, prompt: string, sch: object) {
  const out = await post(`${API}/models/${encodeURIComponent(model)}:generateContent`, key, {
    contents: [{ parts: [{ text: prompt }, { inline_data: { mime_type: 'image/jpeg', data: img } }] }],
    generationConfig: { responseMimeType: 'application/json', responseSchema: upper(sch) },
  });
  const text = out?.candidates?.[0]?.content?.parts?.map((p: any) => p.text || '').join('') || '';
  return JSON.parse(text);
}

const fatal = (e: any) => e?.status === 401 || e?.status === 403 || e?.status === 429 || (e?.status === 400 && /api key/i.test(e.message));

async function call(model: string, key: string, img: string, prompt: string, sch: object) {
  try {
    return await callInteractions(model, key, img, prompt, sch);
  } catch (e) {
    if (fatal(e)) throw e;
    return await callLegacy(model, key, img, prompt, sch);
  }
}

/** Ask each free model in turn until one answers. */
async function ask(img: string, prompt: string, sch: object): Promise<any> {
  const key = getKey();
  if (!key) throw new Error('No Gemini key set');
  const models = getModel() ? [getModel()] : DEFAULT_MODELS;
  let last: any = null;
  for (const m of models) {
    try {
      return await call(m, key, img, prompt, sch);
    } catch (e: any) {
      last = e;
      // bad key or blocked: another model won't help (out of free requests: try the next one)
      if (fatal(e) && e.status !== 429) break;
    }
  }
  throw last || new Error('No answer');
}

export async function suggest(g: Gray): Promise<Suggestion> {
  const out = await ask(grayToJpeg(g).data, PROMPT, schema);
  const pts = (a: any): [number, number][] =>
    (Array.isArray(a) ? a : [])
      .filter((p: any) => Array.isArray(p) && p.length >= 2 && isFinite(p[0]) && isFinite(p[1]))
      .map((p: number[]) => [Math.max(0, Math.min(1000, p[1])) / 1000, Math.max(0, Math.min(1000, p[0])) / 1000] as [number, number]);
  return {
    title: String(out.title || '').slice(0, 80),
    description: String(out.description || '').slice(0, 400),
    raise: pts(out.raise).slice(0, 30),
    sink: pts(out.sink).slice(0, 30),
    holes: pts(out.holes).slice(0, 5),
  };
}

// ---- clean-up: Gemini redraws the sketch as clean vector line art (text out, so it stays on the free tier) ----
const CLEAN_PROMPT = (w: number, h: number) => `This is a photo of a rough hand drawing. Redraw it as clean, smooth line art in SVG, as a careful illustrator would ink a pencil sketch.
Rules:
- Use exactly viewBox="0 0 ${w} ${h}" and keep every part in the same place and size as in the photo; trace over the drawing, do not recompose it.
- Draw each intended line ONCE as a smooth path (merge sketchy, doubled or wobbly strokes into one clean curve).
- Stay faithful to the artist's hand: follow their shapes and proportions closely; do not turn freehand forms into perfect geometric shapes. Smooth out wobbles and jitter into flowing curves, but keep the character of the drawing.
- Close shapes that are clearly meant to be closed.
- Areas that are coloured in solid stay solid black fills. Ignore pencil shading, smudges, paper texture and any writing that is not part of the art.
- Black only: stroke="#000" fill="none" for lines (fill="#000" only for solid areas), stroke-width about ${Math.max(3, Math.round(Math.max(w, h) / 140))}, stroke-linecap="round", stroke-linejoin="round".
- No background rectangle, no text elements, no images, no scripts, no styles.
Answer in JSON: {"svg": "<svg ...>...</svg>", "note": "one short sentence on what you cleaned up"}.`;

const cleanSchema = {
  type: 'object',
  properties: { svg: { type: 'string' }, note: { type: 'string' } },
  required: ['svg', 'note'],
};

/** Keep only plain drawing elements from the SVG the model returned. */
function sanitizeSvg(src: string, w: number, h: number, gradients = false): string {
  const doc = new DOMParser().parseFromString(src, 'image/svg+xml');
  const root = doc.documentElement;
  if (!root || root.nodeName.toLowerCase() !== 'svg' || doc.querySelector('parsererror')) throw new Error('The AI did not return a drawing. Try again.');
  const allowed = new Set(['svg', 'g', 'path', 'circle', 'ellipse', 'line', 'polyline', 'polygon', 'rect']);
  const attrs = new Set(['d', 'cx', 'cy', 'r', 'rx', 'ry', 'x', 'y', 'x1', 'y1', 'x2', 'y2', 'width', 'height', 'points', 'transform', 'fill', 'stroke', 'stroke-width', 'stroke-linecap', 'stroke-linejoin', 'fill-rule', 'viewBox']);
  if (gradients) {
    for (const t of ['defs', 'lineargradient', 'radialgradient', 'stop']) allowed.add(t);
    for (const a of ['id', 'offset', 'stop-color', 'stop-opacity', 'gradientUnits', 'gradientTransform', 'fx', 'fy', 'fr', 'opacity', 'fill-opacity', 'spreadMethod']) attrs.add(a);
  }
  const walk = (el: Element) => {
    for (const c of Array.from(el.children)) {
      if (!allowed.has(c.nodeName.toLowerCase())) c.remove();
      else walk(c);
    }
    for (const a of Array.from(el.attributes)) {
      // only local gradient references survive, never outside links
      if (!attrs.has(a.name) || (/url\(/i.test(a.value) && !/^url\(#[\w-]+\)$/.test(a.value.trim()))) el.removeAttribute(a.name);
    }
  };
  walk(root);
  root.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  root.setAttribute('viewBox', root.getAttribute('viewBox') || `0 0 ${w} ${h}`);
  root.setAttribute('width', String(w));
  root.setAttribute('height', String(h));
  root.setAttribute('preserveAspectRatio', 'none');
  if (!root.querySelector('path,circle,ellipse,line,polyline,polygon,rect')) throw new Error('The AI returned an empty drawing. Try again.');
  return new XMLSerializer().serializeToString(root);
}

export interface Cleaned {
  gray: Gray; // same size as the input, white paper, black ink
  svg: string;
  note: string;
}

export async function cleanUp(g: Gray): Promise<Cleaned> {
  const img = grayToJpeg(g);
  const out = await ask(img.data, CLEAN_PROMPT(img.w, img.h), cleanSchema);
  const svg = sanitizeSvg(String(out.svg || ''), img.w, img.h);
  return { gray: await rasterize(svg, g.w, g.h, '#fff'), svg, note: String(out.note || '').slice(0, 300) };
}

async function rasterize(svg: string, W: number, H: number, bg: string): Promise<Gray> {
  const g = { w: W, h: H };
  const url = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }));
  try {
    const im = new Image();
    im.src = url;
    await im.decode();
    const c = document.createElement('canvas');
    c.width = g.w;
    c.height = g.h;
    const ctx = c.getContext('2d')!;
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, g.w, g.h);
    ctx.drawImage(im, 0, 0, g.w, g.h);
    const px = ctx.getImageData(0, 0, g.w, g.h).data;
    const d = new Float32Array(g.w * g.h);
    for (let i = 0; i < d.length; i++) d[i] = px[i * 4] / 255;
    return { w: g.w, h: g.h, d };
  } finally {
    URL.revokeObjectURL(url);
  }
}

// ---- AI shading: Gemini paints a grey-scale height map as SVG gradients (text out, free tier) ----
const SHADE_PROMPT = (w: number, h: number) => `This is a line drawing that will become a cast metal bas-relief (like a coin or medallion).
Paint its HEIGHT MAP as an SVG: brightness = how far the surface puffs out toward the viewer.
Rules:
- Use exactly viewBox="0 0 ${w} ${h}" and keep every shape exactly where it is in the drawing (trace the outlines you see).
- First a full-size background <rect width="${w}" height="${h}" fill="#000"/>.
- Fill each drawn shape with grey-scale radial or linear gradients (defined in <defs>) that follow its 3D form: lightest where the form bulges most (e.g. the middle of a round belly, the ridge of a nose, the centre of a leaf), darker toward its edges where it meets what is behind it.
- Things in front are brighter overall than things behind them. A plain flat border or rim stays a mid-dark flat grey.
- Smooth, sculptural, gentle transitions. Greys only (#000 to #fff). No outlines or strokes, no text, no images, no filters, no scripts.
Answer in JSON: {"svg": "<svg ...>...</svg>", "note": "one short sentence on how you shaped it"}.`;

export interface Shaded {
  height: Gray; // 0..1, same size as the input; 1 = highest
  note: string;
}

export async function aiShade(g: Gray): Promise<Shaded> {
  const img = grayToJpeg(g);
  const out = await ask(img.data, SHADE_PROMPT(img.w, img.h), cleanSchema);
  const svg = sanitizeSvg(String(out.svg || ''), img.w, img.h, true);
  return { height: await rasterize(svg, g.w, g.h, '#000'), note: String(out.note || '').slice(0, 300) };
}
