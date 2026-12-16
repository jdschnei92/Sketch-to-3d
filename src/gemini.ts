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

function grayToJpeg(g: Gray): string {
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
  return c.toDataURL('image/jpeg', 0.85).split(',')[1];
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
async function callInteractions(model: string, key: string, img: string) {
  const out = await post(`${API}/interactions`, key, {
    model,
    store: false,
    input: [
      { type: 'text', text: PROMPT },
      { type: 'image', data: img, mime_type: 'image/jpeg' },
    ],
    response_format: { type: 'text', mime_type: 'application/json', schema },
  }, { 'Api-Revision': '2026-05-20' });
  if (typeof out.output_text === 'string') return JSON.parse(out.output_text);
  const steps: any[] = out.steps || [];
  const last = [...steps].reverse().find((st) => st.type === 'model_output');
  const text = (last?.content || []).filter((c: any) => c.type === 'text').map((c: any) => c.text).join('');
  return JSON.parse(text);
}

// older generateContent API, used only if the call above is refused
async function callLegacy(model: string, key: string, img: string) {
  const out = await post(`${API}/models/${encodeURIComponent(model)}:generateContent`, key, {
    contents: [{ parts: [{ text: PROMPT }, { inline_data: { mime_type: 'image/jpeg', data: img } }] }],
    generationConfig: { responseMimeType: 'application/json', responseSchema: upper(schema) },
  });
  const text = out?.candidates?.[0]?.content?.parts?.map((p: any) => p.text || '').join('') || '';
  return JSON.parse(text);
}

const fatal = (e: any) => e?.status === 401 || e?.status === 403 || e?.status === 429 || (e?.status === 400 && /api key/i.test(e.message));

async function call(model: string, key: string, img: string) {
  try {
    return await callInteractions(model, key, img);
  } catch (e) {
    if (fatal(e)) throw e;
    return await callLegacy(model, key, img);
  }
}

export async function suggest(g: Gray): Promise<Suggestion> {
  const key = getKey();
  if (!key) throw new Error('No Gemini key set');
  const img = grayToJpeg(g);
  const models = getModel() ? [getModel()] : DEFAULT_MODELS;
  let out: any = null;
  let last: any = null;
  for (const m of models) {
    try {
      out = await call(m, key, img);
      break;
    } catch (e: any) {
      last = e;
      // bad key, blocked, or out of free requests: another model won't help
      if (fatal(e) && e.status !== 429) break;
    }
  }
  if (!out) throw last || new Error('No answer');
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
