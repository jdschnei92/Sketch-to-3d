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

const schema = {
  type: 'OBJECT',
  properties: {
    title: { type: 'STRING' },
    description: { type: 'STRING' },
    raise: { type: 'ARRAY', items: { type: 'ARRAY', items: { type: 'NUMBER' } } },
    sink: { type: 'ARRAY', items: { type: 'ARRAY', items: { type: 'NUMBER' } } },
    holes: { type: 'ARRAY', items: { type: 'ARRAY', items: { type: 'NUMBER' } } },
  },
  required: ['title', 'description', 'raise', 'sink', 'holes'],
};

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

async function call(model: string, key: string, img: string) {
  const res = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
    body: JSON.stringify({
      contents: [{ parts: [{ text: PROMPT }, { inline_data: { mime_type: 'image/jpeg', data: img } }] }],
      generationConfig: { responseMimeType: 'application/json', responseSchema: schema, temperature: 0.2 },
    }),
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = body?.error?.message || res.statusText;
    const err = new Error(msg) as Error & { status: number };
    err.status = res.status;
    throw err;
  }
  const text = body?.candidates?.[0]?.content?.parts?.map((p: any) => p.text || '').join('') || '';
  return JSON.parse(text);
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
      // bad key or blocked request: trying another model won't help
      if (e.status === 400 && /key/i.test(e.message)) break;
      if (e.status === 401 || e.status === 403) break;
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
