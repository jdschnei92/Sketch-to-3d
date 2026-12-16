// Free, on-device depth: Depth Anything V2 (small) running in the browser.
// The model (~27 MB) downloads once from Hugging Face and is then kept by the browser.
import type { Gray } from './image';

const MODEL = 'onnx-community/depth-anything-v2-small';
let pipe: any = null;
let loading: Promise<any> | null = null;

async function getPipe(onProgress?: (pct: number) => void) {
  if (pipe) return pipe;
  if (!loading)
    loading = (async () => {
      const tf = await import('@huggingface/transformers');
      tf.env.allowLocalModels = false;
      const files: Record<string, [number, number]> = {};
      const progress_callback = (e: any) => {
        if (e.status === 'progress' && e.file) {
          files[e.file] = [e.loaded || 0, e.total || 0];
          let a = 0, b = 0;
          for (const [l, t] of Object.values(files)) (a += l), (b += t);
          if (b) onProgress?.(Math.round((100 * a) / b));
        }
      };
      const hasGPU = typeof navigator !== 'undefined' && 'gpu' in navigator && !!(await (navigator as any).gpu?.requestAdapter?.().catch(() => null));
      try {
        return await tf.pipeline('depth-estimation', MODEL, { device: hasGPU ? 'webgpu' : 'wasm', dtype: hasGPU ? 'fp16' : 'q8', progress_callback } as any);
      } catch (e) {
        if (!hasGPU) throw e;
        return await tf.pipeline('depth-estimation', MODEL, { device: 'wasm', dtype: 'q8', progress_callback } as any);
      }
    })();
  try {
    pipe = await loading;
  } catch (e) {
    loading = null;
    throw e;
  }
  return pipe;
}

/** Depth for the flattened drawing: 0..1 per pixel, 1 = nearest (raised). */
export async function aiDepth(g: Gray, onProgress?: (pct: number) => void, rgb?: { w: number; h: number; data: Uint8ClampedArray } | null): Promise<Float32Array> {
  const mock = (globalThis as any).__mockDepth as ((g: Gray) => Float32Array) | undefined;
  if (mock) return mock(g);
  const p = await getPipe(onProgress);
  const tf = await import('@huggingface/transformers');
  // the model works at ~518 px; send a reduced copy
  const sc = Math.min(1, 640 / Math.max(g.w, g.h));
  const w = Math.max(1, Math.round(g.w * sc)), h = Math.max(1, Math.round(g.h * sc));
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const si = Math.min(g.h - 1, Math.floor(y / sc)) * g.w + Math.min(g.w - 1, Math.floor(x / sc));
      const o = (y * w + x) * 4;
      if (rgb) {
        rgba[o] = rgb.data[si * 4];
        rgba[o + 1] = rgb.data[si * 4 + 1];
        rgba[o + 2] = rgb.data[si * 4 + 2];
      } else {
        const v = Math.round(255 * g.d[si]);
        rgba[o] = rgba[o + 1] = rgba[o + 2] = v;
      }
      rgba[o + 3] = 255;
    }
  const img = new tf.RawImage(rgba, w, h, 4);
  const out = await p(img);
  const dep = out.depth as { data: Uint8Array; width: number; height: number; channels: number };
  const res = new Float32Array(g.w * g.h);
  const ch = dep.channels || 1;
  for (let y = 0; y < g.h; y++)
    for (let x = 0; x < g.w; x++) {
      const sx = Math.min(dep.width - 1, Math.floor((x * dep.width) / g.w));
      const sy = Math.min(dep.height - 1, Math.floor((y * dep.height) / g.h));
      res[y * g.w + x] = dep.data[(sy * dep.width + sx) * ch] / 255;
    }
  return res;
}
