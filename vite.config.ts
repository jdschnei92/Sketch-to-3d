import { defineConfig, Plugin } from 'vite';

const version = new Date().toISOString().slice(0, 16).replace(/[-:T]/g, '');

// Emits sw.js that precaches every built file, so the app works offline after one visit.
// The page itself is fetched fresh when online (cached copy only offline), so updates show on the next open.
function serviceWorker(): Plugin {
  return {
    name: 'sw',
    apply: 'build',
    generateBundle(_, bundle) {
      // the AI depth engine is big: it is cached the first time it is used, not up front
      const files = ['./', ...Object.keys(bundle).filter((f) => !/ort-wasm|transformers/.test(f)).map((f) => './' + f), './manifest.webmanifest', './icon-192.png', './icon-512.png'];
      const src = `const C='stc-${version}';const F=${JSON.stringify(files)};
self.addEventListener('install',e=>{e.waitUntil(caches.open(C).then(c=>c.addAll(F.map(f=>new Request(f,{cache:'reload'})))).then(()=>self.skipWaiting()))});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k.startsWith('stc-')&&k!==C).map(k=>caches.delete(k)))).then(()=>self.clients.claim()))});
self.addEventListener('fetch',e=>{const r=e.request;if(r.method!=='GET')return;
if(r.mode==='navigate'){e.respondWith(fetch(r,{cache:'no-cache'}).then(res=>{if(res.ok){const cp=res.clone();caches.open(C).then(c=>c.put('./',cp))}return res}).catch(()=>caches.match('./')));return}
e.respondWith(caches.match(r,{ignoreSearch:true}).then(m=>m||fetch(r).then(res=>{if(res.ok&&(new URL(r.url).origin===location.origin||r.url.startsWith('https://fonts.'))){const cp=res.clone();caches.open(C).then(c=>c.put(r,cp))}return res}).catch(()=>caches.match('./'))))});`;
      this.emitFile({ type: 'asset', fileName: 'sw.js', source: src });
    },
  };
}

export default defineConfig({
  base: './',
  define: { __APP_VERSION__: JSON.stringify(version) },
  build: { target: 'es2020', assetsInlineLimit: 0, chunkSizeWarningLimit: 2000 },
  plugins: [serviceWorker()],
});
