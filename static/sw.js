/* QuantFlux service worker — makes the app installable + caches static assets.
   Deliberately conservative for a LIVE trading dashboard:
   - never touches /api, /ws, /auth or cross-origin (always fresh, never cached)
   - static assets (css/js/img/fonts under /static) use stale-while-revalidate
   - navigations (HTML pages) go straight to the network
   Bump CACHE to force old asset caches to clear on the next visit. */
const CACHE = 'qf-shell-v1';
const PRECACHE = [
  '/static/img/icon-192.png',
  '/static/img/icon-512.png',
  '/static/manifest.webmanifest'
];

self.addEventListener('install', (e) => {
  self.skipWaiting();
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(PRECACHE).catch(() => {})));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  let url;
  try { url = new URL(req.url); } catch (_) { return; }
  if (url.origin !== self.location.origin) return;                 // cross-origin: leave to browser
  const p = url.pathname;
  if (p.startsWith('/api') || p.startsWith('/ws') || p.startsWith('/auth')) return;  // always live

  if (p.startsWith('/static')) {
    // stale-while-revalidate: instant from cache, refresh in background
    e.respondWith(
      caches.open(CACHE).then(async (cache) => {
        const cached = await cache.match(req);
        const network = fetch(req).then((res) => {
          if (res && res.ok) cache.put(req, res.clone());
          return res;
        }).catch(() => cached);
        return cached || network;
      })
    );
  }
  // everything else (HTML navigations): default network handling
});
