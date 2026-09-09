// Auris service worker — caches the app shell + model for offline use.
const CACHE = 'auris-v1';
const SCOPE = self.registration.scope; // e.g. https://host/auris/
const SHELL = [
  '',
  'index.html',
  'manifest.json',
  'icon.svg',
  'yamnet_class_map.csv',
  'auris-processor.js',
  'sounds/doorbell.wav',
  'sounds/phone.ogg',
  'sounds/baby.ogg',
  'sounds/smoke_alarm.ogg',
  'sounds/siren.ogg',
  'model/model.json',
  'model/group1-shard1of4.bin',
  'model/group1-shard2of4.bin',
  'model/group1-shard3of4.bin',
  'model/group1-shard4of4.bin',
];

self.addEventListener('install', (e) => {
  e.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    // cache shell (relative to scope); ignore individual failures
    await Promise.all(SHELL.map((p) => cache.add(new URL(p, SCOPE)).catch(() => {})));
    self.skipWaiting();
  })());
});

self.addEventListener('activate', (e) => {
  e.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)));
    self.clients.claim();
  })());
});

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const cached = await cache.match(req);
    const fetchPromise = fetch(req).then((res) => {
      if (res && res.ok && new URL(req.url).origin === self.location.origin) {
        cache.put(req, res.clone()).catch(() => {});
      }
      return res;
    }).catch(() => cached);
    return cached || fetchPromise;
  })());
});
