// Auris service worker — caches the app shell + model for offline use.
const CACHE = 'auris-v1';
const SHELL = [
  '/',
  '/index.html',
  '/main.js',
  '/style.css',
  '/manifest.json',
  '/icon.svg',
  '/yamnet_class_map.csv',
  '/auris-processor.js',
  '/sounds/doorbell.wav',
  '/sounds/phone.ogg',
  '/sounds/baby.ogg',
  '/sounds/smoke_alarm.ogg',
  '/sounds/siren.ogg',
  '/model/model.json',
  '/model/group1-shard1of4.bin',
  '/model/group1-shard2of4.bin',
  '/model/group1-shard3of4.bin',
  '/model/group1-shard4of4.bin',
];

self.addEventListener('install', (e) => {
  e.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    // cache shell; model + icons cached on first fetch
    await cache.addAll(SHELL).catch(() => {});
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
      // cache successful same-origin responses (app shell + model + sounds)
      if (res && res.ok && new URL(req.url).origin === self.location.origin) {
        cache.put(req, res.clone()).catch(() => {});
      }
      return res;
    }).catch(() => cached);
    return cached || fetchPromise;
  })());
});
