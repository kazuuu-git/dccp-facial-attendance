/* DCCP Employee Portal Service Worker.
 *
 * Security & privacy guarantee:
 *   Authenticated HTML pages (/home, /attendance, /schedule, /profile, /login,
 *   /change-password) and CSV downloads (/attendance/dtr.csv) are NEVER cached
 *   on the device. Only public app-shell static assets and the /offline
 *   fallback screen are cached.
 */

const CACHE_NAME = "dccp-portal-shell-v2";
const SHELL_ASSETS = [
  "/offline",
  "/manifest.webmanifest",
  "/static/portal.css?v=7",
  "/static/pwa.js",
  "/static/icon.svg",
  "/icon-192.png",
  "/icon-512.png",
  "/icon-maskable-512.png",
  "/apple-touch-icon.png"
];

const SHELL_PATHS = new Set([
  "/offline",
  "/manifest.webmanifest",
  "/static/portal.css",
  "/static/pwa.js",
  "/static/icon.svg",
  "/icon-192.png",
  "/icon-512.png",
  "/icon-maskable-512.png",
  "/apple-touch-icon.png"
]);

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_ASSETS))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys.filter((key) => key !== CACHE_NAME).map((key) => caches.delete(key))
      )
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") {
    return;
  }

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) {
    return;
  }

  // Page navigations: always go to the live server; show /offline only on network failure.
  if (req.mode === "navigate") {
    event.respondWith(
      fetch(req).catch(() =>
        caches.match("/offline").then((cached) => cached || Response.error())
      )
    );
    return;
  }

  // Public static shell assets only (never personal data endpoints).
  if (SHELL_PATHS.has(url.pathname)) {
    event.respondWith(
      caches.match(req).then((cached) => {
        const networkFetch = fetch(req)
          .then((resp) => {
            if (resp && resp.status === 200) {
              const copy = resp.clone();
              caches.open(CACHE_NAME).then((cache) => cache.put(req, copy));
            }
            return resp;
          })
          .catch(() => cached);
        return cached || networkFetch;
      })
    );
  }
});
