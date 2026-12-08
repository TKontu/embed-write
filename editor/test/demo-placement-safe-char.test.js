// DE-12: DE-10's tests (demo-placement-safe.test.js) against the static page with the zone and score sidecar inlined.
globalThis.DEMO_STATIC_PAGE = true;
globalThis.DEMO_STATIC_CHAR = true;
await import('./demo-placement-safe.test.js');
