// DE-11: DE-10's tests (demo-placement-safe.test.js) against the static page build-static.js writes.
globalThis.DEMO_STATIC_PAGE = true;
await import('./demo-placement-safe.test.js');
