// ED-05: debounced, serialized autosave; no Node import, so the demo page (browser) can load it.
// src/autosave.js re-exports it beside atomicWrite.
/**
 * Debounced, serialized autosave.
 * @param {{ getMarkdown: () => string, write: (text: string) => Promise<void>, delayMs?: number }} opts
 */
export function createAutosave({ getMarkdown, write, delayMs = 1000 }) {
  let lastWritten;
  let timer = null;
  let chain = Promise.resolve();
  let disposed = false;

  const writeIfChanged = async () => {
    const text = getMarkdown();
    if (text === lastWritten) return;
    await write(text);
    lastWritten = text;
  };

  function flush() {
    if (timer) { clearTimeout(timer); timer = null; }
    const run = chain.then(writeIfChanged);
    chain = run.catch(() => {});
    return run;
  }

  function schedule() {
    if (disposed) return;
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => { timer = null; flush().catch(() => {}); }, delayMs);
  }

  function dispose() {
    disposed = true;
    if (timer) { clearTimeout(timer); timer = null; }
  }

  return { schedule, flush, dispose };
}
