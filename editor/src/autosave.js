// ED-05: autosave with atomic writes. Saved bytes are getMarkdown() output (I1).
// createAutosave (autosave-core.js) drives the demo page; the Tauri shell (AP-01) will own file I/O.
import { open, rename, unlink } from 'node:fs/promises';
import { dirname, basename, join } from 'node:path';
import { randomBytes } from 'node:crypto';

/** Write `text` to `path` atomically: temp file in same dir, fsync, rename, fsync dir. */
export async function atomicWrite(path, text) {
  const dir = dirname(path);
  const tmp = join(dir, `.${basename(path)}.${process.pid}.${randomBytes(6).toString('hex')}.tmp`);
  let fh;
  try {
    fh = await open(tmp, 'wx');
    await fh.writeFile(text, 'utf8');
    await fh.sync();
    await fh.close();
    fh = undefined;
    await rename(tmp, path);
  } catch (err) {
    if (fh) await fh.close().catch(() => {});
    await unlink(tmp).catch(() => {});
    throw err;
  }
  // Persist the rename; directory fsync is unsupported on some platforms (e.g. Windows).
  let dh;
  try {
    dh = await open(dir, 'r');
    await dh.sync();
  } catch { /* not supported */ } finally {
    if (dh) await dh.close().catch(() => {});
  }
}

export { createAutosave } from './autosave-core.js';
