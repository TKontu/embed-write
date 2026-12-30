import { describe, expect, it } from 'vitest';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const srcDir = join(rootDir, 'src');
const distBundle = join(rootDir, 'dist', 'extension.js');

describe('D-217 shared-core parity & I9 offline bundle check', () => {
  it('imports shared UX policy directly from ../../editor/src/{ux-core,writing-mode}.js with zero copy-pasted definitions', () => {
    const srcFiles = readdirSync(srcDir).filter((f) => f.endsWith('.ts'));
    expect(srcFiles.length).toBeGreaterThanOrEqual(5);

    const allSource = srcFiles.map((f) => readFileSync(join(srcDir, f), 'utf8')).join('\n');

    expect(allSource).toContain('../../editor/src/ux-core.js');
    expect(allSource).toContain('../../editor/src/writing-mode.js');

    // Zero copy-pasted shared policy definitions
    const forbiddenLocalDefs = [
      /(?:const|let|var)\s+ROLE_SPECS\s*=/,
      /(?:const|let|var)\s+MARK_SPECS\s*=/,
      /(?:const|let|var)\s+FORBIDDEN_I8_RE\s*=/,
      /(?:const|let|var)\s+FORBIDDEN_D197_RE\s*=/,
      /function\s+assertLoopbackUrl\s*\(/,
      /function\s+selectParagraphGuidingNote\s*\(/,
      /function\s+splitCompletedSentences\s*\(/,
    ];

    for (const file of srcFiles) {
      const content = readFileSync(join(srcDir, file), 'utf8');
      for (const re of forbiddenLocalDefs) {
        expect(re.test(content), `Unexpected copy-pasted core symbol ${re} in src/${file}`).toBe(false);
      }
    }
  });

  it('built dist/extension.js exists and contains zero external URLs or CDNs (I9)', () => {
    expect(existsSync(distBundle), 'dist/extension.js must be built before running tests').toBe(true);
    const bundle = readFileSync(distBundle, 'utf8');
    expect(bundle.length).toBeGreaterThan(1000);

    // Every http(s):// literal in the bundle must be strictly loopback (127.0.0.1, localhost, [::1])
    // or the loopback template literal inside ux-core.js's assertLoopbackUrl.
    const urls = bundle.match(/https?:\/\/[^\s"'`\\<>)]+/gi) ?? [];
    for (const u of urls) {
      const isLoopback = /^http:\/\/(?:127\.0\.0\.1|localhost|\[::1\])(?::\d*|:)?(?:\/|$)/i.test(u)
        || u === 'http://${formattedHost}:${portNum}';
      expect(isLoopback, `Found non-loopback URL in built bundle: ${u}`).toBe(true);
    }
  });
});
