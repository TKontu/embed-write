// @ts-check
// RE-03: section-level margin-ribbon markers (missing, misplaced, foreign).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { setupDom } from './dom.js';

setupDom();
const {
  SECTION_MARKERS,
  createEditor,
  signalDecorations,
  signalDecorationsPlugin,
  setSignals,
  updateSignalOverlay,
  signalOverlayKey,
} = await import('../src/index.js');
const decorationsMod = await import('../src/decorations.js');
const { parseMarkdown, assignIds } = await import('docmodel');

const doc = assignIds(parseMarkdown('# Section Heading\n\nFirst para.\n\nSecond para.\n\nThird para.\n\nFourth para.\n'));
/** @type {Array<{ id: string, pos: number, node: any }>} */
const blocks = [];
doc.descendants((n, pos) => {
  if (n.attrs.id) blocks.push({ id: n.attrs.id, pos, node: n });
});

/** @param {string} node_id @param {Record<string, unknown>} [over] */
const sig = (node_id, over = {}) => ({
  node_id,
  level: 'section',
  kind: 'context',
  confidence: 0.9,
  layer: 'confirmed',
  ...over,
});

test('SECTION_MARKERS is frozen and equals [missing, misplaced, foreign], exported from decorations.js and index.js', () => {
  assert.ok(Object.isFrozen(SECTION_MARKERS), 'SECTION_MARKERS must be frozen');
  assert.deepEqual(SECTION_MARKERS, ['missing', 'misplaced', 'foreign']);
  assert.strictEqual(SECTION_MARKERS, decorationsMod.SECTION_MARKERS);
});

test('signalDecorations emits data-signal-marker for valid markers and omits it when absent or undefined', () => {
  const plain = signalDecorations(doc, [sig(blocks[1].id)]).find();
  assert.equal(plain.length, 1);
  assert.equal('data-signal-marker' in plain[0].type.attrs, false);

  const undef = signalDecorations(doc, [sig(blocks[1].id, { marker: undefined })]).find();
  assert.equal(undef.length, 1);
  assert.equal('data-signal-marker' in undef[0].type.attrs, false);

  for (const [i, marker] of SECTION_MARKERS.entries()) {
    const found = signalDecorations(doc, [sig(blocks[i + 1].id, { marker })]).find();
    assert.equal(found.length, 1);
    const attrs = found[0].type.attrs;
    assert.equal(attrs['data-signal-marker'], marker);
    assert.equal(attrs['data-signal-level'], 'section');
    // I3: no inline style attribute
    assert.equal('style' in attrs, false);
    // No extra classes beyond signal / signal-<layer> / signal-<strength>
    assert.equal(attrs.class, 'signal signal-confirmed signal-strong');
  }
});

test('signalDecorations and viewport mode throw on invalid marker values', () => {
  const badValues = [null, '', 'bad', 'error', 'wrong', 123, true, {}, []];
  for (const bad of badValues) {
    assert.throws(
      () => signalDecorations(doc, [sig(blocks[1].id, { marker: bad })]),
      /marker/i,
      `expected throw for whole-doc marker=${String(bad)}`,
    );
    assert.throws(
      () => signalDecorations(doc, [sig(blocks[1].id, { marker: bad })], { viewport: { from: 0, to: doc.content.size } }),
      /marker/i,
      `expected throw for viewport marker=${String(bad)}`,
    );
  }
});

test('setSignals and updateSignalOverlay validate markers, emit data-signal-marker in DOM, and apply 0 doc steps', async () => {
  for (const bad of [null, '', 'bad', 123]) {
    assert.throws(() => setSignals([sig(blocks[1].id, { marker: bad })]), /marker/i);
    assert.throws(() => updateSignalOverlay({ signals: [sig(blocks[1].id, { marker: bad })] }), /marker/i);
  }

  const root = document.body.appendChild(document.createElement('div'));
  const ed = await createEditor({
    root,
    markdown: '# Heading\n\nAlpha block.\n\nBeta block.\n\nGamma block.\n\nDelta block.\n',
  });
  try {
    ed.view.dispatch(ed.view.state.tr.setMeta('touch', true));
    /** @type {string[]} */
    const ids = [];
    ed.view.state.doc.descendants((n) => {
      if (typeof n.attrs.id === 'string') ids.push(n.attrs.id);
    });
    assert.ok(ids.length >= 5);

    const plugin = signalDecorationsPlugin(() => [], { initialGranularity: 'section' });
    ed.view.updateState(ed.view.state.reconfigure({ plugins: [...ed.view.state.plugins, plugin] }));

    let docSteps = 0;
    /** @param {import('prosemirror-state').Transaction} tr */
    const dispatch = (tr) => {
      docSteps += tr.steps.length;
      ed.view.dispatch(tr);
    };

    const initialSignals = [
      sig(ids[1], { kind: 'context' }),
      sig(ids[2], { kind: 'gap', marker: 'missing' }),
      sig(ids[3], { kind: 'method', marker: 'misplaced' }),
      sig(ids[4], { kind: 'finding', marker: 'foreign' }),
    ];
    assert.equal(setSignals(initialSignals)(ed.view.state, dispatch), true);
    assert.equal(docSteps, 0, 'setSignals must emit 0 document steps');

    const decorated = [...ed.view.dom.querySelectorAll('[data-signal-level="section"]')];
    assert.equal(decorated.length, 4);
    assert.equal(decorated[0].getAttribute('data-signal-marker'), null);
    assert.equal(decorated[1].getAttribute('data-signal-marker'), 'missing');
    assert.equal(decorated[2].getAttribute('data-signal-marker'), 'misplaced');
    assert.equal(decorated[3].getAttribute('data-signal-marker'), 'foreign');

    // I3: zero inline style attributes; I8: non-directive attribute names only
    for (const el of decorated) {
      assert.equal(el.getAttribute('style'), null, 'I3: no inline colour styles');
      for (const attr of el.getAttributeNames()) {
        assert.doesNotMatch(attr, /error|fault|score|wrong|bad/i, `I8: non-directive attribute ${attr}`);
      }
    }

    // Toggle marker values via updateSignalOverlay with 0 doc steps
    assert.equal(
      updateSignalOverlay({
        signals: [
          sig(ids[1], { kind: 'context', marker: 'foreign' }),
          sig(ids[2], { kind: 'gap' }),
        ],
      })(ed.view.state, dispatch),
      true,
    );
    assert.equal(docSteps, 0, 'updateSignalOverlay must emit 0 document steps');
    const updated = [...ed.view.dom.querySelectorAll('[data-signal-level="section"]')];
    assert.equal(updated.length, 2);
    assert.equal(updated[0].getAttribute('data-signal-marker'), 'foreign');
    assert.equal(updated[1].getAttribute('data-signal-marker'), null);

    // Plugin state remains intact
    const st = signalOverlayKey.getState(ed.view.state);
    assert.equal(st?.granularity, 'section');
  } finally {
    await ed.destroy();
    root.remove();
  }
});

test('signals.css ::after rules distinguish missing, misplaced, and foreign by shape without touching block layout', () => {
  const css = readFileSync(new URL('../src/signals.css', import.meta.url), 'utf8');
  const code = css.replace(/\/\*[\s\S]*?\*\//g, '');
  const rules = [...code.matchAll(/([^{}]+)\{([^}]*)\}/g)].map((m) => ({
    sel: m[1].trim(),
    body: m[2],
  }));
  const declarations = (/** @type {string} */ body) => Object.fromEntries(
    body.split(';').map((d) => d.trim()).filter(Boolean)
      .map((d) => [d.slice(0, d.indexOf(':')).trim(), d.slice(d.indexOf(':') + 1).trim().replace(/\s+/g, ' ')]),
  );

  const afterRules = rules.flatMap((r, place) => r.sel.split(',').map((s) => s.trim())
    .filter((s) => s.endsWith('::after'))
    .map((sel) => ({ sel: sel.slice(0, -'::after'.length), place, body: r.body })));

  assert.ok(afterRules.length >= 4, 'expected base ::after rule plus 3 marker-specific rules');

  /** @param {string} level @param {string | undefined} marker */
  const resolveAfter = (level, marker) => {
    const el = document.createElement('p');
    el.className = 'signal signal-confirmed signal-strong';
    el.setAttribute('data-signal-level', level);
    el.setAttribute('data-signal-layer', 'confirmed');
    el.setAttribute('data-signal-strength', 'strong');
    if (marker !== undefined) el.setAttribute('data-signal-marker', marker);
    const weight = (/** @type {string} */ sel) => (sel.match(/\.|\[/g) ?? []).length;
    const hits = afterRules
      .filter((h) => el.matches(h.sel))
      .map((h) => ({ ...h, w: weight(h.sel) }))
      .sort((a, b) => a.w - b.w || a.place - b.place);
    return Object.assign({}, ...hits.map((h) => declarations(h.body)));
  };

  // Plain section block and non-section levels get no ::after declarations
  assert.deepEqual(resolveAfter('section', undefined), {});
  for (const level of ['paragraph', 'sentence']) {
    for (const marker of SECTION_MARKERS) {
      assert.deepEqual(resolveAfter(level, marker), {}, `no ::after marker at level=${level}`);
    }
  }

  // All three section markers have ::after content, absolute positioning, pointer-events: none, and distinct shapes
  /** @type {Record<string, Record<string, string>>} */
  const resolved = {};
  for (const marker of SECTION_MARKERS) {
    const decls = resolveAfter('section', marker);
    assert.equal(decls.content, '""');
    assert.equal(decls.position, 'absolute');
    assert.equal(decls['pointer-events'], 'none');
    assert.equal('transition' in decls, false);
    assert.equal('animation' in decls, false);
    assert.equal('opacity' in decls, false);
    resolved[marker] = decls;
  }

  const shapeSignature = (/** @type {Record<string, string>} */ d) => JSON.stringify({
    width: d.width ?? '',
    height: d.height ?? '',
    border: d.border ?? '',
    borderTop: d['border-top'] ?? '',
    borderRadius: d['border-radius'] ?? '',
    transform: d.transform ?? '',
  });
  const signatures = new Set(SECTION_MARKERS.map((m) => shapeSignature(resolved[m])));
  assert.equal(signatures.size, 3, 'missing, misplaced, and foreign must have 3 distinct CSS shapes');
});
