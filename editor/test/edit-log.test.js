// IA-05: Edit-log hook (invariant I7). Every accept, reject, and manual edit of machine text
// produces an EL-01-shaped edit-log entry without blocking typing (IA-03).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { EditorState, TextSelection } from '@milkdown/prose/state';
import { splitBlock, joinBackward } from '@milkdown/prose/commands';
import {
  parseMarkdown, assignIds, idPlugin, provenancePlugin, provenanceKey,
  provenanceChanges, provenanceOf,
} from 'docmodel';
import {
  editLogHookKey, EDIT_LOG_ACTIONS, editLogHookPlugin, assertProvenanceChangesLogged,
} from '../src/index.js';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const MARKDOWN = '# Title\n\nFirst para.\n\nSecond para.\n\nHuman para.\n';
const FIXED_NOW = () => '2026-12-15T19:00:00.000Z';

const baseDoc = () => assignIds(parseMarkdown(MARKDOWN));
const allNodes = (doc) => {
  const out = [];
  doc.descendants((node, pos) => {
    if (node.attrs.id) out.push({ id: node.attrs.id, pos, node });
  });
  return out;
};
const findBlock = (doc, text) => allNodes(doc).find((b) => b.node.isTextblock && b.node.textContent === text);

function makeHarness(opts = {}) {
  const entries = [];
  const errors = [];
  const doc = opts.doc ?? baseDoc();
  const pluginOpts = {
    onEntry: opts.onEntry ?? ((entry) => { entries.push(entry); }),
    onError: opts.onError ?? ((err) => { errors.push(err); }),
    now: opts.now ?? FIXED_NOW,
    ...(opts.getContext ? { getContext: opts.getContext } : {}),
  };
  let state = EditorState.create({
    doc,
    plugins: [idPlugin(), provenancePlugin(), editLogHookPlugin(pluginOpts)],
  });
  const apply = (tr) => {
    state = state.apply(tr);
    return state;
  };
  const runCmd = (command) => {
    let next = null;
    const ok = command(state, (tr) => { next = state.apply(tr); });
    assert.equal(ok, true);
    state = next;
    return state;
  };
  return { get state() { return state; }, entries, errors, apply, runCmd };
}

test('1. exports and option validation: editLogHookKey, frozen EDIT_LOG_ACTIONS, invalid onEntry rejected', () => {
  assert.ok(editLogHookKey);
  assert.deepEqual(EDIT_LOG_ACTIONS, ['accept', 'reject', 'edit']);
  assert.equal(Object.isFrozen(EDIT_LOG_ACTIONS), true);
  assert.equal(typeof editLogHookPlugin, 'function');
  assert.equal(typeof assertProvenanceChangesLogged, 'function');

  for (const bad of [undefined, null, {}, { onEntry: null }, { onEntry: 'fn' }, { onEntry: 42 }]) {
    assert.throws(() => editLogHookPlugin(bad), /onEntry/);
  }
  assert.throws(() => editLogHookPlugin({ onEntry: () => {}, getContext: 'bad' }), /getContext/);
  assert.throws(() => editLogHookPlugin({ onEntry: () => {}, onError: 123 }), /onError/);
  assert.throws(() => editLogHookPlugin({ onEntry: () => {}, now: 'bad' }), /now/);
});

test('2. insert registers snapshot without emitting a spurious log entry', () => {
  const h = makeHarness();
  const first = findBlock(h.state.doc, 'First para.');
  h.apply(h.state.tr.setMeta(provenanceKey, { machine: { run: 'run-1', ids: [first.id] } }));

  assert.equal(h.entries.length, 0);
  assert.equal(h.errors.length, 0);
  const changes = provenanceChanges(h.state);
  assert.equal(changes.length, 1);
  assert.equal(changes[0].cause, 'insert');
  assert.doesNotThrow(() => assertProvenanceChangesLogged(changes, h.entries));
});

test('3. accept produces valid EL-01-shaped entry with action accept, run id, candidate, final_text, UTC timestamp', () => {
  const h = makeHarness();
  const first = findBlock(h.state.doc, 'First para.');
  h.apply(h.state.tr.setMeta(provenanceKey, { machine: { run: 'run-42', ids: [first.id] } }));
  h.apply(h.state.tr.setMeta(provenanceKey, { accept: [first.id] }));

  assert.equal(h.entries.length, 1);
  const e = h.entries[0];
  assert.equal(e.action, 'accept');
  assert.equal(e.generation_run_id, 'run-42');
  assert.equal(e.node_id, first.id);
  assert.equal(e.from_kind, 'machine');
  assert.equal(e.to_kind, 'machine');
  assert.equal(e.cause, 'accept');
  assert.equal(e.candidate, 'First para.');
  assert.equal(e.final_text, 'First para.');
  assert.equal(e.original_text, '');
  assert.equal(e.genre, '');
  assert.equal(e.section_type, '');
  assert.equal(e.move, '');
  assert.deepEqual(e.panel_values, {});
  assert.equal(e.timestamp, '2026-12-15T19:00:00.000Z');
  assert.doesNotThrow(() => assertProvenanceChangesLogged(provenanceChanges(h.state), h.entries));
});

test('4. reject produces action reject for both text replacement and node deletion, and stops tracking', () => {
  const h = makeHarness();
  const first = findBlock(h.state.doc, 'First para.');
  const second = findBlock(h.state.doc, 'Second para.');
  h.apply(h.state.tr.setMeta(provenanceKey, { machine: { run: 'run-rej', ids: [first.id, second.id] } }));

  // Reject via text replacement (node survives as human)
  const trReplace = h.state.tr
    .insertText('Replaced human text.', first.pos + 1, first.pos + 1 + first.node.content.size)
    .setMeta(provenanceKey, { reject: [first.id] });
  h.apply(trReplace);

  assert.equal(h.entries.length, 1);
  assert.equal(h.entries[0].action, 'reject');
  assert.equal(h.entries[0].node_id, first.id);
  assert.equal(h.entries[0].from_kind, 'machine');
  assert.equal(h.entries[0].to_kind, 'human');
  assert.equal(h.entries[0].candidate, 'First para.');
  assert.equal(h.entries[0].final_text, 'Replaced human text.');
  assert.equal(h.entries[0].generation_run_id, 'run-rej');
  assert.doesNotThrow(() => assertProvenanceChangesLogged(provenanceChanges(h.state), [h.entries[0]]));

  // Subsequent edit on rejected node (now human) emits ZERO entries
  const firstAfter = findBlock(h.state.doc, 'Replaced human text.');
  h.apply(h.state.tr.insertText(' More.', firstAfter.pos + 1 + firstAfter.node.content.size));
  assert.equal(h.entries.length, 1);

  // Reject via deletion (node deleted, to_kind === null, final_text === '')
  const secondNow = findBlock(h.state.doc, 'Second para.');
  const trDelete = h.state.tr
    .delete(secondNow.pos, secondNow.pos + secondNow.node.nodeSize)
    .setMeta(provenanceKey, { reject: [secondNow.id] });
  h.apply(trDelete);

  assert.equal(h.entries.length, 2);
  assert.equal(h.entries[1].action, 'reject');
  assert.equal(h.entries[1].node_id, secondNow.id);
  assert.equal(h.entries[1].from_kind, 'machine');
  assert.equal(h.entries[1].to_kind, null);
  assert.equal(h.entries[1].candidate, 'Second para.');
  assert.equal(h.entries[1].final_text, '');
  assert.doesNotThrow(() => assertProvenanceChangesLogged(provenanceChanges(h.state), [h.entries[1]]));
});

test('5. manual edit of machine node (machine -> machine-edited) produces action edit with updated final_text', () => {
  const h = makeHarness();
  const first = findBlock(h.state.doc, 'First para.');
  h.apply(h.state.tr.setMeta(provenanceKey, { machine: { run: 'run-edit', ids: [first.id] } }));

  h.apply(h.state.tr.insertText(' edited', first.pos + 1 + first.node.content.size));

  assert.equal(h.entries.length, 1);
  const e = h.entries[0];
  assert.equal(e.action, 'edit');
  assert.equal(e.node_id, first.id);
  assert.equal(e.from_kind, 'machine');
  assert.equal(e.to_kind, 'machine-edited');
  assert.equal(e.generation_run_id, 'run-edit');
  assert.equal(e.candidate, 'First para.');
  assert.equal(e.final_text, 'First para. edited');
  assert.doesNotThrow(() => assertProvenanceChangesLogged(provenanceChanges(h.state), h.entries));
});

test('6. subsequent manual edit of already machine-edited node also produces action edit (I7)', () => {
  const h = makeHarness();
  const first = findBlock(h.state.doc, 'First para.');
  h.apply(h.state.tr.setMeta(provenanceKey, { machine: { run: 'run-sub', ids: [first.id] } }));

  // First edit: machine -> machine-edited
  h.apply(h.state.tr.insertText(' v2', first.pos + 1 + first.node.content.size));
  assert.equal(h.entries.length, 1);
  assert.equal(provenanceOf(h.state, first.id).kind, 'machine-edited');

  // Second edit: already machine-edited (provenancePlugin emits no new Change, hook must still log!)
  const updated = findBlock(h.state.doc, 'First para. v2');
  h.apply(h.state.tr.insertText(' v3', updated.pos + 1 + updated.node.content.size));
  assert.equal(provenanceChanges(h.state).length, 0);
  assert.equal(h.entries.length, 2);

  const e2 = h.entries[1];
  assert.equal(e2.action, 'edit');
  assert.equal(e2.node_id, first.id);
  assert.equal(e2.from_kind, 'machine-edited');
  assert.equal(e2.to_kind, 'machine-edited');
  assert.equal(e2.cause, 'edit');
  assert.equal(e2.generation_run_id, 'run-sub');
  assert.equal(e2.candidate, 'First para.');
  assert.equal(e2.final_text, 'First para. v2 v3');
});

test('7. deletion of a machine node produces action edit with to_kind null and final_text empty', () => {
  const h = makeHarness();
  const first = findBlock(h.state.doc, 'First para.');
  h.apply(h.state.tr.setMeta(provenanceKey, { machine: { run: 'run-del', ids: [first.id] } }));

  h.apply(h.state.tr.delete(first.pos, first.pos + first.node.nodeSize));

  assert.equal(h.entries.length, 1);
  const e = h.entries[0];
  assert.equal(e.action, 'edit');
  assert.equal(e.node_id, first.id);
  assert.equal(e.from_kind, 'machine');
  assert.equal(e.to_kind, null);
  assert.equal(e.generation_run_id, 'run-del');
  assert.equal(e.candidate, 'First para.');
  assert.equal(e.final_text, '');
  assert.doesNotThrow(() => assertProvenanceChangesLogged(provenanceChanges(h.state), h.entries));
});

test('8. split and merge of machine nodes preserve invariant I7 coverage', () => {
  const h = makeHarness();
  const first = findBlock(h.state.doc, 'First para.');
  h.apply(h.state.tr.setMeta(provenanceKey, { machine: { run: 'run-sm', ids: [first.id] } }));

  // Structural split of machine paragraph: no edit entry on split itself
  h.apply(h.state.tr.setSelection(TextSelection.create(h.state.doc, first.pos + 6)));
  h.runCmd(splitBlock);
  assert.equal(h.entries.length, 0);
  assert.doesNotThrow(() => assertProvenanceChangesLogged(provenanceChanges(h.state), h.entries));

  // Editing the newly split second half produces an edit entry with the inherited run id
  const secondHalf = findBlock(h.state.doc, ' para.');
  assert.ok(secondHalf);
  assert.notEqual(secondHalf.id, first.id);
  h.apply(h.state.tr.insertText('!', secondHalf.pos + 1 + secondHalf.node.content.size));
  assert.equal(h.entries.length, 1);
  assert.equal(h.entries[0].action, 'edit');
  assert.equal(h.entries[0].node_id, secondHalf.id);
  assert.equal(h.entries[0].generation_run_id, 'run-sm');
  assert.equal(h.entries[0].final_text, ' para.!');
  assert.doesNotThrow(() => assertProvenanceChangesLogged(provenanceChanges(h.state), [h.entries[0]]));

  // Merge secondHalf back into firstHalf (machine + machine-edited -> machine-edited)
  const beforeCount = h.entries.length;
  const secondHalfNow = findBlock(h.state.doc, ' para.!');
  h.apply(h.state.tr.setSelection(TextSelection.create(h.state.doc, secondHalfNow.pos + 1)));
  h.runCmd(joinBackward);
  const mergeEntries = h.entries.slice(beforeCount);
  assert.ok(mergeEntries.length >= 1);
  assert.doesNotThrow(() => assertProvenanceChangesLogged(provenanceChanges(h.state), mergeEntries));
});

test('9. pure human edits, selection-only, and unrelated meta transactions produce ZERO entries', () => {
  const h = makeHarness();
  const first = findBlock(h.state.doc, 'First para.');
  const human = findBlock(h.state.doc, 'Human para.');
  h.apply(h.state.tr.setMeta(provenanceKey, { machine: { run: 'run-zero', ids: [first.id] } }));

  // Pure human edit
  h.apply(h.state.tr.insertText(' typed', human.pos + 1 + human.node.content.size));
  // Selection-only transaction inside machine node
  h.apply(h.state.tr.setSelection(TextSelection.create(h.state.doc, first.pos + 2)));
  // Unrelated meta-only transaction
  h.apply(h.state.tr.setMeta('unrelated', { foo: 'bar' }));

  assert.equal(h.entries.length, 0);
  assert.equal(h.errors.length, 0);
});

test('10. getContext populates genre, section_type, move, original_text, candidate, panel_values', () => {
  const h = makeHarness({
    getContext: (nodeId) => ({
      genre: 'research-paper',
      section_type: 'introduction',
      move: 'establish-territory',
      original_text: 'Original draft text.',
      candidate: `Candidate for ${nodeId}`,
      panel_values: { grounding: 'supported', stance: 'neutral' },
    }),
  });
  const first = findBlock(h.state.doc, 'First para.');
  h.apply(h.state.tr.setMeta(provenanceKey, { machine: { run: 'run-ctx', ids: [first.id] } }));
  h.apply(h.state.tr.setMeta(provenanceKey, { accept: [first.id] }));

  assert.equal(h.entries.length, 1);
  const e = h.entries[0];
  assert.equal(e.genre, 'research-paper');
  assert.equal(e.section_type, 'introduction');
  assert.equal(e.move, 'establish-territory');
  assert.equal(e.original_text, 'Original draft text.');
  assert.equal(e.candidate, `Candidate for ${first.id}`);
  assert.equal(e.final_text, 'First para.');
  assert.deepEqual(e.panel_values, { grounding: 'supported', stance: 'neutral' });
});

test('11. throwing or rejecting onEntry routes to onError and never blocks dispatch or mutates doc', async () => {
  const syncErr = new Error('sync boom');
  const syncErrors = [];
  const hSync = makeHarness({
    onEntry: () => { throw syncErr; },
    onError: (e) => { syncErrors.push(e); },
  });
  const firstSync = findBlock(hSync.state.doc, 'First para.');
  hSync.apply(hSync.state.tr.setMeta(provenanceKey, { machine: { run: 'run-err1', ids: [firstSync.id] } }));
  assert.doesNotThrow(() => {
    hSync.apply(hSync.state.tr.insertText('!', firstSync.pos + 1 + firstSync.node.content.size));
  });
  assert.equal(syncErrors.length, 1);
  assert.equal(syncErrors[0], syncErr);
  assert.equal(findBlock(hSync.state.doc, 'First para.!').node.textContent, 'First para.!');

  // Async rejection
  const asyncErr = new Error('async boom');
  const asyncErrors = [];
  const hAsync = makeHarness({
    onEntry: () => Promise.reject(asyncErr),
    onError: (e) => { asyncErrors.push(e); },
  });
  const firstAsync = findBlock(hAsync.state.doc, 'First para.');
  hAsync.apply(hAsync.state.tr.setMeta(provenanceKey, { machine: { run: 'run-err2', ids: [firstAsync.id] } }));
  assert.doesNotThrow(() => {
    hAsync.apply(hAsync.state.tr.setMeta(provenanceKey, { accept: [firstAsync.id] }));
  });
  // Flush microtasks
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(asyncErrors.length, 1);
  assert.equal(asyncErrors[0], asyncErr);
});

test('12. assertProvenanceChangesLogged passes when logged and throws naming node/cause on any missing or invalid entry', () => {
  const changes = [
    { node: 'n1', from: 'human', to: 'machine', run: 'r1', cause: 'insert' },
    { node: 'n1', from: 'machine', to: 'machine-edited', run: 'r1', cause: 'edit' },
  ];
  const validEntry = {
    node_id: 'n1',
    action: 'edit',
    cause: 'edit',
    from_kind: 'machine',
    to_kind: 'machine-edited',
    generation_run_id: 'r1',
    genre: '',
    section_type: '',
    move: '',
    original_text: '',
    candidate: 'old',
    final_text: 'new',
    panel_values: {},
    timestamp: '2026-12-15T19:00:00.000Z',
  };

  assert.doesNotThrow(() => assertProvenanceChangesLogged(changes, [validEntry]));
  assert.throws(() => assertProvenanceChangesLogged(changes, []), /n1.*edit|edit.*n1/);
  assert.throws(() => assertProvenanceChangesLogged(changes, [{ ...validEntry, timestamp: '2026-12-15T19:00:00+02:00' }]), /n1/);
  assert.throws(() => assertProvenanceChangesLogged(changes, [{ ...validEntry, final_text: null }]), /n1/);
  assert.throws(() => assertProvenanceChangesLogged(changes, [{ ...validEntry, generation_run_id: 'wrong' }]), /n1/);
});

test('13. Python EL-01 schema compatibility: serialized JSON entries validate against editlog/schema.py', () => {
  const h = makeHarness({
    getContext: () => ({
      genre: 'article',
      section_type: 'methods',
      move: 'describe-sample',
      original_text: 'Original.',
      panel_values: { grounded: true, count: 2 },
    }),
  });
  const first = findBlock(h.state.doc, 'First para.');
  const second = findBlock(h.state.doc, 'Second para.');
  h.apply(h.state.tr.setMeta(provenanceKey, { machine: { run: 'run-el01', ids: [first.id, second.id] } }));
  h.apply(h.state.tr.setMeta(provenanceKey, { accept: [first.id] }));
  h.apply(h.state.tr.insertText(' refined', first.pos + 1 + first.node.content.size));
  h.apply(h.state.tr.setMeta(provenanceKey, { reject: [second.id] }));

  assert.equal(h.entries.length, 3);
  const payload = JSON.stringify(h.entries);
  const pyScript = [
    'import json, sys',
    'from editlog.schema import EditLogEntry, validate_entry',
    'items = json.loads(sys.stdin.read())',
    'assert len(items) == 3, len(items)',
    'field_names = EditLogEntry.field_names()',
    'for raw in items:',
    '    kwargs = {k: raw[k] for k in field_names}',
    '    validate_entry(EditLogEntry(**kwargs))',
    'print("EL01_OK", len(items))',
  ].join('\n');
  const out = execFileSync('python3', ['-c', pyScript], {
    input: payload,
    encoding: 'utf8',
    env: { ...process.env, PYTHONPATH: REPO_ROOT },
  });
  assert.equal(out.trim(), 'EL01_OK 3');
});

test('14. isValidEl01Entry recursively rejects nested NaN/Infinity, non-JSON values, and cyclic panel_values', () => {
  const changes = [
    { node: 'n1', from: 'machine', to: 'machine-edited', run: 'r1', cause: 'edit' },
  ];
  const baseEntry = {
    node_id: 'n1',
    action: 'edit',
    cause: 'edit',
    from_kind: 'machine',
    to_kind: 'machine-edited',
    generation_run_id: 'r1',
    genre: '',
    section_type: '',
    move: '',
    original_text: '',
    candidate: 'old',
    final_text: 'new',
    timestamp: '2026-12-15T19:00:00.000Z',
  };

  // Valid deeply nested finite JSON panel_values passes
  assert.doesNotThrow(() => assertProvenanceChangesLogged(changes, [{
    ...baseEntry,
    panel_values: { nested: { list: [1, -2.5, 0, true, false, null, 'ok'] }, flag: true },
  }]));

  // Cyclic object and cyclic array must be rejected cleanly (no stack overflow)
  const cyclicObj = { label: 'loop' };
  cyclicObj.self = cyclicObj;
  const cyclicArr = [];
  cyclicArr.push(cyclicArr);

  const badPanels = [
    { nested: { score: Number.NaN } },
    { nested: [1, Number.POSITIVE_INFINITY] },
    { nested: { deep: { val: Number.NEGATIVE_INFINITY } } },
    { nested: { missing: undefined } },
    { nested: { fn: () => 1 } },
    { nested: { sym: Symbol('s') } },
    { nested: { big: 10n } },
    cyclicObj,
    { list: cyclicArr },
  ];

  for (const panel_values of badPanels) {
    assert.throws(
      () => assertProvenanceChangesLogged(changes, [{ ...baseEntry, panel_values }]),
      /n1/,
    );
  }
});

test('15. invalid custom now() timestamp routes Error to onError without emitting corrupt entry or blocking edit', () => {
  const badTimestamps = [
    'not-a-timestamp',
    '2026-12-15T19:00:00+02:00',
    '2026-12-15T19:00:00',
    '2026-02-30T00:00:00Z',
    '',
    12345,
    null,
  ];

  for (const badTs of badTimestamps) {
    const h = makeHarness({ now: () => badTs });
    const first = findBlock(h.state.doc, 'First para.');
    h.apply(h.state.tr.setMeta(provenanceKey, { machine: { run: 'run-bad-ts', ids: [first.id] } }));

    // Edit must not throw (non-blocking per IA-03)
    assert.doesNotThrow(() => {
      h.apply(h.state.tr.insertText(' edited', first.pos + 1 + first.node.content.size));
    });

    // Document mutation succeeded
    assert.equal(findBlock(h.state.doc, 'First para. edited').node.textContent, 'First para. edited');
    // No corrupt entry emitted
    assert.equal(h.entries.length, 0, `expected 0 entries for invalid now() value: ${String(badTs)}`);
    // Descriptive Error routed to onError
    assert.equal(h.errors.length, 1, `expected 1 error for invalid now() value: ${String(badTs)}`);
    assert.ok(h.errors[0] instanceof Error);
    assert.match(h.errors[0].message, /timestamp|UTC|ISO-8601/i);
  }
});
