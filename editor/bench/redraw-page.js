// Browser side of EP-02. Keep one observer connected from first focus to final drain.
import { TextSelection } from '@milkdown/prose/state';
import { createEditor, setSignals, signalDecorationsPlugin, updateSignalOverlay } from '../src/index.js';
import { views } from '../src/render.js';
import { judge, kindOf, rootClass } from './redraw-rule.js';

const root = document.getElementById('editor');
const { view } = await createEditor({ root, markdown: await (await fetch('/bench-document.md')).text() });
view.dispatch(view.state.tr);
view.updateState(view.state.reconfigure({
  plugins: [...view.state.plugins, signalDecorationsPlugin(() => [], { initiallyOn: false })],
}));
const command = fn => {
  if (!fn(view.state, view.dispatch)) throw new Error('overlay command refused');
};
let signals = [];
view.state.doc.forEach((node, pos, i) => {
  if (i % 3) return;
  const k = i / 3;
  signals.push({ node_id: node.attrs.id, kind: 'm' + k % 5, confidence: (k % 10) / 10,
    layer: k % 2 ? 'confirmed' : 'provisional', level: 'paragraph' });
});
command(updateSignalOverlay({ on: true, granularity: 'paragraph', signals }));

const blocks = () => [...view.dom.children];
const shown = () => blocks().flatMap((b, i) => b.matches('.signal') ? [i] : []);
const originalShown = shown();
const initial = blocks();
const blockNames = initial.map((_, i) => view.state.doc.child(i).type.name);
const paragraphs = initial.map((b, i) => i).filter(i => view.state.doc.child(i).type.name === 'paragraph');
const nearest = (indices, want) => indices.reduce((a,b) => Math.abs(b-want) < Math.abs(a-want) ? b : a);
const sites = [0, initial.length / 2, initial.length - 1].flatMap((want, p) => {
  const tinted = nearest(paragraphs.filter(i => i % 12 === 6 && initial[i].matches('.signal')), want);
  const untinted = nearest(paragraphs.filter(i => !initial[i].matches('.signal')), tinted);
  return [tinted, untinted].map((index, j) => ({ index, place: ['start','middle','end'][p],
    blockKind: j ? 'untinted paragraph' : 'tinted paragraph' }));
});
view.focus();
if (!view.hasFocus()) throw new Error('editor did not get focus');

const ids = new WeakMap();
let next = 0;
function id(node) {
  if (!ids.has(node)) ids.set(node, ++next);
  return ids.get(node);
}
const constructors = views(document).nodeViews;
function redraw() {
  const nodeViews = Object.fromEntries(constructors.map(([name, ctor]) => [name, (...args) => ctor(...args)]));
  view.setProps({ nodeViews });
}
const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
const attrs = node => [...node.attributes].filter(a => a.name === 'class' || a.name.startsWith('data-signal-'))
  .map(a => a.name + '=' + a.value).sort().join('\n');
const bump = (counts, key) => { counts[key] = (counts[key] ?? 0) + 1; };

// Collect before as well as after ancestry. Chromium may already have detached a target
// when the observer delivers a characterData or attributes record.
function remember(owners, nodes) {
  for (const block of nodes) {
    const walk = document.createTreeWalker(block, NodeFilter.SHOW_ALL);
    do { owners.set(walk.currentNode, block); } while (walk.nextNode());
  }
}
function normalize(record, owners) {
  const isRoot = record.target === view.dom;
  const block = owners.get(record.target);
  return { type: record.type, owner: isRoot ? 'root' : block ? id(block) : 'unattached',
    atBlock: record.target === block,
    ...(record.type === 'attributes' ? { attribute: record.attributeName } : {}),
    ...(isRoot && record.type === 'childList' ? { members: [...record.addedNodes, ...record.removedNodes].map(id) } : {}) };
}
function location(r, s) {
  if (r.owner === 'root') return rootClass(r) ? 'root.class (exempt)' : 'root';
  if (!s) return r.owner === 'unattached' ? 'unattached' : r.atBlock ? 'block' : 'inside block';
  if (r.owner === s.before[s.index]) return 'edited block';
  if (r.owner === s.second) return 'split or joined block';
  if (s.expected.includes(r.owner)) return 'signal target block';
  return 'elsewhere';
}
let active;
const outside = {};
function receive(records) {
  if (active) { active.raw.push(...records); return; }
  if (!records.length) return;
  const owners = new Map();
  remember(owners, blocks());
  for (const raw of records) {
    const r = normalize(raw, owners);
    bump(outside, r.type + ' / ' + location(r));
  }
}
const observer = new MutationObserver(receive);
observer.observe(view.dom, { childList: true, attributes: true, characterData: true, subtree: true });
const updateState = view.updateState;
view.updateState = function (state) {
  if (active) active.updates++;
  return updateState.call(this, state);
};
let sequence = 0;
let switchBlocks;

window.bench = {
  info: () => ({ sites, blocks: initial.length, initialShown: originalShown, signals: signals.length }),
  async place(index, reapply) {
    if (reapply) command(setSignals(signals));
    let pos = 0;
    for (let i = 0; i < index; i++) pos += view.state.doc.child(i).nodeSize;
    pos += 1 + (view.state.doc.child(index).content.size >> 1);
    view.focus();
    view.dispatch(view.state.tr.setSelection(TextSelection.create(view.state.doc, pos)).scrollIntoView());
    await frame();
    if (!view.hasFocus()) throw new Error('editor lost focus');
  },
  begin(action, index) {
    receive(observer.takeRecords());
    const nodes = blocks();
    const owners = new Map();
    remember(owners, nodes);
    active = { action, index, owners, before: nodes.map(id), raw: [], expected: [], updates: 0,
      doc: view.state.doc, tinted: index != null && nodes[index].matches('.signal'),
      oldAttrs: index == null ? null : attrs(nodes[index]) };
    if (kindOf[action] === 'signals') {
      const shownBlocks = shown();
      const targets = action === 'one' ? [shownBlocks[sequence++ % shownBlocks.length]] : shownBlocks;
      if (!targets.length || targets.includes(undefined)) throw new Error('no shown signals to change');
      const targetIds = new Set(targets.map(i => view.state.doc.child(i).attrs.id));
      signals = signals.map(s => targetIds.has(s.node_id)
        ? { ...s, confidence: (Math.round(s.confidence * 10) + 1) % 10 / 10 } : s);
      const values = new Map(signals.map(s => [s.node_id, String(s.confidence)]));
      active.targetIndices = targets;
      active.expected = targets.map(i => id(nodes[i]));
      active.values = targets.map(i => [i, values.get(view.state.doc.child(i).attrs.id)]);
      command(action === 'combined' ? updateSignalOverlay({ on: true, granularity: 'paragraph', signals }) : setSignals(signals));
    } else if (kindOf[action] === 'switch') {
      if (action === 'off') switchBlocks = shown();
      active.targetIndices = switchBlocks;
      active.expected = switchBlocks.map(i => id(nodes[i]));
      command(updateSignalOverlay({ on: action === 'on' }));
    }
  },
  async end(control) {
    if (control) redraw();
    await frame();
    receive(observer.takeRecords());
    const s = active;
    active = null;
    const nodes = blocks();
    s.after = nodes.map(id);
    remember(s.owners, nodes);
    s.records = s.raw.map(r => normalize(r, s.owners));
    let lost = false;
    let tintAfter = null;
    if (s.index != null) {
      // Text plus block boundaries distinguishes split/join even when the words stay the same.
      const doc = view.state.doc;
      lost = doc.childCount === s.doc.childCount && doc.textBetween(0, doc.content.size, '\n') ===
        s.doc.textBetween(0, s.doc.content.size, '\n');
      s.delta = (doc.maybeChild(s.index)?.textContent.length ?? 0) - s.doc.child(s.index).textContent.length;
      s.attrsSame = nodes[s.index] && attrs(nodes[s.index]) === s.oldAttrs;
      tintAfter = !!nodes[s.index]?.matches('.signal');
      if (s.action === 'enter' || s.action === 'join') s.second = (s.action === 'enter' ? s.after : s.before)[s.index + 1];
    } else if (s.values) {
      s.valuesMatch = s.values.every(([i,v]) => nodes[i]?.matches('.signal') && nodes[i].dataset.signalConfidence === v);
    } else {
      const expected = s.action === 'on' ? switchBlocks : [];
      const actual = shown();
      s.valuesMatch = expected.length === actual.length && expected.every((v,i) => actual[i] === v);
    }
    const records = {};
    for (const r of s.records) bump(records, r.type + ' / ' + location(r, s));
    return { updates: s.updates, records, faults: judge(s), lost,
      targets: s.targetIndices?.map(i => ({ index: i, blockKind: blockNames[i] })),
      splitTintLost: s.action === 'enter' && s.tinted && !tintAfter,
      splitWasTinted: s.action === 'enter' && s.tinted };
  },
  async finish() {
    await frame();
    receive(observer.takeRecords());
    observer.disconnect();
    return outside;
  },
};
