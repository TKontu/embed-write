// Browser side of FP-03 (profile-browser.js serves and drives it): one step of profile-rule.js's PLAN at a time.
import { createEditor, signalDecorationsPlugin, updateSignalOverlay } from '../src/index.js';
import { CONTROL_MS, blockCount, jumpFault, jumpTop, madeUpSignals, offFault, openFault, shownFault } from './profile-rule.js';

const root = document.getElementById('editor');
const markdown = await (await fetch('/bench-document.md')).text();
const page = document.scrollingElement;
let view;
let signals;
/** The check of the last timed action, made only when asked: after its time and its counters are taken. */
let check;

const channel = new MessageChannel();
/** The first task after the second animation frame from now; `gap` is the time between the two frames. */
const twoFrames = () => new Promise((done) => {
  requestAnimationFrame((first) => requestAnimationFrame((second) => {
    channel.port1.onmessage = () => done({ at: performance.now(), gap: second - first });
    channel.port2.postMessage(0);
  }));
});
// The clock ticks in 0.1 ms; this drops only binary noise, so a time at a limit is at the limit.
const ms = (v) => Math.round(v * 1000) / 1000;

async function timed(action, control) {
  const { gap } = await twoFrames(); // idle
  let delay = null;
  if (control) requestAnimationFrame(() => {
    const from = performance.now();
    while (performance.now() - from < CONTROL_MS); // busy
    delay = [from, performance.now()];
  });
  const start = performance.now();
  await action();
  const returned = performance.now();
  const { at } = await twoFrames();
  return { time: ms(at - start), call: ms(returned - start), idle_gap: ms(gap),
    ...(control ? { delay: delay && delay.map((t) => ms(t - start)) } : {}) };
}

const overlay = (patch) => {
  if (!updateSignalOverlay(patch)(view.state, view.dispatch)) throw new Error('overlay command refused');
};

window.bench = {
  viewport: () => ({ width: innerWidth, height: innerHeight, scale: devicePixelRatio }),
  info: () => ({ blocks: view.state.doc.childCount, signals: signals.length, client_width: page.clientWidth,
    scroll_height: page.scrollHeight, inner_height: innerHeight,
    tint: getComputedStyle(root.querySelector('.signal')).backgroundColor }),
  untimed(step) {
    if (step.untimed === 'on') { overlay({ on: true }); return; }
    signals = madeUpSignals(view.state.doc);
    view.updateState(view.state.reconfigure({
      plugins: [...view.state.plugins, signalDecorationsPlugin(() => [], { initiallyOn: false })] }));
    overlay({ on: false, granularity: 'paragraph', signals });
  },
  timed(step, control) {
    const shown = (level) => () => shownFault(view.dom, signals, view.state.doc, level);
    if (step.kind === 'open') {
      check = () => openFault(view.state.doc, blockCount(markdown));
      return timed(async () => {
        ({ view } = await createEditor({ root, markdown }));
        view.dispatch(view.state.tr); // settles docmodel's block ids
      }, false);
    }
    if (step.kind === 'jump') {
      const top = jumpTop(step.j, page.scrollHeight, innerHeight);
      check = () => jumpFault(page.scrollTop, top);
      return timed(() => page.scrollTo({ top, behavior: 'instant' }), control);
    }
    if (step.kind === 'granularity') {
      check = shown(step.level);
      return timed(() => overlay({ granularity: step.level }), control);
    }
    check = step.kind === 'on' ? shown('paragraph') : () => offFault(document);
    return timed(() => overlay({ on: step.kind === 'on' }), control);
  },
  check: () => check(),
};
