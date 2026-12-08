// @ts-check
// DE-17 (D-050): the placement page's light and dark palettes, the one source of truth. The page
// reads them as CSS custom properties (paletteCss, injected by editor/demo/app.js); the contrast test
// (editor/test/palette-contrast.test.js) reads PALETTE itself and computes WCAG 2 ratios. demo.css and
// characterisation.js name only the custom properties, never a colour of these marks.
// Hues: Okabe-Ito (colour-blind safe), lightness changed per theme so each mark passes its ratio.

/** Zone names, in the sidecar's order. */
export const ZONES = ['frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict', 'other'];
/** Epistemic dimensions (highlight fills). */
export const DIMS = ['general_particular', 'attribution_frame', 'prescriptive_descriptive', 'hedged_asserted'];

/**
 * Per theme. `bg`/`text`: page background and body text. `zone`: solid band colours; `probeAlpha`:
 * the probe's lighter striped band, drawn at this opacity over the background. `hl`: highlight fills
 * (with alpha); `hlUnderline`: hedged's underline. `sugg*`: the placement suggestion's outline (also
 * its underline and ◆ mark) and fill. `other`: the other-paragraph outline. `banner*`, `panel*`,
 * `current*`, `legend*`: UI surfaces and their text; `line`, `shadow`: borders and the open limits text's shadow.
 */
export const PALETTE = {
  light: {
    bg: '#ffffff', text: '#1b1b1b',
    zone: { frame: '#b36200', grounding: '#1f7fbf', method: '#00805c', findings: '#857600',
      reasoning: '#003f80', verdict: '#b0457f', other: '#5c5c5c' },
    probeAlpha: 0.8,
    hl: { general_particular: '#56b4e966', attribution_frame: '#e69f0066',
      prescriptive_descriptive: '#cc79a75c', hedged_asserted: '#009e734d' },
    hlUnderline: '#00805c',
    sugg: '#c24e00', suggFill: '#d55e0014',
    other: '#9a5a00',
    bannerBg: '#fbf7ee', bannerText: '#1b1b1b', bannerEdge: '#8a6d3b',
    panelBg: '#ffffff', panelText: '#1b1b1b', panelMuted: '#555555',
    currentBg: '#fbf7ee', currentEdge: '#8a6d3b',
    legendBg: '#ffffff', legendText: '#1b1b1b', legendMuted: '#4a4a4a', legendSwatch: '#555555',
    line: '#88888844', shadow: '#00000033',
  },
  dark: {
    bg: '#121418', text: '#f2f2f2',
    zone: { frame: '#f0a830', grounding: '#6cc4f5', method: '#2fc79a', findings: '#f4e85a',
      reasoning: '#5b9dff', verdict: '#e48cc0', other: '#b8b8b8' },
    probeAlpha: 0.8,
    hl: { general_particular: '#7cc8f554', attribution_frame: '#f5c04a4d',
      prescriptive_descriptive: '#ea94c85c', hedged_asserted: '#3fd3a654' },
    hlUnderline: '#2fc79a',
    sugg: '#ff7a2e', suggFill: '#ff7a2e14',
    other: '#f0a830',
    bannerBg: '#2a2418', bannerText: '#ececec', bannerEdge: '#c9a46a',
    panelBg: '#121418', panelText: '#ececec', panelMuted: '#b0b0b0',
    currentBg: '#2a2418', currentEdge: '#c9a46a',
    legendBg: '#121418', legendText: '#ececec', legendMuted: '#bdbdbd', legendSwatch: '#b8b8b8',
    line: '#ffffff33', shadow: '#00000099',
  },
};

/** @param {any} p theme palette @returns {string} declarations */
function vars(p) {
  const out = [`--pg-bg: ${p.bg}`, `--pg-text: ${p.text}`, `--probe-alpha: ${p.probeAlpha}`,
    `--hl-underline: ${p.hlUnderline}`, `--sugg: ${p.sugg}`, `--sugg-fill: ${p.suggFill}`, `--other-outline: ${p.other}`];
  for (const z of ZONES) out.push(`--zone-${z}: ${p.zone[z]}`);
  for (const d of DIMS) out.push(`--hl-${d}: ${p.hl[d]}`);
  for (const k of ['bannerBg', 'bannerText', 'bannerEdge', 'panelBg', 'panelText', 'panelMuted', 'currentBg', 'currentEdge',
    'legendBg', 'legendText', 'legendMuted', 'legendSwatch', 'line', 'shadow']) out.push(`--${k.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}: ${p[k]}`);
  return out.join('; ');
}

/**
 * The custom properties: light by default, dark under prefers-color-scheme: dark, and either forced
 * by html[data-theme] (set from ?theme=). Caller: editor/demo/app.js (a <style id="palette-css">).
 */
export function paletteCss() {
  const light = vars(PALETTE.light), dark = vars(PALETTE.dark);
  return [
    `:root { ${light}; }`,
    `@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { ${dark}; } }`,
    `:root[data-theme="light"] { color-scheme: light; ${light}; }`,
    `:root[data-theme="dark"] { color-scheme: dark; ${dark}; }`,
  ].join('\n');
}

/**
 * `?theme=dark` / `?theme=light` forces a theme; anything else follows the system. Caller: editor/demo/app.js.
 * @param {string} search location.search
 * @returns {'light' | 'dark' | null}
 */
export function themeFromSearch(search) {
  const t = new URLSearchParams(search ?? '').get('theme');
  return t === 'light' || t === 'dark' ? t : null;
}
