import { describe, expect, it, vi } from 'vitest';
import type { EditorView } from '@codemirror/view';
import { MarkdownView } from 'obsidian';
import {
  markIntentionalEffect,
  setOverlayConfigEffect,
} from '../src/cm6-extension';
import { WORKBENCH_VIEW_TYPE } from '../src/side-view';
import SemanticTextWorkbenchPlugin from '../src/main';

function makeMockCM6View() {
  const dispatched: Array<{ effects: unknown }> = [];
  const view = {
    dispatch: vi.fn((tr: { effects: unknown }) => {
      dispatched.push(tr);
    }),
  } as unknown as EditorView;
  return { view, dispatched };
}

describe('SemanticTextWorkbenchPlugin multi-leaf settings & sidebar-focused targeting', () => {
  it('applies settings changes to all open Markdown leaves and routes sidebar Mark intentional to last active Markdown view', async () => {
    const cmA = makeMockCM6View();
    const cmB = makeMockCM6View();

    const mdViewA = new (MarkdownView as unknown as new (cm: EditorView) => MarkdownView)(cmA.view);
    const mdViewB = new (MarkdownView as unknown as new (cm: EditorView) => MarkdownView)(cmB.view);

    const leafA = { view: mdViewA };
    const leafB = { view: mdViewB };
    const sideLeaf = { view: { kind: 'side' } };

    let activeView: MarkdownView | null = mdViewA;
    let openMarkdownLeaves: Array<{ view: unknown }> = [leafA, leafB];
    const leafChangeListeners: Array<(leaf: { view: unknown } | null) => void> = [];

    const workspace = {
      getActiveViewOfType: vi.fn((type: unknown) => (type === MarkdownView ? activeView : null)),
      getLeavesOfType: vi.fn((type: string) => (type === 'markdown' ? openMarkdownLeaves : [])),
      on: vi.fn((event: string, cb: (leaf: { view: unknown } | null) => void) => {
        if (event === 'active-leaf-change') {
          leafChangeListeners.push(cb);
        }
        return { event, cb };
      }),
      detachLeavesOfType: vi.fn(),
      getRightLeaf: vi.fn(),
      revealLeaf: vi.fn(),
    };

    const app = { workspace };
    const plugin = new SemanticTextWorkbenchPlugin(app as any, {} as any);

    let sideViewFactory: ((leaf: any) => any) | null = null;
    plugin.registerView = vi.fn((type: string, factory: (leaf: any) => any) => {
      if (type === WORKBENCH_VIEW_TYPE) {
        sideViewFactory = factory;
      }
    });

    await plugin.onload();
    expect(sideViewFactory).not.toBeNull();

    // User switches from Markdown leaf A to Markdown leaf B
    activeView = mdViewB;
    for (const cb of leafChangeListeners) cb(leafB);

    // User clicks into WorkbenchSideView (sidebar now has focus; active MarkdownView is null)
    activeView = null;
    for (const cb of leafChangeListeners) cb(sideLeaf);

    // Instantiate the registered sidebar view and trigger its onMarkIntentional callback
    const sideView = sideViewFactory!(sideLeaf);
    const pair = { first: 'p1', second: 'p2' };
    sideView.onMarkIntentional(pair);

    expect(cmB.dispatched).toHaveLength(1);
    expect(cmA.dispatched).toHaveLength(0);
    const bEffect = cmB.dispatched[0].effects as { is: (t: unknown) => boolean; value: unknown };
    expect(bEffect.is(markIntentionalEffect)).toBe(true);
    expect(bEffect.value).toEqual(pair);

    // If leaf B is closed while sidebar stays focused, fallback targets remaining open leaf A
    openMarkdownLeaves = [leafA];
    sideView.onMarkIntentional({ first: 'p1', second: 'p3' });
    expect(cmA.dispatched).toHaveLength(1);
    const aMarkEffect = cmA.dispatched[0].effects as { is: (t: unknown) => boolean; value: unknown };
    expect(aMarkEffect.is(markIntentionalEffect)).toBe(true);
    expect(aMarkEffect.value).toEqual({ first: 'p1', second: 'p3' });

    // Re-open both leaves and toggle settings while Settings modal has focus (activeView === null)
    openMarkdownLeaves = [leafA, leafB];
    plugin.settings.overlaysEnabled = false;
    plugin.settings.showRoleTints = false;
    plugin.settings.showMarginNotes = false;
    plugin.applySettingsChange();

    expect(cmA.dispatched).toHaveLength(2);
    expect(cmB.dispatched).toHaveLength(2);
    for (const dispatched of [cmA.dispatched[1], cmB.dispatched[1]]) {
      const cfgEffect = dispatched.effects as { is: (t: unknown) => boolean; value: unknown };
      expect(cfgEffect.is(setOverlayConfigEffect)).toBe(true);
      expect(cfgEffect.value).toEqual({
        overlaysEnabled: false,
        showRoleTints: false,
        showMarginNotes: false,
      });
    }
  });
});
