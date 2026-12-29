// D-216 / I9: Settings model, loopback URL validation, and Obsidian PluginSettingTab.

import { App, Plugin, PluginSettingTab, Setting } from 'obsidian';
import { assertLoopbackUrl, DEFAULT_BACKEND_URL } from './client';

export interface WorkbenchSettings {
  backendUrl: string;
  overlaysEnabled: boolean;
  showRoleTints: boolean;
  showMarginNotes: boolean;
}

export const DEFAULT_SETTINGS: Readonly<WorkbenchSettings> = Object.freeze({
  backendUrl: DEFAULT_BACKEND_URL,
  overlaysEnabled: true,
  showRoleTints: true,
  showMarginNotes: true,
});

export type UrlValidationResult =
  | { ok: true; normalized: string }
  | { ok: false; error: string };

export function validateBackendUrl(rawUrl: string): UrlValidationResult {
  try {
    const normalized = assertLoopbackUrl(rawUrl);
    return { ok: true, normalized };
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : 'Only local loopback URLs are permitted (I9).',
    };
  }
}

export interface WorkbenchPluginLike extends Plugin {
  settings: WorkbenchSettings;
  saveSettings(): Promise<void>;
  applySettingsChange(): void;
}

export class WorkbenchSettingTab extends PluginSettingTab {
  private readonly plugin: WorkbenchPluginLike;

  constructor(app: App, plugin: WorkbenchPluginLike) {
    super(app, plugin);
    this.plugin = plugin;
  }

  display(): void {
    const { containerEl } = this;
    containerEl.empty();
    containerEl.addClass('stw-settings');

    containerEl.createEl('h2', { text: 'Semantic Text Workbench' });
    containerEl.createEl('p', {
      cls: 'stw-settings-subtitle',
      text: 'Calm, completed-sentence-only writing overlays powered strictly by your local loopback analysis server.',
    });

    const errorEl = containerEl.createDiv({ cls: 'stw-settings-error' });
    errorEl.hidden = true;

    new Setting(containerEl)
      .setName('Local analysis server URL')
      .setDesc('Loopback only: http://127.0.0.1:<port>, http://localhost:<port>, or http://[::1]:<port>.')
      .addText((text) =>
        text
          .setPlaceholder(DEFAULT_BACKEND_URL)
          .setValue(this.plugin.settings.backendUrl)
          .onChange(async (value) => {
            const check = validateBackendUrl(value);
            if (!check.ok) {
              errorEl.textContent = check.error;
              errorEl.hidden = false;
              return;
            }
            errorEl.textContent = '';
            errorEl.hidden = true;
            this.plugin.settings.backendUrl = check.normalized;
            await this.plugin.saveSettings();
            this.plugin.applySettingsChange();
          }),
      );

    new Setting(containerEl)
      .setName('Enable calm overlays')
      .setDesc('Show subtle role tints on completed sentences and quiet paragraph margin notes.')
      .addToggle((toggle) =>
        toggle.setValue(this.plugin.settings.overlaysEnabled).onChange(async (value) => {
          this.plugin.settings.overlaysEnabled = value;
          await this.plugin.saveSettings();
          this.plugin.applySettingsChange();
        }),
      );

    new Setting(containerEl)
      .setName('Sentence role tints')
      .setDesc('Apply gentle background tints to completed, scored sentences without layout reflow.')
      .addToggle((toggle) =>
        toggle.setValue(this.plugin.settings.showRoleTints).onChange(async (value) => {
          this.plugin.settings.showRoleTints = value;
          await this.plugin.saveSettings();
          this.plugin.applySettingsChange();
        }),
      );

    new Setting(containerEl)
      .setName('Paragraph margin notes')
      .setDesc('Show at most one quiet note pill per completed paragraph when the caret is elsewhere.')
      .addToggle((toggle) =>
        toggle.setValue(this.plugin.settings.showMarginNotes).onChange(async (value) => {
          this.plugin.settings.showMarginNotes = value;
          await this.plugin.saveSettings();
          this.plugin.applySettingsChange();
        }),
      );
  }
}
