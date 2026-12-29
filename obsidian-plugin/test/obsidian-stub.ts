// Minimal runtime stub of the types-only `obsidian` package for Vitest unit tests.

export class App {}

export class WorkspaceLeaf {}

export class MarkdownView {
  editor: { cm?: unknown };
  constructor(cm?: unknown) {
    this.editor = { cm };
  }
}

export class ItemView {
  leaf: unknown;
  contentEl = {
    empty(): void {},
  };
  constructor(leaf: unknown) {
    this.leaf = leaf;
  }
}

export class PluginSettingTab {
  app: unknown;
  plugin: unknown;
  containerEl = {};
  constructor(app: unknown, plugin: unknown) {
    this.app = app;
    this.plugin = plugin;
  }
}

export class Plugin {
  app: any;
  manifest: any;
  constructor(app: any, manifest: any) {
    this.app = app;
    this.manifest = manifest;
  }
  registerEditorExtension(_ext: unknown): void {}
  registerEvent(_ref: unknown): void {}
  registerView(_type: string, _factory: unknown): void {}
  addSettingTab(_tab: unknown): void {}
  addCommand(_cmd: unknown): void {}
  async loadData(): Promise<unknown> {
    return null;
  }
  async saveData(_data: unknown): Promise<void> {}
}

export class Notice {
  constructor(public readonly message: string) {}
}

export class Setting {
  constructor(_el: unknown) {}
  setName(): this {
    return this;
  }
  setDesc(): this {
    return this;
  }
  addText(): this {
    return this;
  }
  addToggle(): this {
    return this;
  }
}

export async function requestUrl(): Promise<{ status: number; json: unknown; text: string }> {
  return { status: 200, json: {}, text: '{}' };
}
