// Minimal offline VS Code API stub for Vitest unit tests.

export enum DecorationRangeBehavior {
  OpenOpen = 0,
  ClosedClosed = 1,
  OpenClosed = 2,
  ClosedOpen = 3,
}

export enum TextDocumentChangeReason {
  Undo = 1,
  Redo = 2,
}

export enum ConfigurationTarget {
  Global = 1,
  Workspace = 2,
  WorkspaceFolder = 3,
}

export class Position {
  constructor(
    public readonly line: number,
    public readonly character: number,
  ) {}
}

export class Range {
  constructor(
    public readonly start: Position,
    public readonly end: Position,
  ) {}
}

export class Selection extends Range {
  public readonly anchor: Position;
  public readonly active: Position;
  public readonly isEmpty: boolean;

  constructor(anchor: Position, active: Position) {
    super(anchor, active);
    this.anchor = anchor;
    this.active = active;
    this.isEmpty = anchor.line === active.line && anchor.character === active.character;
  }
}

export class MarkdownString {
  constructor(public readonly value = '') {}
}

export class ThemeColor {
  constructor(public readonly id: string) {}
}

export class Uri {
  constructor(
    public readonly scheme: string,
    public readonly path: string,
  ) {}

  get fsPath(): string {
    return this.path;
  }

  toString(): string {
    return `${this.scheme}:${this.path}`;
  }

  static parse(value: string): Uri {
    const idx = value.indexOf(':');
    if (idx === -1) return new Uri('file', value);
    return new Uri(value.slice(0, idx), value.slice(idx + 1));
  }
}

export class EventEmitter<T> {
  private readonly listeners = new Set<(e: T) => void>();
  readonly event = (listener: (e: T) => void) => {
    this.listeners.add(listener);
    return { dispose: () => this.listeners.delete(listener) };
  };
  fire(data: T): void {
    for (const l of this.listeners) l(data);
  }
  dispose(): void {
    this.listeners.clear();
  }
}

export const window = {
  activeTextEditor: undefined as unknown,
  createTextEditorDecorationType: (_opts: unknown) => ({
    key: 'stub-dec',
    dispose: () => {},
  }),
  showInformationMessage: async (..._args: unknown[]) => undefined,
  showWarningMessage: async (..._args: unknown[]) => undefined,
  showSaveDialog: async () => undefined,
  registerWebviewViewProvider: () => ({ dispose: () => {} }),
  onDidChangeTextEditorSelection: () => ({ dispose: () => {} }),
  onDidChangeActiveTextEditor: () => ({ dispose: () => {} }),
};

export const workspace = {
  getConfiguration: () => ({
    get: <T>(_key: string, defaultValue: T) => defaultValue,
    update: async () => {},
  }),
  registerTextDocumentContentProvider: () => ({ dispose: () => {} }),
  onDidChangeTextDocument: () => ({ dispose: () => {} }),
  onDidSaveTextDocument: () => ({ dispose: () => {} }),
  onDidCloseTextDocument: () => ({ dispose: () => {} }),
  onDidChangeConfiguration: () => ({ dispose: () => {} }),
  fs: {
    writeFile: async () => {},
  },
};

export const commands = {
  registerCommand: () => ({ dispose: () => {} }),
  executeCommand: async () => undefined,
};

export const env = {
  clipboard: {
    writeText: async () => {},
  },
};
