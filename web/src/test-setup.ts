import "@testing-library/jest-dom/vitest";

// CodeMirror measures text; jsdom Range has no geometry.
if (typeof Range !== "undefined") {
  Range.prototype.getClientRects = () => ({ length: 0, item: () => null, [Symbol.iterator]: [][Symbol.iterator] }) as unknown as DOMRectList;
  Range.prototype.getBoundingClientRect = () => new DOMRect(0, 0, 0, 0);
}

// Stub charts with a series count because jsdom lacks canvas and ResizeObserver.
// Chart options are tested separately.
vi.mock("./charts/Chart", async () => {
  const { createElement } = await import("react");
  const { lightTheme } = await import("./charts/theme");
  return {
    loadECharts: () => Promise.reject(new Error("no ECharts in jsdom")),
    Chart: ({ build, data, label }: { build: (d: unknown, t: unknown) => { series?: unknown[] }; data: unknown; label: string }) => {
      const option = build(data, lightTheme("ru"));
      return createElement("figure", { "aria-label": label, "data-series": Array.isArray(option.series) ? option.series.length : 0 });
    },
  };
});

// React Router passes a jsdom AbortSignal to Node's Request, which expects its own signal type.
// Omit the unused signal in tests to allow URL-filter navigation.
{
  const NativeRequest = globalThis.Request;
  globalThis.Request = class extends NativeRequest {
    constructor(input: RequestInfo | URL, init?: RequestInit) {
      if (init?.signal) {
        const { signal: _signal, ...rest } = init;
        void _signal;
        super(input, rest);
      } else {
        super(input, init);
      }
    }
  } as typeof Request;
}
