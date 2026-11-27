import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// Proxy the API in development to keep requests same-origin.
const api = process.env.RAGGLET_API_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/v1": { target: api, changeOrigin: false } },
  },
  // Prebundle lazy-page dependencies to avoid on-demand rebuilds loading two React copies.

  optimizeDeps: {
    include: [
      "@radix-ui/react-dialog",
      "@radix-ui/react-dropdown-menu",
      "@radix-ui/react-tooltip",
      "@tanstack/react-table",
      "@codemirror/commands",
      "@codemirror/lang-yaml",
      "@codemirror/language",
      "@codemirror/lint",
      "@codemirror/search",
      "@codemirror/state",
      "@codemirror/view",
      "echarts/charts",
      "echarts/components",
      "echarts/core",
      "echarts/renderers",
      "yaml",
      "zustand",
    ],
  },
  build: {
    outDir: "dist",
    chunkSizeWarningLimit: 900,
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["src/test-setup.ts"],
    css: { modules: { classNameStrategy: "non-scoped" } },
  },
});
