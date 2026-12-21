import { defineConfig } from "vite"

export default defineConfig({
  base: "./",
  publicDir: false,
  build: { rolldownOptions: { input: "src/main.tsx" }, modulePreload: false, assetsInlineLimit: 0, sourcemap: false },
})
