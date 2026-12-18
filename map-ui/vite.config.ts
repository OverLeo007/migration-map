import { defineConfig } from "vite"

export default defineConfig({
  base: "/migration-map/",
  publicDir: false,
  build: { assetsInlineLimit: 0, sourcemap: false },
})
