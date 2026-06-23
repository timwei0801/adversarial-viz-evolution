import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { viteSingleFile } from 'vite-plugin-singlefile'

// Single-file build: everything (JS, CSS, images) inlined into one .html
// so the showcase runs offline from file:// and can be shared as one link.
export default defineConfig({
  plugins: [vue(), viteSingleFile()],
  build: {
    // Inline ALL assets (images become data URIs) — required for one-file output.
    assetsInlineLimit: 100_000_000,
    cssCodeSplit: false,
    chunkSizeWarningLimit: 100_000,
  },
})
