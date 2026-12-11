import { defineConfig } from 'vite'

export default defineConfig({
  build: {
    license: { fileName: 'THIRD-PARTY-LICENSES.md' },
    chunkSizeWarningLimit: 1100,
  },
})
