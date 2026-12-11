import { defineConfig } from 'vite'

export default defineConfig({
  build: {
    emptyOutDir: false,
    license: { fileName: 'THIRD-PARTY-LICENSES.md' },
    lib: {
      entry: 'host.ts',
      name: 'PetVrmPlayer',
      formats: ['iife'],
      fileName: () => 'host.js',
    },
  },
})
