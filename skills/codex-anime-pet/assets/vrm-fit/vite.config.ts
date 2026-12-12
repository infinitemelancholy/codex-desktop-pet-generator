import { defineConfig } from 'vite'

export default defineConfig({
  resolve: {
    dedupe: ['three', '@pixiv/three-vrm', '@pixiv/three-vrm-animation'],
  },
  build: {
    license: { fileName: 'THIRD-PARTY-LICENSES.md' },
    lib: {
      entry: 'host.ts',
      name: 'PetVrmPlayer',
      formats: ['iife'],
      fileName: () => 'host.js',
    },
  },
})
