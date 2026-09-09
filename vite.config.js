import { defineConfig } from 'vite';

export default defineConfig({
  base: '/auris/',
  build: {
    outDir: 'dist',
    chunkSizeWarningLimit: 2000,
  },
});
