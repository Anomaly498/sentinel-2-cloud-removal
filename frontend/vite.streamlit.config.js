import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'node:path';

/** Dedicated production build for Streamlit; the standalone Vite config is unchanged. */
export default defineConfig({
  base: '/app/static/sentinel_dashboard/',
   define: {
    'process.env.NODE_ENV': JSON.stringify('production'),
  },
  plugins: [react()],
  publicDir: resolve(import.meta.dirname, 'public'),
  build: {
    outDir: resolve(import.meta.dirname, '../static/sentinel_dashboard'),
    emptyOutDir: true,
    cssCodeSplit: false,
    lib: {
      entry: resolve(import.meta.dirname, 'src/streamlit.jsx'),
      formats: ['es'],
      fileName: () => 'dashboard.js',
      cssFileName: 'dashboard',
    },
    rollupOptions: {
      output: {
        inlineDynamicImports: true,
        assetFileNames: '[name][extname]',
      },
    },
  },
});
