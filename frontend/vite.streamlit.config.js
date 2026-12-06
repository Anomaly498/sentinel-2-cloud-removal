import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'node:path';

/** Dedicated production build for Streamlit; the standalone Vite config is unchanged. */
export default defineConfig({
  // All generated assets are served relative to the installed component asset
  // root, so they must not depend on Streamlit's app-static route.
  base: './',
  define: {
    'process.env.NODE_ENV': JSON.stringify('production'),
  },
  plugins: [react()],
  publicDir: resolve(import.meta.dirname, 'public'),
  build: {
    // Build directly into the package's declared asset_dir. This avoids a
    // separate copy step and keeps Streamlit Cloud's wheel inputs identical
    // to the local component assets.
    outDir: resolve(import.meta.dirname, '../sentinel_2_cloud_removal/frontend'),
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
