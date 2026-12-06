import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The deployed dashboard is hosted at the origin root by default. Set
// VITE_BASE_PATH (for example, /sentinel/) when hosting under a subpath.
const base = process.env.VITE_BASE_PATH || '/';
if (!base.startsWith('/') || !base.endsWith('/')) {
  throw new Error('VITE_BASE_PATH must start and end with a slash, such as / or /sentinel/.');
}

export default defineConfig({ base, plugins: [react()], server: { host: '0.0.0.0', port: 3000, strictPort: true, allowedHosts: true } });
