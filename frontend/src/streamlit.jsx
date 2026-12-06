import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.jsx';
import './styles.css';
import 'leaflet/dist/leaflet.css';
import { setStreamlitEventSink } from './streamlitBridge.js';

/** Mount the canonical React dashboard inside the Streamlit component root. */
export function mountDashboard(element, runtimeConfig, eventSink) {
  if (!element) throw new Error('Streamlit dashboard mount element is missing.');
  globalThis.__SENTINEL_RUNTIME_CONFIG__ = runtimeConfig || {};
  setStreamlitEventSink(eventSink);
  const reactRoot = createRoot(element);
  reactRoot.render(<React.StrictMode><App /></React.StrictMode>);
  return () => {
    setStreamlitEventSink(null);
    reactRoot.unmount();
  };
}
