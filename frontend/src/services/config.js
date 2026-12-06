import { createPythonBackend } from './pythonBackend.js';
// Runtime configuration comes from the Streamlit host. Standalone Vite can
// still use its public environment variable; never embed secrets in either.
export const runtimeConfiguration = globalThis.__SENTINEL_RUNTIME_CONFIG__ || {};
const environmentUrl = import.meta.env?.VITE_DSEN2_API_BASE_URL?.trim();
const baseUrl = runtimeConfiguration.apiAvailable === false
  ? ''
  : (runtimeConfiguration.apiBaseUrl || environmentUrl || '').trim();
let service = null; let error = null;
try { if (baseUrl) service = createPythonBackend({ baseUrl }); } catch (failure) { error = failure.message; }
export const reconstructionService = service;
export const serviceConfigurationError = error;
