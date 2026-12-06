/** Streamlit Components v2 bootstrap for the packaged React dashboard. */
export default function (component) {
  const root = component.parentElement.querySelector('.sentinel-react-root');
  if (!root) return () => {};

  // A rerender may provide refreshed runtime status; remove the prior React
  // root before mounting the dashboard with the new public configuration.
  root.__sentinelUnmount?.();

  const runtime = component.data?.runtime || {};
  root.__sentinelSend = (event) => component.setTriggerValue('event', {
    ...event,
    eventId: globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`,
  });

  let disposed = false;
  let unmountDashboard = () => {};
  root.__sentinelMounted = true;
  globalThis.__SENTINEL_RUNTIME_CONFIG__ = runtime;

  const dashboardUrl = new URL('./dashboard.js', import.meta.url).href;
  import(dashboardUrl)
    .then((dashboard) => {
      if (disposed) return;
      unmountDashboard = dashboard.mountDashboard(
        root,
        runtime,
        (event) => root.__sentinelSend?.(event),
      );
    })
    .catch((error) => {
      if (disposed) return;
      root.__sentinelMounted = false;
      root.textContent = `Sentinel dashboard failed to load: ${error.message}`;
      root.setAttribute('role', 'alert');
      root.__sentinelSend?.({ type: 'component_error', message: error.message });
    });

  const cleanup = () => {
    disposed = true;
    unmountDashboard();
    root.__sentinelMounted = false;
    delete root.__sentinelSend;
    if (root.__sentinelUnmount === cleanup) root.__sentinelUnmount = null;
  };
  root.__sentinelUnmount = cleanup;
  return cleanup;
}
