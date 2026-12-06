let eventSink = () => {};

/** Set the event transport owned by the Streamlit mount adapter. */
export function setStreamlitEventSink(sink) {
  eventSink = typeof sink === 'function' ? sink : () => {};
}

/** Send small structured UI state to Streamlit; never send raster bytes. */
export function reportToStreamlit(event) {
  if (!event || typeof event !== 'object' || typeof event.type !== 'string') return;
  eventSink(event);
}
