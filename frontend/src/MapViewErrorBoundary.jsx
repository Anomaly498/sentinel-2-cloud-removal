import { Component } from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

/** Keeps a map-specific rendering failure from replacing the whole workspace. */
export default class MapViewErrorBoundary extends Component {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return <div className="map-error" role="alert">
      <AlertTriangle size={25} />
      <strong>The map could not be displayed.</strong>
      <span>Other workspace views remain available. Reload the app to retry the map.</span>
      <button className="button secondary" onClick={() => window.location.reload()}><RotateCcw size={16} />Reload app</button>
    </div>;
  }
}
