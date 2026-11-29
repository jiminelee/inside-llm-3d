import { Component, type ErrorInfo, type ReactNode } from 'react';
import { AlertTriangle, Compass, RotateCcw } from 'lucide-react';
import { navigateTo } from '../app/router';

interface ErrorBoundaryProps {
  children: ReactNode;
  resetKey?: string;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = {
    hasError: false,
    errorMessage: '',
  };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || 'Unexpected rendering error.',
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('ErrorBoundary caught an error:', error, info.componentStack);
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false, errorMessage: '' });
    }
  }

  private handleReload = () => {
    window.location.reload();
  };

  private handleGoHome = () => {
    this.setState({ hasError: false, errorMessage: '' });
    navigateTo('/');
  };

  render() {
    if (this.state.hasError) {
      const isWebGlError = /webgl|context|three/i.test(this.state.errorMessage);
      return (
        <div className="flex min-h-[65vh] items-center justify-center px-4 py-12">
          <div className="w-full max-w-md rounded-2xl border border-rose-500/35 bg-slate-950/90 p-6 text-center shadow-2xl space-y-4">
            <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-xl border border-rose-500/40 bg-rose-500/15 text-rose-300">
              <AlertTriangle className="h-5 w-5" />
            </div>

            <div className="space-y-1.5">
              <h2 className="text-lg font-bold text-white">
                {isWebGlError ? '3D Graphics Unavailable' : 'Something went wrong'}
              </h2>
              <p className="text-sm leading-relaxed text-slate-300">
                {isWebGlError
                  ? 'WebGL could not initialize in this browser. Try enabling hardware acceleration or opening this page in a WebGL-capable browser.'
                  : 'This interactive view encountered an unexpected error while loading or rendering.'}
              </p>
            </div>

            {this.state.errorMessage && (
              <div className="rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-2 font-mono text-xs text-slate-400 break-words">
                {this.state.errorMessage}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
              <button
                type="button"
                onClick={this.handleReload}
                className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 transition-colors"
              >
                <RotateCcw className="h-4 w-4" />
                <span>Reload Page</span>
              </button>
              <button
                type="button"
                onClick={this.handleGoHome}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-900 px-4 py-2 text-sm font-semibold text-slate-200 hover:bg-slate-800 hover:text-white transition-colors"
              >
                <Compass className="h-4 w-4 text-sky-400" />
                <span>Evolution Map</span>
              </button>
            </div>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
