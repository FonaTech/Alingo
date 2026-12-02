import { Component, type ContextType, type ErrorInfo, type ReactNode } from "react";
import { I18nContext } from "./i18n";
import { AlertTriangle, RefreshCw } from "lucide-react";

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
  occurredAt: string;
}

function normalizeError(reason: unknown): Error {
  if (reason instanceof Error) return reason;
  return new Error(typeof reason === "string" ? reason : "Unknown frontend error");
}

function persistError(error: Error, componentStack?: string): void {
  const entry = {
    occurred_at: new Date().toISOString(),
    message: error.message,
    stack: error.stack || "",
    component_stack: componentStack || "",
  };
  try {
    window.sessionStorage.setItem("alingo:last-frontend-error", JSON.stringify(entry));
  } catch {
    // Diagnostics must not turn a storage restriction into another UI failure.
  }
}

export function installGlobalErrorLogging(): void {
  window.addEventListener("error", (event) => persistError(event.error instanceof Error ? event.error : new Error(event.message)));
  window.addEventListener("unhandledrejection", (event) => persistError(normalizeError(event.reason)));
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  static contextType = I18nContext;
  declare context: ContextType<typeof I18nContext>;

  state: ErrorBoundaryState = { error: null, occurredAt: "" };

  static getDerivedStateFromError(reason: unknown): ErrorBoundaryState {
    return { error: normalizeError(reason), occurredAt: new Date().toISOString() };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    persistError(error, info.componentStack || "");
    console.error("Alingo frontend render failed", error, info);
  }

  render(): ReactNode {
    const { t } = this.context;
    if (!this.state.error) return this.props.children;
    return (
      <main className="fatal-error-shell">
        <section className="fatal-error-panel">
          <span className="fatal-error-icon"><AlertTriangle size={22} /></span>
          <div>
            <h1>{t("界面发生错误")}</h1>
            <p>{t("实时会话数据仍保存在本机。重新载入后可继续诊断。")}</p>
          </div>
          <pre>{this.state.error.message}</pre>
          <small>{this.state.occurredAt}</small>
          <button className="primary-button" onClick={() => window.location.reload()}>
            <RefreshCw size={17} />{t("重新载入")}
          </button>
        </section>
      </main>
    );
  }
}
