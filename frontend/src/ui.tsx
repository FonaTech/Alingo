import type { ReactNode } from "react";

export function IconButton({
  title,
  children,
  onClick,
  active = false,
  danger = false,
  disabled = false,
}: {
  title: string;
  children: ReactNode;
  onClick?: () => void;
  active?: boolean;
  danger?: boolean;
  disabled?: boolean;
}) {
  return (
    <button
      className={`icon-button${active ? " active" : ""}${danger ? " danger" : ""}`}
      title={title}
      aria-label={title}
      onClick={onClick}
      disabled={disabled}
      type={onClick ? "button" : "submit"}
    >
      {children}
    </button>
  );
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
      {hint && <small>{hint}</small>}
    </label>
  );
}

export function Notice({ kind = "info", children }: { kind?: "info" | "warning" | "error"; children: ReactNode }) {
  return <div className={`notice ${kind}`}>{children}</div>;
}

export const languages = [
  ["auto", "自动识别"],
  ["zh", "中文"],
  ["en", "English"],
  ["ja", "日本語"],
  ["ko", "한국어"],
  ["fr", "Français"],
  ["de", "Deutsch"],
  ["es", "Español"],
];
