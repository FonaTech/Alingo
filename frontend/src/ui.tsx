import { useMemo, type ReactNode } from "react";
import { useI18n, type LocalePreference } from "./i18n";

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

// Languages of the bundled multilingual Whisper Small checkpoint.
const whisperLanguages = [
  "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
  "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
  "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
  "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
  "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
  "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha",
  "ba", "jw", "su",
] as const;

export function InterfaceLanguageSelect({
  disabled, onChange,
}: { disabled?: boolean; onChange?: (locale: LocalePreference) => void }) {
  const { preference, setPreference, t } = useI18n();
  return (
    <Field label={t("界面语言")}>
      <select value={preference} disabled={disabled} onChange={(event) => (onChange ?? setPreference)(event.target.value as LocalePreference)}>
        <option value="system">{t("跟随系统语言")}</option>
        <option value="en" lang="en">English</option>
        <option value="zh-CN" lang="zh-CN">简体中文</option>
      </select>
    </Field>
  );
}

export function ConversationLanguageSelect({ value, onChange }: {
  value: string;
  onChange: (language: string) => void;
}) {
  const { locale, t } = useI18n();
  const options = useMemo(() => {
    const names = new Intl.DisplayNames([locale], { type: "language" });
    const sort = new Intl.Collator(locale);
    return whisperLanguages.map((code) => [code, names.of(code === "jw" ? "jv" : code) ?? code] as const)
      .sort((a, b) => sort.compare(a[1], b[1]));
  }, [locale]);
  return (
    <select value={value} onChange={(event) => onChange(event.target.value)}>
      <option value="auto">{t("自动识别")}</option>
      {value !== "auto" && !options.some(([code]) => code === value) && <option value={value}>{value}</option>}
      {options.map(([code, label]) => <option key={code} value={code}>{label}</option>)}
    </select>
  );
}
