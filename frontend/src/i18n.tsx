import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import { chineseErrors, englishMessages } from "./locale-messages";

export type InterfaceLocale = "en" | "zh-CN";
export type LocalePreference = "system" | InterfaceLocale;
type Values = Record<string, string | number>;
type Translate = (message: string, values?: Values) => string;
const localeStorageKey = "alingo.interface-locale";

export function preferredLocale(language?: string): InterfaceLocale {
  return language?.trim().toLowerCase().split("-")[0] === "zh" ? "zh-CN" : "en";
}

export function localePreference(value: string): LocalePreference {
  if (value === "en" || value === "zh-CN" || value === "system") return value;
  return "system";
}

export function translate(locale: InterfaceLocale, message: string, values: Values = {}): string {
  const messages = locale === "en" ? englishMessages : chineseErrors;
  const text = Object.hasOwn(messages, message) ? messages[message] : message;
  return text.replace(/\{([a-zA-Z0-9_]+)\}/g, (token, key: string) =>
    Object.hasOwn(values, key) ? String(values[key]) : token,
  );
}

export function speakerLabel(t: Translate, name: string): string {
  const numbered = /^发言者 (\d+)$/.exec(name);
  if (numbered) return t("发言者 {number}", { number: numbered[1] });
  return name === "未辨识发言者" ? t(name) : name;
}

function initialPreference(): LocalePreference {
  try {
    return localePreference(window.localStorage.getItem(localeStorageKey) || "");
  } catch {
    return "system";
  }
}

function browserLocale(): InterfaceLocale {
  try {
    return preferredLocale(window.navigator.language || window.navigator.languages?.[0]);
  } catch {
    return "en";
  }
}

export const I18nContext = createContext<{
  locale: InterfaceLocale;
  preference: LocalePreference;
  setPreference: (preference: LocalePreference) => void;
  t: Translate;
}>({
  locale: "en", preference: "system", setPreference: () => undefined,
  t: (message, values) => translate("en", message, values),
});

export function I18nProvider({ children }: { children: ReactNode }) {
  const [preference, setCurrentPreference] = useState(initialPreference);
  const [systemLocale, setSystemLocale] = useState(browserLocale);
  const locale = preference === "system" ? systemLocale : preference;
  const setPreference = useCallback((next: LocalePreference) => {
    setCurrentPreference(next);
    try { window.localStorage.setItem(localeStorageKey, next); } catch { /* Storage is optional. */ }
  }, []);

  useEffect(() => {
    function refreshSystemLocale() { setSystemLocale(browserLocale()); }
    window.addEventListener("languagechange", refreshSystemLocale);
    return () => window.removeEventListener("languagechange", refreshSystemLocale);
  }, []);

  useEffect(() => { document.documentElement.lang = locale; }, [locale]);
  const value = useMemo(() => ({
    locale, preference, setPreference,
    t: (message: string, values?: Values) => translate(locale, message, values),
  }), [locale, preference, setPreference]);
  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n() {
  return useContext(I18nContext);
}
