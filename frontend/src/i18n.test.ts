import { describe, expect, it } from "vitest";
import { localePreference, preferredLocale, speakerLabel, translate } from "./i18n";

describe("interface localization", () => {
  it("uses supported browser languages and falls back to English", () => {
    expect(preferredLocale("zh-TW")).toBe("zh-CN");
    expect(preferredLocale("en-GB")).toBe("en");
    expect(preferredLocale("fr-FR")).toBe("en");
    expect(preferredLocale()).toBe("en");
    expect(localePreference("")).toBe("system");
  });

  it("localizes labels and retains user-defined speaker names", () => {
    const english = (message: string, values?: Record<string, string | number>) =>
      translate("en", message, values);
    expect(english("已转写 {percent}%", { percent: 80 })).toBe("80% transcribed");
    expect(translate("zh-CN", "房间")).toBe("房间");
    expect(speakerLabel(english, "发言者 2")).toBe("Speaker 2");
    expect(speakerLabel(english, "林晨")).toBe("林晨");
  });
});
