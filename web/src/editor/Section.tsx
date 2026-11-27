import { useEffect, useState, type ReactNode } from "react";
import { useT } from "../i18n/i18n";
import { Chip } from "../ui/Chip";
import { cx } from "../ui/cx";
import { useSectionMarks, useVisibleIssues } from "./derived";
import s from "./editor.module.css";
import { useEditor, useEditorContext } from "./store";

export const sectionDomId = (id: string) => `s-${id}`;

/** Collapsed sections show a summary; stage toggles stay in the header. */
export function Section({ id, title, summary, toggle, children }: {
  id: string;
  title: string;
  summary?: ReactNode;
  /** Stage state chip and header checkbox. */
  toggle?: { on: boolean; set: (on: boolean) => void; disabled?: boolean };
  children: ReactNode;
}) {
  const t = useT();
  const { store } = useEditorContext();
  const open = useEditor((st) => st.open[id] ?? false);
  const marks = useSectionMarks();
  const issues = useVisibleIssues().filter((i) => i.section === id);
  const errors = issues.filter((i) => i.severity === "error").length;
  const warnings = issues.length - errors;
  const readOnly = useEditor((st) => st.parsed.error !== null);
  const isOff = toggle ? !toggle.on : false;
  useEffect(() => {
    store.getState().setOff(id, isOff);
  }, [store, id, isOff]);
  return (
    <section className={cx(s.sec, marks.get(id) === "error" && s.err)} id={sectionDomId(id)} aria-label={title}>
      <div style={{ display: "flex", alignItems: "center" }}>
        <button type="button" className={s.secH} aria-expanded={open} onClick={() => store.getState().setOpen(id, !open)}>
          <span className={cx(s.caret, !open && s.c)} aria-hidden />
          <h2>{title}</h2>
          {toggle?.on && <Chip tone="ok">{t("включён")}</Chip>}
          {errors > 0 && <Chip tone="fail">{errors === 1 ? t("{n} ошибка", { n: errors }) : t("{n} ошибки", { n: errors })}</Chip>}
          {warnings > 0 && <Chip tone="warn">{warnings === 1 ? t("1 предупреждение") : warnings + " " + t.plural(warnings, "предупр.|предупр.|предупр.")}</Chip>}
          {!open && summary && <span className={s.sum}>{summary}</span>}
        </button>
        {toggle && (
          <label className={s.chk} style={{ padding: "0 16px", whiteSpace: "nowrap" }}>
            <input type="checkbox" aria-label={t("Включить {title}", { title })} checked={toggle.on} disabled={readOnly || toggle.disabled} onChange={(e) => {
                toggle.set(e.target.checked);
                if (e.target.checked) store.getState().setOpen(id, true);
              }}
            />
            {t("включить")}
          </label>
        )}
      </div>
      {open && <div className={s.secB}>{children}</div>}
    </section>
  );
}

/** Highlight the section nearest the top of the viewport; show validation markers and disabled stages. */
export function SectionNav({ sections }: { sections: ReadonlyArray<{ id: string; title: string }> }) {
  const t = useT();
  const { store } = useEditorContext();
  const marks = useSectionMarks();
  const off = useEditor((st) => st.off);
  const [active, setActive] = useState(sections[0]?.id ?? "");

  useEffect(() => {
    let frame = 0;
    const update = () => {
      frame = 0;
      let current = sections[0]?.id ?? "";
      for (const sec of sections) {
        const el = document.getElementById(sectionDomId(sec.id));
        if (el && el.getBoundingClientRect().top <= SPY_OFFSET) current = sec.id;
      }
      // At the bottom, select the final section even if its top is below the threshold.
      if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) {
        const last = [...sections].reverse().find((sec) => document.getElementById(sectionDomId(sec.id)));
        if (last) current = last.id;
      }
      setActive(current);
    };
    const onScroll = () => {
      if (!frame) frame = requestAnimationFrame(update);
    };
    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
    };
  }, [sections]);

  return (
    <nav className={s.secnav} aria-label={t("Секции")}>
      {sections.map((sec) => {
        const mark = marks.get(sec.id);
        return (
          <button
            key={sec.id}
            type="button"
            className={cx(active === sec.id && s.on, off[sec.id] && s.offStage)}
            aria-current={active === sec.id ? "location" : undefined}
            onClick={() => {
              store.getState().setOpen(sec.id, true);
              setActive(sec.id);
              requestAnimationFrame(() => document.getElementById(sectionDomId(sec.id))?.scrollIntoView({ behavior: "smooth", block: "start" }));
            }}
          >
            <span>
              {t(sec.title)}
              {off[sec.id] && <span className={s.offLabel}> · {t("выкл")}</span>}
            </span>
            {mark && <span className={cx(s.sdot, mark === "error" ? s.e : s.w)} title={mark === "error" ? t("есть ошибки") : t("есть предупреждения")} />}
          </button>
        );
      })}
    </nav>
  );
}

/** Viewport threshold for selecting the current section. */
const SPY_OFFSET = 120;
