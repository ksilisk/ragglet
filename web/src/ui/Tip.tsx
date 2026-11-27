import * as Tooltip from "@radix-ui/react-tooltip";
import type { ReactNode } from "react";
import s from "./kit.module.css";

/** Hover/focus tooltip for metric definitions and full hashes; provider lives in main.tsx. */
export function Tip({ content, children }: { content: ReactNode; children: ReactNode }) {
  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content className={s.tooltip} sideOffset={4} collisionPadding={8}>
          {content}
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}

/** Use a button so the info tooltip is keyboard-focusable. */
export function InfoTip({ content, label }: { content: ReactNode; label: string }) {
  return (
    <Tip content={content}>
      <button type="button" className={s.info} aria-label={label}>
        ⓘ
      </button>
    </Tip>
  );
}
