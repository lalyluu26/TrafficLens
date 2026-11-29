import { useId, useState } from "react";
import type { PropsWithChildren, ReactNode } from "react";
import { Icon } from "./primitives";

export function CollapsiblePanel({
  title,
  description,
  actions,
  className = "",
  children,
}: PropsWithChildren<{
  title: string;
  description: ReactNode;
  actions?: ReactNode;
  className?: string;
}>) {
  const [expanded, setExpanded] = useState(true);
  const contentId = useId();

  return (
    <section className={`panel collapsible-panel ${className}`}>
      <div className="panel-head">
        <div className="collapsible-panel-heading">
          <h2>
            <button
              type="button"
              className="panel-toggle"
              aria-expanded={expanded}
              aria-controls={contentId}
              onClick={() => setExpanded((open) => !open)}
            >
              <Icon name="chevron-right" />
              {title}
            </button>
          </h2>
          <p className="muted">{description}</p>
        </div>
        {actions}
      </div>
      <div id={contentId} hidden={!expanded}>
        {children}
      </div>
    </section>
  );
}
