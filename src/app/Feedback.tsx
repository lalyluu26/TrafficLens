import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import type { PropsWithChildren, ReactNode } from "react";
import { createPortal } from "react-dom";
import { Button, Icon } from "../components/ui/primitives";
interface Overlay {
  title: string;
  body: ReactNode;
  footer?: ReactNode;
  wide?: boolean;
  drawer?: boolean;
}
interface Feedback {
  open: (overlay: Overlay) => void;
  close: () => void;
  toast: (message: string) => void;
  attempt: (
    fn: () => void | Promise<void>,
    success?: string,
    close?: boolean,
  ) => Promise<boolean>;
}
const Context = createContext<Feedback | null>(null);
export const useFeedback = () => {
  const value = useContext(Context);
  if (!value) throw new Error("FeedbackProvider missing");
  return value;
};
export function FeedbackProvider({ children }: PropsWithChildren) {
  const [overlay, setOverlay] = useState<Overlay | null>(null),
    [messages, setMessages] = useState<{ id: number; text: string }[]>([]);
  const dialog = useRef<HTMLElement>(null),
    lastFocus = useRef<HTMLElement | null>(null);
  const timers = useRef<ReturnType<typeof setTimeout>[]>([]);
  const close = useCallback(() => setOverlay(null), []);
  const toast = useCallback((text: string) => {
    const id = Date.now() + Math.random();
    setMessages((m) => [...m, { id, text }]);
    timers.current.push(
      setTimeout(() => setMessages((m) => m.filter((x) => x.id !== id)), 4300),
    );
  }, []);
  useEffect(() => () => timers.current.forEach(clearTimeout), []);
  useEffect(() => {
    const handler = (e: Event) => toast((e as CustomEvent<string>).detail);
    window.addEventListener("trafficlens:service-error", handler);
    return () =>
      window.removeEventListener("trafficlens:service-error", handler);
  }, [toast]);
  useEffect(() => {
    if (!overlay) return;
    lastFocus.current = document.activeElement as HTMLElement;
    document.body.style.overflow = "hidden";
    const root = document.getElementById("application");
    if (root) root.inert = true;
    const timer = setTimeout(
      () =>
        dialog.current
          ?.querySelector<HTMLElement>("button,input,select,textarea")
          ?.focus(),
      0,
    );
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        close();
        return;
      }
      if (e.key === "Tab") {
        const all = Array.from(
          dialog.current?.querySelectorAll<HTMLElement>(
            "button:not(:disabled),input:not(:disabled):not([type=hidden]),select,textarea,a[href]",
          ) || [],
        ).filter((el) => el.offsetParent !== null);
        const first = all[0],
          last = all.at(-1);
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last?.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first?.focus();
        }
      }
    };
    document.addEventListener("keydown", key);
    return () => {
      clearTimeout(timer);
      document.removeEventListener("keydown", key);
      document.body.style.overflow = "";
      if (root) root.inert = false;
      lastFocus.current?.focus();
    };
  }, [overlay, close]);
  const api: Feedback = {
    open: setOverlay,
    close,
    toast,
    attempt: async (fn, message, shouldClose = true) => {
      try {
        await fn();
        if (shouldClose) close();
        if (message) toast(message);
        return true;
      } catch (e) {
        toast(
          e instanceof Error ? e.message : "Không thực hiện được thao tác.",
        );
        return false;
      }
    },
  };
  return (
    <Context.Provider value={api}>
      {children}
      {overlay &&
        createPortal(
          <div
            className={overlay.drawer ? "drawer-backdrop" : "modal-backdrop"}
            onMouseDown={(e) => {
              if (e.target === e.currentTarget) close();
            }}
          >
            <section
              ref={dialog}
              className={
                overlay.drawer
                  ? "drawer"
                  : `modal ${overlay.wide ? "wide" : ""}`
              }
              role="dialog"
              aria-modal="true"
              aria-labelledby="overlay-title"
            >
              <header
                className={overlay.drawer ? "drawer-header" : "modal-header"}
              >
                <h2 id="overlay-title">{overlay.title}</h2>
                <Button
                  variant="ghost icon-btn"
                  aria-label="Đóng hộp thoại"
                  onClick={close}
                >
                  <Icon name="x" />
                </Button>
              </header>
              <div className={overlay.drawer ? "drawer-body" : "modal-body"}>
                {overlay.body}
              </div>
              {overlay.footer && (
                <footer className="modal-footer">{overlay.footer}</footer>
              )}
            </section>
          </div>,
          document.body,
        )}
      <div className="toast-stack" role="status" aria-live="polite">
        {messages.map((m) => (
          <div className="toast" key={m.id}>
            <Icon name="check-circle" />
            <span>{m.text}</span>
          </div>
        ))}
      </div>
    </Context.Provider>
  );
}
