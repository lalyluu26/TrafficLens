import { useCallback, useEffect, useRef, useState } from "react";
import type { ChangeEvent, CompositionEvent } from "react";

type TextField = HTMLInputElement | HTMLTextAreaElement;

/**
 * Local editing buffer for a text field whose value lives in the service state.
 *
 * In API mode every command is a POST + GET round trip, so a field bound straight to the service
 * state shows each keystroke one request late. Vietnamese input methods (Unikey/EVKey with Telex or
 * VNI, the Windows/macOS IME) rewrite the previous characters on every key ("a" + "s" → "á"): with a
 * lagging value they lose or duplicate letters and tones. The field therefore edits a local draft,
 * sends it after a short pause (never in the middle of an IME composition), and adopts a value from
 * the service only when it changed elsewhere (suggestion chip, history, reset).
 */
export function useDraft(
  external: string,
  commit: (value: string) => Promise<unknown> | void,
  delay = 350,
) {
  const [draft, setDraft] = useState(external);
  const latest = useRef(draft);
  const ext = useRef(external);
  const commitRef = useRef(commit);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const composing = useRef(false);
  // Values sent by this field and not yet seen back: an older echo must not overwrite newer typing.
  const sent = useRef(new Set<string>());
  latest.current = draft;
  ext.current = external;
  commitRef.current = commit;

  const send = useCallback((value: string) => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = null;
    if (value === ext.current) return Promise.resolve();
    sent.current.add(value);
    return Promise.resolve(commitRef.current(value));
  }, []);

  const schedule = useCallback(() => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      timer.current = null;
      void Promise.resolve(send(latest.current)).catch(() => undefined);
    }, delay);
  }, [delay, send]);

  useEffect(() => {
    if (external === latest.current) {
      sent.current.clear(); // in sync with the service
      return;
    }
    if (sent.current.has(external)) return; // stale echo of an earlier keystroke
    if (timer.current || composing.current) return; // the user is typing: their text wins
    setDraft(external); // changed elsewhere
  }, [external]);

  // Leaving the page within the debounce delay must not lose the last keystrokes.
  useEffect(
    () => () => {
      if (timer.current)
        void Promise.resolve(send(latest.current)).catch(() => undefined);
    },
    [send],
  );

  return {
    value: draft,
    replace: (value: string) => {
      latest.current = value;
      setDraft(value);
      schedule();
    },
    /** Send the current text now (e.g. before running a search that reads it from the service). */
    flush: () => send(latest.current),
    bind: {
      value: draft,
      onChange: (e: ChangeEvent<TextField>) => {
        latest.current = e.target.value;
        setDraft(e.target.value);
        if (!composing.current) schedule();
      },
      onCompositionStart: () => {
        composing.current = true;
        if (timer.current) clearTimeout(timer.current);
        timer.current = null;
      },
      onCompositionEnd: (e: CompositionEvent<TextField>) => {
        composing.current = false;
        latest.current = e.currentTarget.value;
        setDraft(e.currentTarget.value);
        schedule();
      },
      onBlur: () => {
        if (timer.current)
          void Promise.resolve(send(latest.current)).catch(() => undefined);
      },
    },
  };
}
