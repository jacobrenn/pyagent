import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { api } from "../api/client";
import type { SavedRunDetail, SavedRunList } from "../types";

interface SavedSessionsProps {
  disabled: boolean;
  onImport: (checkpoint: SavedRunDetail) => void;
}

export function SavedSessions({ disabled, onImport }: SavedSessionsProps) {
  const [open, setOpen] = useState(false);
  const [listing, setListing] = useState<SavedRunList | null>(null);
  const [selected, setSelected] = useState<SavedRunDetail | null>(null);
  const [inspectedId, setInspectedId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [inspectError, setInspectError] = useState("");
  const requestId = useRef(0);
  const selectionRef = useRef<HTMLDivElement | null>(null);

  useLayoutEffect(() => {
    if (disabled) {
      requestId.current += 1;
      setBusy(false);
    }
    return () => { requestId.current += 1; };
  }, [disabled]);

  useEffect(() => {
    if (selected) selectionRef.current?.scrollIntoView?.({ block: "nearest" });
  }, [selected]);

  const close = () => {
    setOpen(false);
    setSelected(null);
    setInspectedId(null);
    setInspectError("");
  };

  const load = async (offset = 0) => {
    const current = ++requestId.current;
    setOpen(true);
    setBusy(true);
    setError("");
    setInspectError("");
    setSelected(null);
    setInspectedId(null);
    try {
      const result = await api.listSessions(offset);
      if (current === requestId.current) setListing(result);
    } catch (caught) {
      if (current === requestId.current) {
        setListing(null);
        setError(caught instanceof Error ? caught.message : "Could not load saved checkpoints.");
      }
    } finally {
      if (current === requestId.current) setBusy(false);
    }
  };

  const inspect = async (runId: string) => {
    if (inspectedId === runId && selected) {
      setSelected(null);
      setInspectedId(null);
      setInspectError("");
      return;
    }
    const current = ++requestId.current;
    setInspectedId(runId);
    setBusy(true);
    setSelected(null);
    setInspectError("");
    try {
      const result = await api.showSession(runId);
      if (current === requestId.current) setSelected(result);
    } catch (caught) {
      if (current === requestId.current) {
        setInspectError(caught instanceof Error ? caught.message : "Could not inspect checkpoint.");
      }
    } finally {
      if (current === requestId.current) setBusy(false);
    }
  };

  return (
    <section class="saved-sessions" aria-label="Saved server checkpoints">
      <button
        class="saved-sessions__toggle"
        aria-expanded={open}
        aria-controls="saved-checkpoints-panel"
        disabled={disabled || busy}
        onClick={() => {
          if (open) close();
          else void load();
        }}
      >
        {open ? "Hide checkpoints" : "Saved checkpoints"}
      </button>
      {open && <div class="saved-sessions__panel" id="saved-checkpoints-panel" aria-busy={busy}>
        <p class="saved-sessions__intro">
          Server logs contain sensitive history. Import creates a new browser-local conversation; no prompt is sent.
        </p>
        <button class="saved-sessions__refresh" disabled={disabled || busy} onClick={() => void load()}>
          Refresh checkpoints
        </button>
        {error && <p class="saved-sessions__error" role="alert">{error}</p>}
        {busy && !inspectedId && <p class="saved-sessions__status" role="status">Loading checkpoints…</p>}
        {listing && <>
          {!listing.runs.length && <p class="saved-sessions__empty">No saved checkpoints on this page.</p>}
          {listing.unavailable_count > 0 && (
            <p class="saved-sessions__status">
              {listing.unavailable_count} legacy or invalid files are available only for local inspection.
            </p>
          )}
          <div class="saved-sessions__list">
            {listing.runs.map((run) => {
              const expanded = inspectedId === run.run_id;
              return <div class="saved-sessions__entry" key={run.run_id}>
                <button
                  class={`saved-sessions__item${expanded ? " is-selected" : ""}`}
                  disabled={disabled || busy || !run.resumable}
                  title={run.reason}
                  aria-expanded={expanded}
                  onClick={() => void inspect(run.run_id)}
                >
                  <strong>{run.prompt_preview || run.run_id.slice(0, 8)}</strong>
                  <small>{run.agent ? `${run.agent} r${run.agent_revision}` : run.profile} · {run.model}</small>
                  <small>{run.timestamp} · {run.outcome}</small>
                  <small>{run.workspace}</small>
                  {!run.resumable && <small class="saved-sessions__warning">{run.reason}</small>}
                  {run.warnings.map((warning) => <small class="saved-sessions__warning" key={warning}>{warning}</small>)}
                  {expanded && busy && <small class="saved-sessions__loading" role="status">Loading checkpoint…</small>}
                </button>
                {expanded && inspectError && <p class="saved-sessions__error" role="alert">{inspectError}</p>}
                {expanded && selected && <div class="saved-sessions__selection" ref={selectionRef}>
                  <strong>Resume from checkpoint</strong>
                  <code>{selected.run_id}</code>
                  <p>
                    Conversation: {(selected.conversation_id ?? selected.run_id).slice(0, 8)} · parent: {selected.parent_run_id?.slice(0, 8) ?? "none"}
                  </p>
                  <p>
                    {selected.messages.length} checkpoint messages. Importing creates a new local conversation;
                    current resources and credentials are used when continuing.
                  </p>
                  {selected.warnings.map((warning) => <p class="saved-sessions__warning" key={warning}>{warning}</p>)}
                  <button class="primary-button" disabled={disabled || busy || !selected.resumable} onClick={() => {
                    onImport(selected);
                    close();
                  }}>
                    Import as new conversation
                  </button>
                </div>}
              </div>;
            })}
          </div>
          <div class="saved-sessions__pagination">
            <button disabled={disabled || busy || listing.offset === 0}
              onClick={() => void load(Math.max(0, listing.offset - listing.limit))}>Previous</button>
            <span>{listing.total} runs</span>
            <button disabled={disabled || busy || listing.offset + listing.limit >= listing.total}
              onClick={() => void load(listing.offset + listing.limit)}>Next</button>
          </div>
        </>}
      </div>}
    </section>
  );
}