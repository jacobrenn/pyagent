export interface KeyValueRow {
  id: number;
  key: string;
  value: string;
}

export type KeyValueMode = "string" | "json";

let nextRowId = 0;

export function makeKeyValueRow(key = "", value = ""): KeyValueRow {
  nextRowId += 1;
  return { id: nextRowId, key, value };
}

export function rowsFromRecord(
  record: Record<string, unknown> | null | undefined,
  mode: KeyValueMode = "string",
): KeyValueRow[] {
  return Object.entries(record ?? {}).map(([key, value]) =>
    makeKeyValueRow(
      key,
      mode === "json"
        ? (JSON.stringify(value) ?? String(value))
        : String(value),
    ),
  );
}

export function rowsToRecord(
  rows: KeyValueRow[],
  label: string,
  mode: KeyValueMode = "string",
): Record<string, unknown> {
  const record: Record<string, unknown> = {};
  for (const row of rows) {
    const key = row.key.trim();
    const value = row.value;
    if (!key && !value.trim()) continue;
    if (!key) throw new Error(`${label}: every row needs a name.`);
    if (key in record) {
      throw new Error(`${label}: duplicate name “${key}”.`);
    }
    if (mode === "string") {
      record[key] = value;
      continue;
    }
    try {
      record[key] = JSON.parse(value);
    } catch {
      throw new Error(`${label}: value for “${key}” must be valid JSON.`);
    }
  }
  return record;
}

interface KeyValueEditorProps {
  label: string;
  rows: KeyValueRow[];
  onChange: (rows: KeyValueRow[]) => void;
  mode?: KeyValueMode;
  hint?: string;
  keyPlaceholder?: string;
  valuePlaceholder?: string;
  addLabel?: string;
  disabled?: boolean;
  className?: string;
}

export function KeyValueEditor({
  label,
  rows,
  onChange,
  mode = "string",
  hint,
  keyPlaceholder = "Name",
  valuePlaceholder,
  addLabel,
  disabled = false,
  className = "",
}: KeyValueEditorProps) {
  const updateRow = (id: number, patch: Partial<KeyValueRow>) => {
    onChange(rows.map((row) => (row.id === id ? { ...row, ...patch } : row)));
  };

  const removeRow = (id: number) => {
    onChange(rows.filter((row) => row.id !== id));
  };

  return (
    <div class={`mcp-repeatable kv-editor ${className}`.trim()}>
      <span class="mcp-field-label">
        {label}
        {hint && <small>{hint}</small>}
      </span>
      {rows.map((row) => (
        <div class="repeatable-row repeatable-row--pair" key={row.id}>
          <input
            aria-label={`${label} name`}
            value={row.key}
            disabled={disabled}
            onInput={(event) =>
              updateRow(row.id, { key: event.currentTarget.value })
            }
            placeholder={keyPlaceholder}
          />
          <input
            aria-label={`${label} value`}
            class={mode === "json" ? "kv-editor__json-value" : undefined}
            value={row.value}
            disabled={disabled}
            onInput={(event) =>
              updateRow(row.id, { value: event.currentTarget.value })
            }
            placeholder={
              valuePlaceholder ?? (mode === "json" ? "JSON value" : "Value")
            }
            spellcheck={false}
          />
          <button
            type="button"
            class="repeatable-row__remove"
            aria-label={`Remove ${row.key || label}`}
            disabled={disabled}
            onClick={() => removeRow(row.id)}
          >
            ×
          </button>
        </div>
      ))}
      <button
        type="button"
        class="mcp-add-row"
        disabled={disabled}
        onClick={() => onChange([...rows, makeKeyValueRow()])}
      >
        + Add {addLabel ?? label.toLowerCase()}
      </button>
    </div>
  );
}