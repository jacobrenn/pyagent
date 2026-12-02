// @vitest-environment jsdom
import { render } from "preact";
import { act } from "preact/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  KeyValueEditor,
  makeKeyValueRow,
  rowsFromRecord,
  rowsToRecord,
} from "./KeyValueEditor";

let container: HTMLDivElement | undefined;

afterEach(() => {
  const host = container;
  if (host) {
    act(() => render(null, host));
    host.remove();
  }
  container = undefined;
});

function mount(element: preact.JSX.Element) {
  const host = document.createElement("div");
  container = host;
  document.body.append(host);
  act(() => render(element, host));
}

describe("key/value conversion", () => {
  it("keeps string values verbatim and skips blank rows", () => {
    const rows = [
      makeKeyValueRow("X-Project", "PyAgent"),
      makeKeyValueRow("", ""),
    ];
    expect(rowsToRecord(rows, "Headers", "string")).toEqual({
      "X-Project": "PyAgent",
    });
  });

  it("round-trips typed JSON values", () => {
    const rows = rowsFromRecord(
      { temperature: 0.2, stop: ["done"], extra: { min_p: 0.05 } },
      "json",
    );
    expect(rowsToRecord(rows, "Generation", "json")).toEqual({
      temperature: 0.2,
      stop: ["done"],
      extra: { min_p: 0.05 },
    });
  });

  it("rejects missing names, duplicate names, and invalid JSON", () => {
    expect(() =>
      rowsToRecord([makeKeyValueRow("", "value")], "Headers", "string"),
    ).toThrow("every row needs a name");
    expect(() =>
      rowsToRecord(
        [makeKeyValueRow("A", "1"), makeKeyValueRow("A", "2")],
        "Headers",
        "string",
      ),
    ).toThrow("duplicate name");
    expect(() =>
      rowsToRecord([makeKeyValueRow("temperature", "warm")], "Generation", "json"),
    ).toThrow("must be valid JSON");
  });
});

describe("KeyValueEditor", () => {
  it("adds and removes rows", async () => {
    const onChange = vi.fn();
    mount(
      <KeyValueEditor
        label="Headers"
        rows={[makeKeyValueRow("X-Test", "one")]}
        onChange={onChange}
      />,
    );

    const add = [...container!.querySelectorAll("button")].find(
      (button) => button.textContent === "+ Add headers",
    )!;
    await act(async () => add.click());
    expect(onChange).toHaveBeenLastCalledWith([
      expect.objectContaining({ key: "X-Test", value: "one" }),
      expect.objectContaining({ key: "", value: "" }),
    ]);

    const remove = container!.querySelector<HTMLButtonElement>(
      'button[aria-label="Remove X-Test"]',
    )!;
    await act(async () => remove.click());
    expect(onChange).toHaveBeenLastCalledWith([]);
  });

  it("disables editing when requested", () => {
    mount(
      <KeyValueEditor
        label="Headers"
        rows={[makeKeyValueRow("X-Test", "one")]}
        onChange={() => {}}
        disabled
      />,
    );
    expect(
      container!.querySelector<HTMLInputElement>(
        'input[aria-label="Headers name"]',
      )!.disabled,
    ).toBe(true);
    expect(
      container!.querySelector<HTMLButtonElement>(
        'button[aria-label="Remove X-Test"]',
      )!.disabled,
    ).toBe(true);
  });
});