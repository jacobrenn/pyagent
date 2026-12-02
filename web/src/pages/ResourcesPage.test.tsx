// @vitest-environment jsdom
import { render } from "preact";
import { act } from "preact/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type {
  ExtensionsResponse,
  ResourceListResponse,
  SkillsResponse,
  ToolsResponse,
} from "../types";
import { ResourcesPage } from "./ResourcesPage";

vi.mock("../api/client", () => ({
  api: {
    listTools: vi.fn(),
    listSkills: vi.fn(),
    listPrompts: vi.fn(),
    listExtensions: vi.fn(),
    installPrompt: vi.fn(),
    showPrompt: vi.fn(),
    usePrompt: vi.fn(),
    deletePrompt: vi.fn(),
  },
}));

const tools: ToolsResponse = {
  tools_enabled: true,
  builtin_tools_enabled: true,
  user_tools_enabled: true,
  user_dir: "/user",
  runner: { name: "uv", available: true, message: null },
  builtin: [],
  external: [],
  files: [],
  broken: [],
  disabled: [],
  collisions: [],
  discovery_error: null,
  mcp: [],
  mcp_error: null,
};

const skills: SkillsResponse = {
  cwd: ".",
  user_dir: "/user",
  skills: [],
};

const extensions: ExtensionsResponse = {
  user_dir: "/user",
  extensions_dir: "/user/extensions",
  enabled: [],
  disabled: [],
};

const prompts: ResourceListResponse = {
  kind: "prompt",
  root: "/user/system_prompts",
  items: [
    {
      label: "coder.md",
      path: "/user/system_prompts/coder.md",
    },
  ],
};

let container: HTMLDivElement;

beforeEach(() => {
  vi.resetAllMocks();
  container = document.createElement("div");
  document.body.append(container);
  vi.mocked(api.listTools).mockResolvedValue(tools);
  vi.mocked(api.listSkills).mockResolvedValue(skills);
  vi.mocked(api.listPrompts).mockResolvedValue(prompts);
  vi.mocked(api.listExtensions).mockResolvedValue(extensions);
});

afterEach(() => {
  act(() => render(null, container));
  container.remove();
  vi.unstubAllGlobals();
});

async function mount() {
  await act(async () => {
    render(<ResourcesPage />, container);
  });
  await act(async () => {
    await Promise.resolve();
  });
}

async function flush() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

async function openPrompts() {
  const tab = [...container.querySelectorAll<HTMLButtonElement>(
    '[role="tab"]',
  )].find((button) => button.textContent?.trim().startsWith("prompts"));
  if (!tab) throw new Error("Missing prompts tab");
  await act(async () => tab.click());
}

async function click(text: string) {
  const button = [...container.querySelectorAll("button")].find(
    (item) => item.textContent?.trim() === text,
  );
  if (!button) throw new Error(`Missing button: ${text}`);
  await act(async () => button.click());
}

async function input(label: string, value: string) {
  const field = [...container.querySelectorAll("label")]
    .find((item) => item.textContent?.includes(label))
    ?.querySelector("input");
  if (!field) throw new Error(`Missing input for label: ${label}`);
  await act(async () => {
    field.value = value;
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

describe("prompt resources", () => {
  it("lists installed prompts and previews their content", async () => {
    vi.mocked(api.showPrompt).mockResolvedValue({
      kind: "prompt",
      label: "coder.md",
      path: "/user/system_prompts/coder.md",
      content: "You are a careful coding assistant.",
    });
    await mount();
    await openPrompts();

    expect(api.listPrompts).toHaveBeenCalled();
    expect(container.textContent).toContain("coder.md");
    expect(container.textContent).toContain("/user/system_prompts/coder.md");

    await click("View");
    await flush();

    expect(api.showPrompt).toHaveBeenCalledWith("coder.md");
    expect(container.textContent).toContain(
      "You are a careful coding assistant.",
    );
    expect(container.textContent).toContain("Prompt preview");
  });

  it("installs a prompt from a URL", async () => {
    vi.mocked(api.installPrompt).mockResolvedValue({
      kind: "prompt",
      label: "reviewer.md",
      path: "/user/system_prompts/reviewer.md",
      bytes_written: 12,
      message: "Installed prompt `reviewer.md`",
    });
    await mount();
    await openPrompts();

    await input("HTTP(S) URL", "https://example.com/reviewer.md");
    await input("Installed name", "reviewer.md");
    await click("Install prompt");
    await flush();

    expect(api.installPrompt).toHaveBeenCalledWith({
      url: "https://example.com/reviewer.md",
      name: "reviewer.md",
      force: false,
    });
    expect(container.textContent).toContain("Installed prompt");
  });

  it("activates a prompt by copying it to the active system prompt", async () => {
    vi.mocked(api.usePrompt).mockResolvedValue({
      message: "Copied prompt coder.md to the active system prompt",
      source: "/user/system_prompts/coder.md",
      destination: "/user/system_prompt.txt",
    });
    vi.stubGlobal("confirm", vi.fn(() => true));
    await mount();
    await openPrompts();

    await click("Use");
    await flush();

    expect(api.usePrompt).toHaveBeenCalledWith("coder.md");
    expect(container.textContent).toContain("Copied prompt coder.md");
  });

  it("deletes a prompt", async () => {
    vi.mocked(api.deletePrompt).mockResolvedValue({
      message: "Removed prompt coder.md",
    });
    vi.stubGlobal("confirm", vi.fn(() => true));
    await mount();
    await openPrompts();

    await click("Delete");
    await flush();

    expect(api.deletePrompt).toHaveBeenCalledWith("coder.md");
    expect(container.textContent).toContain("Removed prompt coder.md");
  });
});