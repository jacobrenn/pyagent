// @vitest-environment jsdom
import { render } from "preact";
import { act } from "preact/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type { McpListResponse, McpServerEntry } from "../types";
import { McpPage } from "./McpPage";

vi.mock("../api/client", () => ({
  api: {
    listMcpServers: vi.fn(),
    createMcpServer: vi.fn(),
    updateMcpServer: vi.fn(),
    deleteMcpServer: vi.fn(),
    enableMcpServer: vi.fn(),
    disableMcpServer: vi.fn(),
    testMcpServer: vi.fn(),
  },
}));

const github: McpServerEntry = {
  name: "github",
  transport: "stdio",
  enabled: true,
  command: "docker",
  args: ["run", "-i"],
  env: { TOKEN: "********" },
  cwd: "/work",
  url: null,
  headers: {},
  missing_env: [],
  status: "ok",
  tool_count: 2,
  tools: ["create_issue", "list_repos"],
  error: null,
};

const docs: McpServerEntry = {
  name: "docs",
  transport: "http",
  enabled: false,
  command: null,
  args: [],
  env: {},
  cwd: null,
  url: "https://user:********@example.com/mcp?<redacted>",
  headers: { Authorization: "********" },
  missing_env: ["DOCS_TOKEN"],
  status: "disabled",
  tool_count: 0,
  tools: [],
  error: null,
};

const inventory: McpListResponse = {
  enabled: true,
  config_path: "/user/mcp.json",
  servers: [github, docs],
  error: null,
};

let container: HTMLDivElement;

beforeEach(() => {
  vi.resetAllMocks();
  container = document.createElement("div");
  document.body.append(container);
  vi.mocked(api.listMcpServers).mockResolvedValue(inventory);
});

afterEach(() => {
  act(() => render(null, container));
  container.remove();
  vi.unstubAllGlobals();
});

async function mount() {
  await act(async () => {
    render(<McpPage />, container);
  });
  await act(async () => {
    await Promise.resolve();
  });
}

async function click(text: string) {
  const button = [...container.querySelectorAll("button")].find(
    (item) => item.textContent?.trim() === text,
  );
  if (!button) throw new Error(`Missing button: ${text}`);
  await act(async () => button.click());
}

async function chooseServer(name: string) {
  const button = [
    ...container.querySelectorAll<HTMLButtonElement>(".profile-list-item"),
  ].find((item) => item.querySelector("strong")?.textContent === name);
  if (!button) throw new Error(`Missing server: ${name}`);
  await act(async () => button.click());
}

async function input(label: string, value: string) {
  const field = [...container.querySelectorAll("label")].find((item) =>
    item.textContent?.includes(label),
  )?.querySelector("input");
  if (!field) throw new Error(`Missing input for label: ${label}`);
  await act(async () => {
    field.value = value;
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

async function setInput(field: HTMLInputElement, value: string) {
  await act(async () => {
    field.value = value;
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

async function flush() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

async function submit() {
  await act(async () => {
    container.querySelector("form")!.dispatchEvent(
      new Event("submit", { bubbles: true, cancelable: true }),
    );
  });
  await flush();
}

describe("MCP server management", () => {
  it("lists configured servers with transport, status, and tools", async () => {
    await mount();

    expect(api.listMcpServers).toHaveBeenCalled();
    expect(container.textContent).toContain("github");
    expect(container.textContent).toContain("docs");
    expect(container.textContent).toContain("docker");
    expect(container.textContent).toContain("2 tools");
    expect(container.textContent).toContain("ok");
    expect(container.textContent).toContain("disabled");
    expect(container.textContent).toContain("/user/mcp.json");
  });

  it("adds a stdio server with arguments and environment", async () => {
    const created: McpServerEntry = {
      ...github,
      name: "local",
      command: "python",
      args: ["server.py"],
      env: { API_KEY: "********" },
    };
    vi.mocked(api.createMcpServer).mockResolvedValue(created);
    vi.mocked(api.listMcpServers).mockResolvedValue({
      ...inventory,
      servers: [...inventory.servers, created],
    });
    await mount();
    await click("+ New server");

    await input("Name", "local");
    await input("Command", "python");
    await click("+ Add argument");
    const argument = container.querySelector<HTMLInputElement>(
      'input[aria-label="Argument 1"]',
    )!;
    await setInput(argument, "server.py");
    await click("+ Add environment variables");
    const envName = container.querySelector<HTMLInputElement>(
      'input[aria-label="Environment variables name"]',
    )!;
    const envValue = container.querySelector<HTMLInputElement>(
      'input[aria-label="Environment variables value"]',
    )!;
    await setInput(envName, "API_KEY");
    await setInput(envValue, "secret");
    await submit();

    expect(api.createMcpServer).toHaveBeenCalledWith({
      name: "local",
      enabled: true,
      command: "python",
      args: ["server.py"],
      env: { API_KEY: "secret" },
    });
    expect(container.textContent).toContain("Added MCP server");
  });

  it("adds a Streamable HTTP server with headers", async () => {
    const created: McpServerEntry = {
      ...docs,
      name: "remote",
      enabled: true,
      url: "https://mcp.example.com/mcp",
      headers: { Authorization: "********" },
    };
    vi.mocked(api.createMcpServer).mockResolvedValue(created);
    await mount();
    await click("+ New server");

    const transport = container.querySelector("select")!;
    await act(async () => {
      transport.value = "http";
      transport.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await input("Name", "remote");
    await input("Server URL", "https://mcp.example.com/mcp");
    await click("+ Add http headers");
    const headerName = container.querySelector<HTMLInputElement>(
      'input[aria-label="HTTP headers name"]',
    )!;
    const headerValue = container.querySelector<HTMLInputElement>(
      'input[aria-label="HTTP headers value"]',
    )!;
    await setInput(headerName, "Authorization");
    await setInput(headerValue, "Bearer token");
    await submit();

    expect(api.createMcpServer).toHaveBeenCalledWith({
      name: "remote",
      enabled: true,
      url: "https://mcp.example.com/mcp",
      headers: { Authorization: "Bearer token" },
    });
  });

  it("sends masked values back unchanged when editing other fields", async () => {
    vi.mocked(api.updateMcpServer).mockResolvedValue(github);
    await mount();

    await input("Working directory", "/srv");
    await submit();

    expect(api.updateMcpServer).toHaveBeenCalledWith("github", {
      enabled: true,
      command: "docker",
      args: ["run", "-i"],
      env: { TOKEN: "********" },
      cwd: "/srv",
      url: null,
      headers: null,
    });
  });

  it("preserves masked URL and header values for an HTTP server", async () => {
    vi.mocked(api.updateMcpServer).mockResolvedValue(docs);
    await mount();
    await chooseServer("docs");
    await submit();

    expect(api.updateMcpServer).toHaveBeenCalledWith("docs", {
      enabled: false,
      url: docs.url,
      headers: { Authorization: "********" },
      command: null,
      args: null,
      env: null,
      cwd: null,
    });
  });

  it("clears HTTP fields when switching a server to stdio", async () => {
    vi.mocked(api.updateMcpServer).mockResolvedValue({
      ...docs,
      transport: "stdio",
      command: "python",
      url: null,
      headers: {},
    });
    await mount();
    await chooseServer("docs");

    const transport = container.querySelector("select")!;
    await act(async () => {
      transport.value = "stdio";
      transport.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await input("Command", "python");
    await submit();

    expect(api.updateMcpServer).toHaveBeenCalledWith("docs", {
      enabled: false,
      command: "python",
      args: [],
      env: {},
      cwd: null,
      url: null,
      headers: null,
    });
  });

  it("tests a connection and shows the exposed tools", async () => {
    vi.mocked(api.testMcpServer).mockResolvedValue({
      server: "github",
      ok: true,
      transport: "stdio",
      latency_ms: 42,
      tool_count: 2,
      tools: ["create_issue", "list_repos"],
      error: null,
    });
    await mount();
    await click("Test connection");

    expect(api.testMcpServer).toHaveBeenCalledWith("github");
    expect(container.textContent).toContain("Connection succeeded");
    expect(container.textContent).toContain("42 ms");
    expect(container.textContent).toContain("create_issue");
  });

  it("disables and deletes a server", async () => {
    vi.mocked(api.disableMcpServer).mockResolvedValue({ ...github, enabled: false });
    vi.mocked(api.deleteMcpServer).mockResolvedValue({ message: "removed" });
    vi.stubGlobal("confirm", vi.fn(() => true));
    await mount();

    await click("Disable");
    await flush();
    expect(api.disableMcpServer).toHaveBeenCalledWith("github");

    await click("Delete");
    await flush();
    expect(api.deleteMcpServer).toHaveBeenCalledWith("github");
  });
});