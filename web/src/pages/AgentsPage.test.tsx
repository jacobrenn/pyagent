// @vitest-environment jsdom
import { render } from "preact";
import { act } from "preact/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../api/client";
import type { AgentDefinition, ProfilesResponse, ToolInfo } from "../types";
import { AgentsPage } from "./AgentsPage";

vi.mock("../api/client", () => ({
  api: {
    listSkills: vi.fn(),
    listTools: vi.fn(),
    listPrompts: vi.fn(),
    listAgentRevisions: vi.fn(),
    listProfileModels: vi.fn(),
    updateAgent: vi.fn(),
  },
}));

const profiles: ProfilesResponse = {
  path: "/profiles.json",
  default_profile: "local",
  effective_default_profile: "local",
  default_overridden_by_env: false,
  profiles: [{
    name: "local",
    provider: "ollama",
    api_mode: "chat_completions",
    model: "local-default",
    base_url: "http://localhost:11434",
    api_key_env: null,
    has_inline_api_key: false,
    headers: {},
    redacted_headers: [],
    httpx_kwargs: {},
    generation: {},
    is_default: true,
  }],
};

const agent: AgentDefinition = {
  schema_version: 1,
  name: "reviewer",
  revision: 1,
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
  description: "Review code",
  profile: null,
  model: null,
  prompt: null,
  skills: [],
  tools: null,
  workspace: ".",
  max_iterations: null,
  labels: {},
  capabilities: [],
  generation: null,
};

function mcpTool(name: string, server: string): ToolInfo {
  return {
    name,
    origin: "mcp",
    source: `mcp:${server}`,
    description: `${server} tool`,
    parameters: null,
  };
}

const mcpTools = [
  mcpTool("mcp__github__create_issue", "github"),
  mcpTool("mcp__github__list_repos", "github"),
  mcpTool("mcp__slack__post_message", "slack"),
];

let container: HTMLDivElement;
let onRefresh: ReturnType<typeof vi.fn<() => Promise<void>>>;

beforeEach(() => {
  vi.resetAllMocks();
  container = document.createElement("div");
  document.body.append(container);
  onRefresh = vi.fn().mockResolvedValue(undefined);
  vi.mocked(api.listSkills).mockResolvedValue({ cwd: ".", user_dir: "/user", skills: [] });
  vi.mocked(api.listTools).mockResolvedValue({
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
    mcp: mcpTools,
    mcp_error: null,
  });
  vi.mocked(api.listPrompts).mockResolvedValue({ kind: "prompts", root: "/prompts", items: [] });
  vi.mocked(api.listAgentRevisions).mockResolvedValue({ name: agent.name, revisions: [agent] });
  vi.mocked(api.updateAgent).mockImplementation(async (_name, payload) => ({
    ...agent,
    ...payload,
    revision: 2,
  }) as AgentDefinition);
});

afterEach(() => {
  act(() => render(null, container));
  container.remove();
});

async function mount(definition: AgentDefinition = agent) {
  await act(async () => {
    render(
      <AgentsPage
        agents={{ root: "/agents", agents: [definition] }}
        profiles={profiles}
        loading={false}
        onRefresh={onRefresh}
        onRun={vi.fn()}
      />,
      container,
    );
  });
  await act(async () => {
    await Promise.resolve();
  });
}

function labelWithText(text: string): HTMLLabelElement {
  const label = [...container.querySelectorAll("label")].find((item) =>
    item.textContent?.includes(text),
  );
  if (!label) throw new Error(`Missing label containing ${text}: ${container.textContent}`);
  return label;
}

async function toggle(text: string) {
  const input = labelWithText(text).querySelector("input");
  if (!input) throw new Error(`Label ${text} has no checkbox`);
  await act(async () => input.click());
}

async function submit() {
  await act(async () => {
    container.querySelector("form")!.dispatchEvent(
      new Event("submit", { bubbles: true, cancelable: true }),
    );
  });
}

describe("agent MCP tool selection", () => {
  it("can allow every tool from one MCP server", async () => {
    await mount();
    await toggle("All available");

    expect(container.textContent).toContain("github");
    expect(container.textContent).toContain("slack");
    expect(container.textContent).toContain("mcp__github__create_issue");

    await toggle("All tools from github");
    await submit();

    expect(api.updateAgent).toHaveBeenCalledWith(
      "reviewer",
      expect.objectContaining({ tools: ["mcp__github__*"] }),
    );
  });

  it("turns a server glob into fine-grained tools when one is unchecked", async () => {
    await mount({ ...agent, tools: ["mcp__github__*"] });

    const issue = labelWithText("mcp__github__create_issue").querySelector("input")!;
    expect(issue.checked).toBe(true);
    await toggle("mcp__github__create_issue");

    const serverToggle = labelWithText("All tools from github").querySelector("input")!;
    expect(serverToggle.checked).toBe(false);
    expect(serverToggle.indeterminate).toBe(true);

    await submit();
    expect(api.updateAgent).toHaveBeenCalledWith(
      "reviewer",
      expect.objectContaining({ tools: ["mcp__github__list_repos"] }),
    );
  });
});