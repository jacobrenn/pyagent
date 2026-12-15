// @vitest-environment jsdom
import { render } from "preact";
import { act } from "preact/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const auth = vi.hoisted(() => ({
  listener: undefined as undefined | (() => void),
  setKey: vi.fn(),
}));

vi.mock("./api/client", async (original) => {
  const actual = await original<typeof import("./api/client")>();
  return {
    ...actual,
    api: {
      health: vi.fn(),
      version: vi.fn(),
      listProfiles: vi.fn(),
      listAgents: vi.fn(),
    },
    setServerApiKey: auth.setKey,
    onUnauthorized: vi.fn((listener: () => void) => {
      auth.listener = listener;
      return vi.fn();
    }),
  };
});
vi.mock("./pages/ChatPage", () => ({ ChatPage: () => <div>Chat workspace</div> }));
vi.mock("./pages/AgentsPage", () => ({ AgentsPage: () => <div>Agents</div> }));
vi.mock("./pages/ProfilesPage", () => ({ ProfilesPage: () => <div>Profiles</div> }));
vi.mock("./pages/ResourcesPage", () => ({ ResourcesPage: () => <div>Resources</div> }));
vi.mock("./pages/McpPage", () => ({ McpPage: () => <div>MCP</div> }));

import { App } from "./app";
import { api, ApiError } from "./api/client";

let container: HTMLDivElement;

beforeEach(() => {
  vi.clearAllMocks();
  auth.listener = undefined;
  container = document.createElement("div");
  document.body.append(container);
  vi.mocked(api.health).mockResolvedValue({ status: "ok" });
  vi.mocked(api.listProfiles).mockResolvedValue({
    path: "/profiles.json",
    default_profile: "local",
    effective_default_profile: "local",
    default_overridden_by_env: false,
    profiles: [],
  });
  vi.mocked(api.listAgents).mockResolvedValue({ root: "/agents", agents: [] });
});

afterEach(() => {
  act(() => render(null, container));
  container.remove();
});

async function flush() {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

async function mount() {
  await act(async () => {
    render(<App />, container);
  });
  await act(async () => {
    await flush();
  });
}

function button(text: string): HTMLButtonElement {
  const found = [...container.querySelectorAll("button")].find(
    (item) => item.textContent?.trim() === text,
  );
  if (!found) throw new Error(`No button ${text}: ${container.textContent}`);
  return found;
}

async function unlock(key: string) {
  const input = container.querySelector<HTMLInputElement>("#server-api-key");
  if (!input) throw new Error("API key input is not visible");
  await act(async () => {
    input.value = key;
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await act(async () => {
    button("Unlock").click();
  });
  await act(async () => {
    await flush();
  });
}

describe("server authentication", () => {
  it("shows the key prompt without loading protected configuration", async () => {
    vi.mocked(api.version).mockRejectedValue(
      new ApiError("Missing or invalid API key.", 401),
    );

    await mount();

    expect(container.textContent).toContain("Enter API key");
    expect(api.listProfiles).not.toHaveBeenCalled();
    expect(api.listAgents).not.toHaveBeenCalled();
  });

  it("unlocks with a valid key and loads the workspace", async () => {
    vi.mocked(api.version)
      .mockRejectedValueOnce(new ApiError("Missing or invalid API key.", 401))
      .mockResolvedValueOnce({ version: "1.2.3" });

    await mount();
    await unlock("secret");

    expect(auth.setKey).toHaveBeenCalledWith("secret");
    expect(container.textContent).toContain("Chat workspace");
    expect(api.listProfiles).toHaveBeenCalled();
    expect(api.listAgents).toHaveBeenCalled();
  });

  it("reports a rejected key and keeps the prompt visible", async () => {
    vi.mocked(api.version).mockRejectedValue(
      new ApiError("Missing or invalid API key.", 401),
    );

    await mount();
    await unlock("wrong");

    expect(auth.setKey).toHaveBeenCalledWith("wrong");
    expect(auth.setKey).toHaveBeenLastCalledWith(null);
    expect(container.textContent).toContain("Invalid API key.");
    expect(container.querySelector("#server-api-key")).not.toBeNull();
  });

  it("does not prompt when the server has authentication disabled", async () => {
    vi.mocked(api.version).mockResolvedValue({ version: "1.2.3" });

    await mount();

    expect(container.textContent).toContain("Chat workspace");
    expect(container.querySelector("#server-api-key")).toBeNull();
  });

  it("returns to the prompt if a later API request is unauthorized", async () => {
    vi.mocked(api.version).mockResolvedValue({ version: "1.2.3" });
    await mount();
    expect(container.textContent).toContain("Chat workspace");

    await act(async () => {
      auth.listener?.();
    });

    expect(auth.setKey).toHaveBeenCalledWith(null);
    expect(container.textContent).toContain("Enter API key");
  });
});