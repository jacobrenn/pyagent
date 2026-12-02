import { describe, expect, it } from "vitest";
import type { ToolInfo } from "../types";
import {
  groupMcpTools,
  isToolAllowed,
  mcpServerPattern,
  setMcpServerAllowed,
  setToolAllowed,
  toolPatternMatches,
} from "./agentTools";

function mcpTool(name: string, server: string): ToolInfo {
  return {
    name,
    origin: "mcp",
    source: `mcp:${server}`,
    description: null,
    parameters: null,
  };
}

const githubTools = [
  mcpTool("mcp__github__create_issue", "github"),
  mcpTool("mcp__github__list_repos", "github"),
];
const slackTools = [mcpTool("mcp__slack__post_message", "slack")];
const allNames = [...githubTools, ...slackTools].map((tool) => tool.name);
const githubGroup = groupMcpTools(githubTools)[0];

describe("MCP tool grouping", () => {
  it("groups tools by their registry source and builds a server glob", () => {
    const groups = groupMcpTools([...githubTools, ...slackTools]);
    expect(groups.map((group) => group.server)).toEqual(["github", "slack"]);
    expect(groups[0].pattern).toBe("mcp__github__*");
    expect(groups[0].tools.map((tool) => tool.name)).toEqual([
      "mcp__github__create_issue",
      "mcp__github__list_repos",
    ]);
    expect(mcpServerPattern("github")).toBe("mcp__github__*");
  });

  it("matches exact names and glob patterns like the backend allowlist", () => {
    expect(toolPatternMatches("mcp__github__*", "mcp__github__create_issue")).toBe(true);
    expect(toolPatternMatches("mcp__github__*", "mcp__slack__post_message")).toBe(false);
    expect(toolPatternMatches("mcp__git?ub__*", "mcp__github__create_issue")).toBe(true);
    expect(toolPatternMatches("mcp__github__[cl]*", "mcp__github__list_repos")).toBe(true);
    expect(isToolAllowed("mcp__github__create_issue", ["mcp__github__*"])).toBe(true);
  });
});

describe("MCP allowlist editing", () => {
  it("stores a server-wide selection as a glob", () => {
    expect(setMcpServerAllowed([], githubGroup, true, allNames)).toEqual([
      "mcp__github__*",
    ]);
  });

  it("clears the server glob when the server is unchecked", () => {
    expect(
      setMcpServerAllowed(["mcp__github__*"], githubGroup, false, allNames),
    ).toEqual([]);
  });

  it("materializes fine-grained tools when one tool is removed from a server glob", () => {
    expect(
      setToolAllowed(
        ["mcp__github__*"],
        "mcp__github__create_issue",
        false,
        allNames,
      ),
    ).toEqual(["mcp__github__list_repos"]);
  });

  it("keeps other servers' tools when materializing a broad glob", () => {
    expect(
      setToolAllowed(["*"], "mcp__github__create_issue", false, allNames),
    ).toEqual([
      "mcp__github__list_repos",
      "mcp__slack__post_message",
    ]);
  });

  it("replaces fine-grained server selections with the glob when selecting all", () => {
    expect(
      setMcpServerAllowed(
        ["mcp__github__create_issue", "mcp__github__list_repos"],
        githubGroup,
        true,
        allNames,
      ),
    ).toEqual(["mcp__github__*"]);
  });
});