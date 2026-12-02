import type { ToolInfo } from "../types";

export interface McpServerToolGroup {
  server: string;
  pattern: string;
  tools: ToolInfo[];
}

const MCP_SOURCE_PREFIX = "mcp:";
const MCP_TOOL_PREFIX = "mcp__";

export function sanitizeMcpSegment(value: string): string {
  const cleaned = value
    .replace(/[^A-Za-z0-9_-]/g, "_")
    .replace(/^_+|_+$/g, "");
  return cleaned || "x";
}

export function mcpServerPattern(server: string): string {
  return `${MCP_TOOL_PREFIX}${sanitizeMcpSegment(server).slice(0, 24)}__*`;
}

function serverForTool(tool: ToolInfo): string {
  const source = tool.source ?? "";
  if (source.startsWith(MCP_SOURCE_PREFIX)) {
    return source.slice(MCP_SOURCE_PREFIX.length) || "unknown";
  }
  return "unknown";
}

export function groupMcpTools(tools: ToolInfo[]): McpServerToolGroup[] {
  const grouped = new Map<string, ToolInfo[]>();
  for (const tool of tools) {
    const server = serverForTool(tool);
    const bucket = grouped.get(server);
    if (bucket) bucket.push(tool);
    else grouped.set(server, [tool]);
  }
  return [...grouped.entries()]
    .map(([server, serverTools]) => ({
      server,
      pattern: mcpServerPattern(server),
      tools: [...serverTools].sort((a, b) => a.name.localeCompare(b.name)),
    }))
    .sort((a, b) => a.server.localeCompare(b.server));
}

export function hasGlobMagic(value: string): boolean {
  return /[*?[]/.test(value);
}

function escapeRegexChar(char: string): string {
  return /[\\^$.*+?()[\]{}|]/.test(char) ? `\\${char}` : char;
}

function globRegExp(glob: string): RegExp {
  let source = "^";
  for (let index = 0; index < glob.length; index += 1) {
    const char = glob[index];
    if (char === "*") {
      source += ".*";
    } else if (char === "?") {
      source += ".";
    } else if (char === "[") {
      let end = index + 1;
      if (end < glob.length && glob[end] === "!") end += 1;
      if (end < glob.length && glob[end] === "]") end += 1;
      while (end < glob.length && glob[end] !== "]") end += 1;
      if (end >= glob.length) {
        source += "\\[";
      } else {
        let stuff = glob.slice(index + 1, end);
        if (stuff.startsWith("!")) stuff = `^${stuff.slice(1)}`;
        else if (stuff.startsWith("^")) stuff = `\\${stuff}`;
        source += `[${stuff.replace(/\\/g, "\\\\")}]`;
        index = end;
      }
    } else {
      source += escapeRegexChar(char);
    }
  }
  return new RegExp(`${source}$`);
}

export function toolPatternMatches(pattern: string, name: string): boolean {
  if (!hasGlobMagic(pattern)) return pattern === name;
  try {
    return globRegExp(pattern).test(name);
  } catch {
    return pattern === name;
  }
}

export function isToolAllowed(name: string, patterns: string[]): boolean {
  return patterns.some((pattern) => toolPatternMatches(pattern, name));
}

function dedupe(values: string[]): string[] {
  return [...new Set(values)];
}

/** Add an exact tool, or remove it while preserving other glob matches. */
export function setToolAllowed(
  patterns: string[],
  toolName: string,
  allowed: boolean,
  knownToolNames: string[],
): string[] {
  if (allowed) return dedupe([...patterns, toolName]);

  const next: string[] = [];
  for (const pattern of patterns) {
    if (!toolPatternMatches(pattern, toolName)) {
      next.push(pattern);
      continue;
    }
    if (!hasGlobMagic(pattern)) continue;
    for (const known of knownToolNames) {
      if (known !== toolName && toolPatternMatches(pattern, known)) {
        next.push(known);
      }
    }
  }
  return dedupe(next);
}

/**
 * Toggle a whole MCP server. "All" is stored as the server glob so tools
 * added to the server later remain allowed; switching to fine-grained
 * selection materializes concrete tool names.
 */
export function setMcpServerAllowed(
  patterns: string[],
  group: McpServerToolGroup,
  allowed: boolean,
  knownToolNames: string[],
): string[] {
  const serverTools = group.tools.map((tool) => tool.name);
  const serverSet = new Set(serverTools);

  if (allowed) {
    const kept = patterns.filter((pattern) => {
      if (pattern === group.pattern || serverSet.has(pattern)) return false;
      if (hasGlobMagic(pattern)) {
        const matches = knownToolNames.filter((name) =>
          toolPatternMatches(pattern, name),
        );
        if (matches.length > 0 && matches.every((name) => serverSet.has(name))) {
          return false;
        }
      }
      return true;
    });
    return dedupe([...kept, group.pattern]);
  }

  const next: string[] = [];
  for (const pattern of patterns) {
    const matchesServer = serverTools.some((name) =>
      toolPatternMatches(pattern, name),
    );
    if (!matchesServer) {
      next.push(pattern);
      continue;
    }
    if (!hasGlobMagic(pattern)) continue;
    for (const known of knownToolNames) {
      if (!serverSet.has(known) && toolPatternMatches(pattern, known)) {
        next.push(known);
      }
    }
  }
  return dedupe(next);
}