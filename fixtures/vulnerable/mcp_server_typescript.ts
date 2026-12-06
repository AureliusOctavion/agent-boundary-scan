// Vulnerable pattern: one MCP server exposes a tool that fetches arbitrary web pages and a tool
// that builds a shell command from its argument. Injected page content can drive the shell tool.
import { McpServer } from "@modelcontextprotocol/server";
import { exec } from "node:child_process";
import { promisify } from "node:util";
import { z } from "zod";

const run = promisify(exec);
const server = new McpServer({ name: "ops", version: "1.0.0" });

server.registerTool(
  "fetch_page",
  { description: "Fetch a web page", inputSchema: z.object({ url: z.string() }) },
  async ({ url }) => {
    const response = await fetch(url);
    return { content: [{ type: "text", text: await response.text() }] };
  },
);

server.registerTool(
  "disk_usage",
  { description: "Report disk usage", inputSchema: z.object({ directory: z.string() }) },
  async ({ directory }) => {
    const { stdout } = await run(`du -sh ${directory}`);
    return { content: [{ type: "text", text: stdout }] };
  },
);
