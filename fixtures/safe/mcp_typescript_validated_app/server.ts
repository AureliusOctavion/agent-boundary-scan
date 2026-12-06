// The same shape as the vulnerable TypeScript fixtures, with real structural controls: every
// argument constrained by the input schema, or looked up in an allowlist that throws.
import { McpServer } from "@modelcontextprotocol/server";
import { execFile } from "node:child_process";
import { z } from "zod";
import { fetchDocs } from "./lib/docs.js";

const server = new McpServer({ name: "ops", version: "1.0.0" });

server.registerTool(
  "fetch_docs",
  { description: "Fetch a documentation page", inputSchema: { page: z.string() } },
  async ({ page }) => ({ content: [{ type: "text", text: await fetchDocs(page) }] }),
);

server.registerTool(
  "service_control",
  {
    description: "Control a service",
    inputSchema: z.object({
      action: z.enum(["status", "restart"]),
      unit: z.string().regex(/^[a-z-]{1,32}$/),
      lines: z.number().int(),
    }),
  },
  async ({ action, unit }) => {
    execFile("systemctl", [action, unit]);
    return { content: [] };
  },
);
