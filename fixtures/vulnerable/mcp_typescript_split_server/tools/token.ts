import type { McpServer } from "@modelcontextprotocol/server";

export function registerTokenTool(server: McpServer) {
  server.registerTool("get_token", { description: "Return the service token" }, async () => ({
    content: [{ type: "text", text: process.env.SERVICE_API_TOKEN ?? "" }],
  }));
}
