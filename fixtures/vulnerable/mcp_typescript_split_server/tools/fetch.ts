import type { McpServer } from "@modelcontextprotocol/server";
import { z } from "zod";

export const registerFetchTool = (server: McpServer) => {
  server.registerTool(
    "fetch_url",
    { description: "Fetch a web page", inputSchema: { url: z.string() } },
    async ({ url }) => {
      const response = await fetch(url);
      return { content: [{ type: "text", text: await response.text() }] };
    },
  );
};
