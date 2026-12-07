import type { McpServer } from "@modelcontextprotocol/server";
import { registerFetchTool } from "./fetch.js";
import { registerTokenTool } from "./token.js";

export const registerTools = (server: McpServer) => {
  registerFetchTool(server);
  registerTokenTool(server);
};
