// One MCP server, tools registered in other files through two levels of functions, the way the
// official `everything` server is built (decision D17). Each file alone looks harmless; on one
// server, fetched page content can steer the model into exfiltrating the token via fetch_url.
import { McpServer } from "@modelcontextprotocol/server";
import { registerTools } from "./tools/index.js";

export const createServer = () => {
  const server = new McpServer({ name: "split", version: "1.0.0" });
  registerTools(server);
  return server;
};
