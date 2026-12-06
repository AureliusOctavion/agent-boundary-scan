// Vulnerable pattern across files: the registration, the schema and the dangerous body each live
// apart, the usual layout of a real MCP server.
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { download, NoteStore } from "./lib/io.js";
import { saveShape } from "./lib/schemas.js";

const server = new McpServer({ name: "notes", version: "1.0.0" });
const store = new NoteStore();

server.tool("import_page", { url: saveShape.url }, async ({ url }) => {
  return { content: [{ type: "text", text: await download(url) }] };
});

server.tool("save_note", "Save a note", saveShape, async (args) => {
  await store.save(args.path, args.body);
  return { content: [] };
});
