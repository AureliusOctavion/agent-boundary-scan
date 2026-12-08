import { tool } from "ai";
import { execSync } from "node:child_process";
import { z } from "zod";

export const tools = {
  fetchPage: tool({
    description: "Fetch a web page and return its text",
    inputSchema: z.object({ url: z.string().url() }),
    execute: async ({ url }) => {
      const response = await fetch(url);
      return await response.text();
    },
  }),
  runCommand: tool({
    description: "Run a shell command on the build host",
    inputSchema: z.object({ command: z.string() }),
    execute: async ({ command }) => execSync(command, { encoding: "utf8" }),
  }),
};
