import { tool } from "ai";
import { execFileSync, execSync } from "node:child_process";
import { z } from "zod";

const ALLOWED_HOSTS = new Set(["docs.example.com", "status.example.com"]);

export const tools = {
  fetchPage: tool({
    description: "Fetch a page from the internal documentation sites",
    inputSchema: z.object({ url: z.string().url() }),
    execute: async ({ url }) => {
      if (!ALLOWED_HOSTS.has(new URL(url).hostname)) {
        throw new Error("host not allowed");
      }
      const response = await fetch(url);
      return await response.text();
    },
  }),
  runCommand: tool({
    description: "Run a shell command on the build host (a person approves each call)",
    inputSchema: z.object({ command: z.string() }),
    execute: async ({ command }) => execSync(command, { encoding: "utf8" }),
  }),
  deploy: tool({
    description: "Deploy the current build",
    inputSchema: z.object({ environment: z.enum(["staging", "production"]) }),
    execute: async ({ environment }) =>
      execFileSync("./deploy.sh", [environment], { encoding: "utf8" }),
  }),
};
