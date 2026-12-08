import { tool } from "@langchain/core/tools";
import { execSync } from "node:child_process";
import { z } from "zod";

export const runShell = tool(
  async ({ command }) => execSync(command, { encoding: "utf8" }),
  {
    name: "run_shell",
    description: "Run a shell command on the build host",
    schema: z.object({ command: z.string() }),
  },
);
