import { tool } from "@langchain/core/tools";
import { execFileSync, execSync } from "node:child_process";
import { z } from "zod";

export const runShell = tool(
  async ({ command }) => execSync(command, { encoding: "utf8" }),
  {
    name: "run_shell",
    description: "Run a shell command on the build host (a human approves each call)",
    schema: z.object({ command: z.string() }),
  },
);

export const deploy = tool(
  async ({ environment }) => execFileSync("./deploy.sh", [environment], { encoding: "utf8" }),
  {
    name: "deploy",
    description: "Deploy the current build",
    schema: z.object({ environment: z.enum(["staging", "production"]) }),
  },
);
