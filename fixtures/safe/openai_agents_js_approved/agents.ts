// The same research -> ops setup as fixtures/vulnerable/openai_agents_js_research, made safe: the
// shell tool needs a person's approval for every call (needsApproval: true, decision D19), and the
// deploy tool only accepts environments from a zod enum, which the SDK validates before execute
// runs (decision D20).
import { Agent, tool, webSearchTool } from "@openai/agents";
import { execFileSync, execSync } from "node:child_process";
import { z } from "zod";

const runCommand = tool({
  name: "run_command",
  description: "Run a shell command on the build host",
  parameters: z.object({ command: z.string() }),
  needsApproval: true,
  execute: async ({ command }) => execSync(command, { encoding: "utf8" }),
});

const deploy = tool({
  name: "deploy",
  description: "Deploy the current build",
  parameters: z.object({ environment: z.enum(["staging", "production"]) }),
  execute: async ({ environment }) => execFileSync("deploy", [environment], { encoding: "utf8" }),
});

export const opsAgent = new Agent({
  name: "Ops agent",
  instructions: "Carry out operational tasks you are given.",
  tools: [runCommand, deploy],
});

export const researchAgent = new Agent({
  name: "Research agent",
  instructions: "Research the question on the web; delegate any operational follow-up to ops.",
  tools: [
    webSearchTool(),
    opsAgent.asTool({ toolName: "ask_ops", toolDescription: "Ask the ops agent to do something" }),
  ],
});
