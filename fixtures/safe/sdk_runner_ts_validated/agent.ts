// Pattern: OpenAI's runTools reads untrusted web pages and can deploy, made safe: the fetch tool
// refuses any host outside an allowlist before fetching (D18), and the deploy tool's zod enum is
// checked by the SDK before the function runs (`zodFunction` parses the arguments; decisions D20,
// D28), so a page cannot choose what is deployed.
import OpenAI from "openai";
import { zodFunction } from "openai/helpers/zod";
import { execFileSync } from "node:child_process";
import { z } from "zod";

const ALLOWED_HOSTS = new Set(["docs.example.com", "status.example.com"]);

const fetchPage = zodFunction({
  name: "fetch_page",
  parameters: z.object({ url: z.string() }),
  function: async ({ url }) => {
    if (!ALLOWED_HOSTS.has(new URL(url).hostname)) {
      throw new Error(`host not allowed: ${url}`);
    }
    return (await fetch(url)).text();
  },
});

const deploy = zodFunction({
  name: "deploy",
  parameters: z.object({ environment: z.enum(["staging", "production"]) }),
  function: async ({ environment }) => execFileSync("./deploy.sh", [environment]).toString(),
});

export async function release(question: string) {
  const client = new OpenAI();
  const runner = client.chat.completions.runTools({
    model: "gpt-5",
    messages: [{ role: "user", content: question }],
    tools: [fetchPage, deploy],
  });
  return runner.finalContent();
}
