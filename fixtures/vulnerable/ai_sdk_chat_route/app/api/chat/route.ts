// VULNERABLE: a Next.js chat route on the Vercel AI SDK (roadmap Phase 4b). fetchPage returns
// attacker-controllable web content to the model, and runCommand executes whatever command the
// model writes: a prompt injection in the page can reach the shell (confused-deputy). No approval,
// schema allowlist or guard sits on the path. The tools are imported through the "@/" path alias
// that tsconfig.json defines, as in every Next.js app (roadmap Phase 4b.1).
import { openai } from "@ai-sdk/openai";
import { convertToModelMessages, stepCountIs, streamText, type UIMessage } from "ai";
import { tools } from "@/lib/tools";

export async function POST(req: Request) {
  const { messages }: { messages: UIMessage[] } = await req.json();
  const result = streamText({
    model: openai("gpt-4o"),
    system: "You are an operations assistant.",
    messages: await convertToModelMessages(messages),
    tools,
    stopWhen: stepCountIs(5),
  });
  return result.toUIMessageStreamResponse();
}
