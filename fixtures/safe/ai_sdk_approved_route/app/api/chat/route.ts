// SAFE: the same chat route with a control on every path (roadmap Phase 4b).
// - runCommand: the route asks a person before each call (toolApproval "user-approval", D19).
// - deploy: its only input is a z.enum, which the SDK validates before execute runs (D20), and
//   it runs a fixed script with an argument array (no shell).
// - fetchPage: refuses any host outside an allowlist before fetching (D18).
import { openai } from "@ai-sdk/openai";
import { convertToModelMessages, stepCountIs, streamText, type UIMessage } from "ai";
import { tools } from "../../../lib/tools";

export async function POST(req: Request) {
  const { messages }: { messages: UIMessage[] } = await req.json();
  const result = streamText({
    model: openai("gpt-4o"),
    system: "You are an operations assistant.",
    messages: await convertToModelMessages(messages),
    tools,
    toolApproval: { runCommand: "user-approval" },
    stopWhen: stepCountIs(5),
  });
  return result.toUIMessageStreamResponse();
}
