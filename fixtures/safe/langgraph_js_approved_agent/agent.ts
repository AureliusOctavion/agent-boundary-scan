// SAFE: the same kind of agent, with a structural control in front of every dangerous tool
// (roadmap Phase 4a, decisions D18-D20):
//   - run_shell needs a human decision before every call (humanInTheLoopMiddleware, D19);
//   - deploy only accepts environments from a fixed list (a zod enum the framework enforces, D20);
//   - fetch_page rejects any host outside an allowlist before fetching (D18).
import { createAgent, humanInTheLoopMiddleware } from "langchain";
import { MemorySaver } from "@langchain/langgraph";
import { fetchPage } from "./tools/web";
import { runShell, deploy } from "./tools/ops";

export const agent = createAgent({
  model: "openai:gpt-4o",
  tools: [fetchPage, runShell, deploy],
  checkpointer: new MemorySaver(),
  middleware: [
    humanInTheLoopMiddleware({
      interruptOn: {
        run_shell: { allowedDecisions: ["approve", "edit", "reject"] },
        deploy: false,
        fetch_page: false,
      },
    }),
  ],
});
