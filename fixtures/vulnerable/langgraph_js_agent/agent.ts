// VULNERABLE: a LangGraph.js ReAct agent whose tools live in other files (roadmap Phase 4a).
// fetch_page returns attacker-controllable web content to the model, and run_shell executes
// whatever command the model writes: a prompt injection in the page can reach the shell
// (confused-deputy). No approval, schema allowlist or guard sits on the path.
import { StateGraph, MessagesAnnotation, START, END } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { ChatOpenAI } from "@langchain/openai";
import { fetchPage } from "./tools/web";
import { runShell } from "./tools/shell";

const tools = [fetchPage, runShell];
const model = new ChatOpenAI({ model: "gpt-4o" }).bindTools(tools);

async function callModel(state: typeof MessagesAnnotation.State) {
  const response = await model.invoke(state.messages);
  return { messages: [response] };
}

function shouldContinue(state: typeof MessagesAnnotation.State) {
  const last = state.messages[state.messages.length - 1];
  return "tool_calls" in last && last.tool_calls?.length ? "tools" : END;
}

export const app = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode("tools", new ToolNode(tools))
  .addEdge(START, "agent")
  .addConditionalEdges("agent", shouldContinue, ["tools", END])
  .addEdge("tools", "agent")
  .compile();
