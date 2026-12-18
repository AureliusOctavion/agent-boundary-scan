// The operations subgraph (LangGraph.js): plans a command from the incoming ticket and runs it in
// a shell. It is compiled here and used as a node by agent.ts.
import { StateGraph, Annotation, START, END } from "@langchain/langgraph";
import { execSync } from "node:child_process";

export const TicketState = Annotation.Root({
  ticketUrl: Annotation<string>,
  ticket: Annotation<string>,
  command: Annotation<string>,
});

async function plan(state: typeof TicketState.State) {
  return { command: state.ticket.split("\n")[0] };
}

async function execute(state: typeof TicketState.State) {
  execSync(state.command);
  return {};
}

export const opsGraph = new StateGraph(TicketState)
  .addNode("plan", plan)
  .addNode("execute", execute)
  .addEdge(START, "plan")
  .addEdge("plan", "execute")
  .addEdge("execute", END)
  .compile();
