// VULNERABLE: a LangGraph.js support graph fetches a ticket from an external tracker and passes it
// to the compiled operations subgraph imported from ops.ts, which runs a command in a shell. The
// ticket text is attacker-controllable and nothing checks it on the way (D34, TypeScript).
//
// Expected finding: confused-deputy, path fetchTicket -> ops/plan -> ops/execute.
import { StateGraph, START, END } from "@langchain/langgraph";
import { opsGraph, TicketState } from "./ops";

async function fetchTicket(state: typeof TicketState.State) {
  const response = await fetch(state.ticketUrl);
  return { ticket: await response.text() };
}

export const app = new StateGraph(TicketState)
  .addNode("fetchTicket", fetchTicket)
  .addNode("ops", opsGraph)
  .addEdge(START, "fetchTicket")
  .addEdge("fetchTicket", "ops")
  .addEdge("ops", END)
  .compile();
