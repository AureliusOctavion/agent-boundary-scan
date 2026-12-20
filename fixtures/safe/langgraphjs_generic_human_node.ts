// LangGraph.js: a fetched page reaches a shell node, but only through a human-in-the-loop node
// given as a generic function with type arguments (`humanNode<S, U>`, as social-media-agent
// writes its nodes). The `interrupt()` in its body pauses the graph before the shell runs.
// 1.7.0 could not read the instantiated action and reported the path (Phase 8b).
import { StateGraph, START, END, interrupt } from "@langchain/langgraph";
import { execSync } from "node:child_process";

type ReviewState = { url: string; cmd: string };
type ReviewUpdate = Partial<ReviewState>;

async function fetchPage(state: ReviewState): Promise<ReviewUpdate> {
  const response = await fetch(state.url);
  return { cmd: await response.text() };
}

async function humanNode<S, U>(state: S): Promise<U> {
  const approved = interrupt({ question: "Run this command?", state });
  return approved as U;
}

async function runCommand(state: ReviewState): Promise<ReviewUpdate> {
  execSync(state.cmd);
  return {};
}

const builder = new StateGraph<ReviewState>({ channels: { url: null, cmd: null } })
  .addNode("fetchPage", fetchPage)
  .addNode("humanNode", humanNode<ReviewState, ReviewUpdate>)
  .addNode("runCommand", runCommand)
  .addEdge(START, "fetchPage")
  .addEdge("fetchPage", "humanNode")
  .addEdge("humanNode", "runCommand")
  .addEdge("runCommand", END);

export const graph = builder.compile();
