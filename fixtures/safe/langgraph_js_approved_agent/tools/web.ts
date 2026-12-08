import { tool } from "@langchain/core/tools";
import { z } from "zod";

const ALLOWED_HOSTS = new Set(["docs.example.com", "status.example.com"]);

export const fetchPage = tool(
  async ({ url }) => {
    if (!ALLOWED_HOSTS.has(new URL(url).hostname)) {
      throw new Error("host not allowed");
    }
    const response = await fetch(url);
    return await response.text();
  },
  {
    name: "fetch_page",
    description: "Fetch a page from the internal documentation sites",
    schema: z.object({ url: z.string().url() }),
  },
);
