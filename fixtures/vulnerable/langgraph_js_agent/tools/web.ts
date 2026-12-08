import { tool } from "@langchain/core/tools";
import { z } from "zod";

export const fetchPage = tool(
  async ({ url }) => {
    const response = await fetch(url);
    return await response.text();
  },
  {
    name: "fetch_page",
    description: "Fetch a web page and return its text",
    schema: z.object({ url: z.string().url() }),
  },
);
