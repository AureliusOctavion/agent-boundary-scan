import { z } from "zod";

export const saveShape = { url: z.string(), path: z.string(), body: z.string() };
