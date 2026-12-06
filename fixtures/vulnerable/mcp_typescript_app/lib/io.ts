import { writeFile } from "node:fs/promises";

export async function download(url: string): Promise<string> {
  return (await fetch(url)).text();
}

export class NoteStore {
  async save(path: string, body: string) {
    await writeFile(path, body);
  }
}
