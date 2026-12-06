const PAGES = new Set(["install", "usage", "faq"]);

export async function fetchDocs(page: string): Promise<string> {
  if (!PAGES.has(page)) {
    throw new Error("unknown page");
  }
  return (await fetch(`https://docs.example.com/${page}`)).text();
}
