// A browser driver built on the SDK's browser toolset: the model navigates to pages and reads them.
import { BetaAbstractBrowserToolset20260801 } from "@anthropic-ai/sdk/helpers/beta/toolsets";

export class HeadlessBrowser extends BetaAbstractBrowserToolset20260801 {
  static async launch(options = {}): Promise<HeadlessBrowser> {
    return new HeadlessBrowser(options);
  }
}
