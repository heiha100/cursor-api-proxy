import { describe, expect, it } from "vitest";

import {
  isGrokCompactionRequest,
  validateGrokCompactionOutput,
} from "./grok-compaction.js";

const compactionPrompt = [
  "Your task is to produce a faithful, concise summary of the conversation so far.",
  "Output the final summary inside a single <summary>...</summary> block.",
  "IMPORTANT: Do NOT call or use any tools.",
].join("\n");

describe("Grok compaction classification", () => {
  it("matches the stable Grok compaction prompt signatures", () => {
    expect(
      isGrokCompactionRequest([
        { role: "user", content: "ordinary request" },
        { role: "user", content: [{ type: "text", text: compactionPrompt }] },
      ]),
    ).toBe(true);
  });

  it("accepts an explicit future request-kind header", () => {
    expect(isGrokCompactionRequest([], "compaction")).toBe(true);
  });

  it("does not classify ordinary summarization requests", () => {
    expect(
      isGrokCompactionRequest([
        { role: "user", content: "Summarize this source file for me." },
      ]),
    ).toBe(false);
  });
});

describe("Grok compaction output validation", () => {
  it("accepts one sufficiently detailed summary block", () => {
    const output = `<summary>${"Useful context. ".repeat(8)}</summary>`;
    expect(validateGrokCompactionOutput(output)).toEqual({
      ok: true,
      summary: `<summary>${"Useful context. ".repeat(8).trim()}</summary>`,
    });
  });

  it("rejects prose outside the block, nesting, and degenerate summaries", () => {
    expect(
      validateGrokCompactionOutput(
        `prefix <summary>${"context ".repeat(10)}</summary>`,
      ).ok,
    ).toBe(false);
    expect(
      validateGrokCompactionOutput(
        `<summary>${"context ".repeat(10)}<summary>x</summary></summary>`,
      ).ok,
    ).toBe(false);
    expect(validateGrokCompactionOutput("<summary>too short</summary>").ok).toBe(
      false,
    );
  });
});
