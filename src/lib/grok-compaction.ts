const COMPACTION_SIGNATURES = [
  "produce a faithful, concise summary of the conversation so far",
  "single <summary>...</summary> block",
  "do not call or use any tools",
] as const;

const MIN_SUMMARY_CONTENT_LENGTH = 64;

export const GROK_COMPACTION_INSTRUCTION = [
  "This is a Grok Build context-compaction request, not a coding task.",
  "Summarize only the supplied conversation history.",
  "Do not continue the work described in that history and do not use tools.",
  "Return exactly one <summary>...</summary> block and no other text.",
].join(" ");

function contentText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) => {
      if (typeof part === "string") return part;
      if (!part || typeof part !== "object") return "";
      const value = part as { text?: unknown; content?: { text?: unknown } };
      if (typeof value.text === "string") return value.text;
      return typeof value.content?.text === "string"
        ? value.content.text
        : "";
    })
    .join("\n");
}

function lastUserText(messages: readonly any[]): string {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.role === "user") return contentText(message.content);
  }
  return "";
}

export function isGrokCompactionRequest(
  messages: readonly any[],
  explicitKind?: string,
): boolean {
  if (explicitKind?.trim().toLowerCase() === "compaction") return true;
  const text = lastUserText(messages).toLowerCase();
  return COMPACTION_SIGNATURES.every((signature) => text.includes(signature));
}

export type GrokCompactionValidation =
  | { ok: true; summary: string }
  | { ok: false; reason: string };

export function validateGrokCompactionOutput(
  output: string,
): GrokCompactionValidation {
  const trimmed = output.trim();
  const match = trimmed.match(/^<summary>([\s\S]*)<\/summary>$/);
  if (!match) {
    return {
      ok: false,
      reason: "response must contain exactly one summary block",
    };
  }
  const content = match[1].trim();
  if (content.length < MIN_SUMMARY_CONTENT_LENGTH) {
    return { ok: false, reason: "summary content is too short" };
  }
  if (
    (content.match(/<summary>/g)?.length ?? 0) > 0 ||
    (content.match(/<\/summary>/g)?.length ?? 0) > 0
  ) {
    return { ok: false, reason: "nested summary blocks are not allowed" };
  }
  return { ok: true, summary: `<summary>${content}</summary>` };
}
