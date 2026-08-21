import { createHash } from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";

const MAX_RECORDS = 256;
const MAX_AGE_MS = 7 * 24 * 60 * 60 * 1_000;

export type ConversationSessionRecord = {
  conversationId: string;
  model: string;
  cursorSessionId: string;
  cwd: string;
  historyHashes: string[];
  pending?: boolean;
  updatedAt: number;
};

type RecordSessionOptions = {
  key: string;
  conversationId: string;
  model: string;
  cursorSessionId: string;
  cwd: string;
  messages: readonly any[];
};

function digest(value: string): string {
  return createHash("sha256").update(value).digest("hex");
}

function messageDigest(message: any): string {
  return digest(
    JSON.stringify({
      role: message?.role ?? null,
      content: message?.content ?? null,
      name: message?.name ?? null,
      tool_calls: message?.tool_calls ?? null,
      tool_call_id: message?.tool_call_id ?? null,
      reasoning_content: message?.reasoning_content ?? null,
    }),
  );
}

function atomicWrite(filePath: string, value: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const temp = `${filePath}.${process.pid}.tmp`;
  fs.writeFileSync(temp, JSON.stringify(value), {
    encoding: "utf8",
    mode: 0o600,
  });
  fs.renameSync(temp, filePath);
}

export class ConversationSessionRegistry {
  readonly #filePath: string;
  readonly #records = new Map<string, ConversationSessionRecord>();

  constructor(filePath: string) {
    this.#filePath = filePath;
    this.#load();
    this.#sweep();
  }

  key(ownerKey: string, conversationId: string, model: string): string {
    return digest(`${ownerKey}\0${conversationId}\0${model}`);
  }

  fingerprint(messages: readonly any[]): string {
    return digest(messages.map(messageDigest).join("\0"));
  }

  find(key: string): ConversationSessionRecord | undefined {
    this.#sweep();
    return this.#records.get(key);
  }

  delta(
    record: ConversationSessionRecord,
    messages: readonly any[],
  ): any[] | undefined {
    const incoming = messages.map(messageDigest);
    if (incoming.length < record.historyHashes.length) return undefined;
    for (let index = 0; index < record.historyHashes.length; index += 1) {
      if (incoming[index] !== record.historyHashes[index]) return undefined;
    }
    return messages.slice(record.historyHashes.length);
  }

  recordPending(opts: RecordSessionOptions): void {
    this.#record(opts, true);
  }

  recordTurn(opts: RecordSessionOptions): void {
    this.#record(opts, false);
  }

  #record(opts: RecordSessionOptions, pending: boolean): void {
    this.#records.set(opts.key, {
      conversationId: opts.conversationId,
      model: opts.model,
      cursorSessionId: opts.cursorSessionId,
      cwd: opts.cwd,
      historyHashes: opts.messages.map(messageDigest),
      pending,
      updatedAt: Date.now(),
    });
    this.#sweep();
    this.#persist();
  }

  invalidate(key: string): void {
    if (this.#records.delete(key)) this.#persist();
  }

  get size(): number {
    this.#sweep();
    return this.#records.size;
  }

  #load(): void {
    try {
      const parsed = JSON.parse(fs.readFileSync(this.#filePath, "utf8")) as {
        records?: Record<string, ConversationSessionRecord>;
      };
      for (const [key, record] of Object.entries(parsed.records ?? {})) {
        if (record && typeof record.cursorSessionId === "string") {
          this.#records.set(key, record);
        }
      }
    } catch {
      // Missing or malformed state starts empty; callers can replay history.
    }
  }

  #sweep(): void {
    const cutoff = Date.now() - MAX_AGE_MS;
    for (const [key, record] of this.#records) {
      if (!Number.isFinite(record.updatedAt) || record.updatedAt < cutoff) {
        this.#records.delete(key);
      }
    }
    if (this.#records.size <= MAX_RECORDS) return;
    const oldest = [...this.#records.entries()]
      .sort((first, second) => first[1].updatedAt - second[1].updatedAt)
      .slice(0, this.#records.size - MAX_RECORDS);
    for (const [key] of oldest) this.#records.delete(key);
  }

  #persist(): void {
    try {
      atomicWrite(this.#filePath, {
        version: 1,
        records: Object.fromEntries(this.#records),
      });
    } catch (error) {
      console.warn(
        "[cursor-api-proxy] failed to persist conversation session registry: %s",
        error instanceof Error ? error.message : String(error),
      );
    }
  }
}
