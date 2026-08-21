import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { ConversationSessionRegistry } from "./conversation-session-registry.js";

const tempDirs: string[] = [];

function registry() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "cursor-conversations-"));
  tempDirs.push(dir);
  const file = path.join(dir, "sessions.json");
  return { file, registry: new ConversationSessionRegistry(file) };
}

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

describe("ConversationSessionRegistry", () => {
  it("returns only messages appended to a known history", () => {
    const { registry: sessions } = registry();
    const key = sessions.key("owner", "conversation", "model");
    const known = [
      { role: "user", content: "one" },
      { role: "assistant", content: "two" },
    ];
    sessions.recordTurn({
      key,
      conversationId: "conversation",
      model: "model",
      cursorSessionId: "cursor-session",
      cwd: "/tmp/workspace",
      messages: known,
    });

    expect(
      sessions.delta(sessions.find(key)!, [
        ...known,
        { role: "user", content: "three" },
      ]),
    ).toEqual([{ role: "user", content: "three" }]);
  });

  it("accepts an exact retry but rejects rewound or changed histories", () => {
    const { registry: sessions } = registry();
    const key = sessions.key("owner", "conversation", "model");
    sessions.recordTurn({
      key,
      conversationId: "conversation",
      model: "model",
      cursorSessionId: "cursor-session",
      cwd: "/tmp/workspace",
      messages: [{ role: "user", content: "original" }],
    });
    const record = sessions.find(key)!;

    expect(
      sessions.delta(record, [{ role: "user", content: "original" }]),
    ).toEqual([]);
    expect(
      sessions.delta(record, [
        { role: "user", content: "changed" },
        { role: "user", content: "new" },
      ]),
    ).toBeUndefined();
  });

  it("persists a provisional binding before a turn finishes", () => {
    const { file, registry: sessions } = registry();
    const key = sessions.key("owner", "conversation", "model");
    sessions.recordPending({
      key,
      conversationId: "conversation",
      model: "model",
      cursorSessionId: "cursor-session",
      cwd: "/tmp/workspace",
      messages: [{ role: "user", content: "in flight" }],
    });

    expect(new ConversationSessionRegistry(file).find(key)).toMatchObject({
      cursorSessionId: "cursor-session",
      pending: true,
    });
  });

  it("persists identifiers and hashes without message bodies", () => {
    const { file, registry: sessions } = registry();
    const key = sessions.key("owner", "conversation", "model");
    sessions.recordTurn({
      key,
      conversationId: "conversation",
      model: "model",
      cursorSessionId: "cursor-session",
      cwd: "/tmp/workspace",
      messages: [{ role: "user", content: "sensitive body" }],
    });

    const raw = fs.readFileSync(file, "utf8");
    expect(raw).not.toContain("sensitive body");
    const restored = new ConversationSessionRegistry(file);
    expect(restored.find(key)).toMatchObject({
      cursorSessionId: "cursor-session",
      cwd: "/tmp/workspace",
    });
  });
});
