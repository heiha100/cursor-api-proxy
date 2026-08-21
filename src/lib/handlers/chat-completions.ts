import { randomUUID } from "node:crypto";
import * as http from "node:http";
import * as path from "node:path";

import type { BridgeConfig } from "../config.js";
import type { CursorExecutionMode } from "../execution-mode.js";
import type { ModelCacheRef } from "./models.js";
import { getCachedCursorModels } from "./models.js";
import { buildAgentFixedArgs } from "../agent-cmd-args.js";
import {
  runAgentStream,
  runAgentSync,
  startAgentToolSession,
} from "../agent-runner.js";
import type { ToolTurnEvent, ToolTurnResult } from "../acp-tool-session.js";
import { createStreamParser } from "../cli-stream-parser.js";
import { json, writeSseHeaders } from "../http.js";
import { resolveModelForExecution } from "../model-map.js";
import {
  buildPromptFromMessages,
  normalizeModelId,
  toolsToSystemText,
  type OpenAiChatCompletionRequest,
} from "../openai.js";
import {
  logAgentError,
  logAccountAssigned,
  logAccountStats,
  logModelResolution,
  logTrafficRequest,
  logTrafficResponse,
  type TrafficMessage,
} from "../request-log.js";
import { rememberResolvedModel, resolveModel } from "../resolve-model.js";
import { resolveRequestMode } from "../resolve-mode.js";
import { resolveWorkspace } from "../workspace.js";
import {
  buildBridgeContextPreamble,
  BRIDGE_AGENT_PROMPT_SEPARATOR,
  readHttpHeader,
} from "../bridge-context-preamble.js";
import { sanitizeMessages } from "../sanitize.js";
import {
  getNextAccountConfigDir,
  reportRequestStart,
  reportRequestEnd,
  reportRateLimit,
  reportRequestSuccess,
  reportRequestError,
  getAccountStats,
} from "../account-pool.js";
import { abortOnClientDisconnect } from "../client-disconnect.js";
import {
  fitPromptToWinCmdline,
  warnPromptTruncated,
} from "../win-cmdline-limit.js";
import {
  chatToolOutputs,
  parseOpenAiFunctionTools,
  resolveToolChoice,
  type ClientToolDefinition,
  type ClientToolOutput,
  type PendingClientToolCall,
} from "../tool-types.js";
import {
  ToolSessionError,
  toolSessionOwnerKey,
  type ToolSessionRecord,
  type ToolSessionRegistry,
} from "../tool-session-registry.js";
import type { ConversationSessionRegistry } from "../conversation-session-registry.js";
import {
  GROK_COMPACTION_INSTRUCTION,
  isGrokCompactionRequest,
  validateGrokCompactionOutput,
} from "../grok-compaction.js";
import { readKeychainToken } from "../token-cache.js";

function isRateLimited(stderr: string): boolean {
  return /\b429\b|rate.?limit|too many requests/i.test(stderr);
}

export type ChatCompletionsCtx = {
  config: BridgeConfig;
  lastRequestedModelRef: { current?: string };
  modelCacheRef: ModelCacheRef;
  toolSessions: ToolSessionRegistry;
  conversationSessions: ConversationSessionRegistry;
};

function chatToolCallWire(calls: readonly PendingClientToolCall[]) {
  return calls.map((call) => ({
    id: call.callId,
    type: "function" as const,
    function: { name: call.name, arguments: call.arguments },
  }));
}

function chatAssistantMessage(result: ToolTurnResult) {
  const calls =
    result.status === "tool_calls"
      ? chatToolCallWire(result.toolCalls)
      : undefined;
  return {
    role: "assistant",
    content: result.text || (calls ? null : ""),
    ...(result.reasoning ? { reasoning_content: result.reasoning } : {}),
    ...(calls ? { tool_calls: calls } : {}),
  };
}

function recordConversationTurn(
  ctx: ChatCompletionsCtx,
  opts: {
    key?: string;
    conversationId?: string;
    model: string;
    session: { sessionId?: string; cwd: string };
    messages: readonly any[];
    result: ToolTurnResult;
  },
) {
  if (!opts.key || !opts.conversationId || !opts.session.sessionId) return;
  ctx.conversationSessions.recordTurn({
    key: opts.key,
    conversationId: opts.conversationId,
    model: opts.model,
    cursorSessionId: opts.session.sessionId,
    cwd: opts.session.cwd,
    messages: [...opts.messages, chatAssistantMessage(opts.result)],
  });
}

function recordPendingConversation(
  ctx: ChatCompletionsCtx,
  opts: {
    key?: string;
    conversationId?: string;
    model: string;
    session: { sessionId?: string; cwd: string };
    messages: readonly any[];
  },
) {
  if (!opts.key || !opts.conversationId || !opts.session.sessionId) return;
  ctx.conversationSessions.recordPending({
    key: opts.key,
    conversationId: opts.conversationId,
    model: opts.model,
    cursorSessionId: opts.session.sessionId,
    cwd: opts.session.cwd,
    messages: opts.messages,
  });
}

const CLIENT_TOOL_ROUTING_INSTRUCTION = [
  "Tool execution is owned by the API client.",
  "When a tool is needed, use only the caller-provided MCP tools attached to this ACP session and wait for their results.",
  "Cursor built-in tools, configured MCP servers, skills, and subagents are not part of this request's tool path.",
  "If no tool is needed, answer normally.",
].join(" ");

const CONTINUE_INTERRUPTED_SESSION_PROMPT = [
  "Continue the interrupted request from this Cursor session.",
  "Preserve work already completed in the session and continue from its current state.",
  CLIENT_TOOL_ROUTING_INSTRUCTION,
].join(" ");

function structuredToolInstruction(instruction?: string): string {
  return [CLIENT_TOOL_ROUTING_INSTRUCTION, instruction]
    .filter(Boolean)
    .join(" ");
}

type RecoveredToolCall = {
  callId: string;
  name: string;
  arguments: string;
  output: string;
  isError: boolean;
};

function recoveredToolCalls(
  messages: readonly any[],
  outputs: readonly { callId: string; output: string; isError?: boolean }[],
): RecoveredToolCall[] {
  const callsById = new Map<
    string,
    Omit<RecoveredToolCall, "output" | "isError">
  >();
  for (const message of messages) {
    if (message?.role !== "assistant" || !Array.isArray(message.tool_calls)) {
      continue;
    }
    for (const value of message.tool_calls) {
      const id = typeof value?.id === "string" ? value.id : "";
      const fn = value?.function;
      const name = typeof fn?.name === "string" ? fn.name : "";
      if (!id || !name) continue;
      if (callsById.has(id)) {
        throw new Error(
          `Duplicate assistant tool call id in recovery history: ${id}`,
        );
      }
      callsById.set(id, {
        callId: id,
        name,
        arguments:
          typeof fn.arguments === "string"
            ? fn.arguments
            : JSON.stringify(fn.arguments ?? {}),
      });
    }
  }
  return outputs.map((output) => {
    const call = callsById.get(output.callId);
    if (!call) {
      throw new Error(
        `Recovered tool result has no matching assistant tool call: ${output.callId}`,
      );
    }
    return {
      ...call,
      output: output.output,
      isError: output.isError === true,
    };
  });
}

function annotateRecoveredToolMessages(
  messages: readonly any[],
  calls: readonly RecoveredToolCall[],
): any[] {
  const byId = new Map(calls.map((call) => [call.callId, call]));
  return messages.map((message) => {
    if (message?.role !== "tool" || typeof message.tool_call_id !== "string") {
      return message;
    }
    const call = byId.get(message.tool_call_id);
    if (!call) return message;
    return {
      ...message,
      content: [
        "Recovered external tool result (authoritative; do not execute this call again).",
        `call_id: ${call.callId}`,
        `name: ${call.name}`,
        `arguments: ${call.arguments}`,
        `is_error: ${call.isError}`,
        "output:",
        call.output,
      ].join("\n"),
    };
  });
}

function chatToolResponse(opts: {
  id: string;
  created: number;
  model: string | undefined;
  result: ToolTurnResult;
  promptLength: number;
}) {
  const completionText = opts.result.text;
  const promptTokens = Math.max(1, Math.round(opts.promptLength / 4));
  const completionTokens = Math.max(
    1,
    Math.round(completionText.length / 4),
  );
  const calls =
    opts.result.status === "tool_calls"
      ? chatToolCallWire(opts.result.toolCalls)
      : undefined;
  return {
    id: opts.id,
    object: "chat.completion",
    created: opts.created,
    model: opts.model,
    choices: [
      {
        index: 0,
        message: chatAssistantMessage(opts.result),
        finish_reason: calls ? "tool_calls" : "stop",
      },
    ],
    usage: {
      prompt_tokens: promptTokens,
      completion_tokens: completionTokens,
      total_tokens: promptTokens + completionTokens,
    },
  };
}

async function writeStructuredChatTurn(opts: {
  res: http.ServerResponse;
  stream: boolean;
  id: string;
  created: number;
  model: string | undefined;
  promptLength: number;
  run: (
    listener?: (event: ToolTurnEvent) => void,
  ) => Promise<ToolTurnResult>;
}): Promise<ToolTurnResult> {
  if (!opts.stream) {
    const result = await opts.run();
    if (!opts.res.destroyed && !opts.res.writableEnded) {
      json(
        opts.res,
        200,
        chatToolResponse({
          id: opts.id,
          created: opts.created,
          model: opts.model,
          result,
          promptLength: opts.promptLength,
        }),
      );
    }
    return result;
  }

  writeSseHeaders(opts.res);
  opts.res.on("error", () => {
    /* The ACP turn may remain live for a Grok conversation retry. */
  });
  const writeChunk = (
    delta: Record<string, unknown>,
    finishReason: string | null = null,
    usage?: Record<string, number>,
  ) => {
    if (opts.res.destroyed || opts.res.writableEnded) return;
    opts.res.write(
      `data: ${JSON.stringify({
        id: opts.id,
        object: "chat.completion.chunk",
        created: opts.created,
        model: opts.model,
        choices: [{ index: 0, delta, finish_reason: finishReason }],
        ...(usage ? { usage } : {}),
      })}\n\n`,
    );
  };
  writeChunk({ role: "assistant" });
  let emittedText = "";
  let emittedReasoning = "";
  const result = await opts.run((event) => {
    if (event.type === "text") {
      emittedText += event.text;
      writeChunk({ content: event.text });
    } else {
      emittedReasoning += event.text;
      writeChunk({ reasoning_content: event.text });
    }
  });
  if (result.reasoning.length > emittedReasoning.length) {
    writeChunk({
      reasoning_content: result.reasoning.slice(emittedReasoning.length),
    });
  }
  if (result.text.length > emittedText.length) {
    writeChunk({ content: result.text.slice(emittedText.length) });
  }
  if (result.status === "tool_calls") {
    result.toolCalls.forEach((call, index) => {
      writeChunk({
        tool_calls: [
          {
            index,
            id: call.callId,
            type: "function",
            function: { name: call.name, arguments: call.arguments },
          },
        ],
      });
    });
  }
  const promptTokens = Math.max(1, Math.round(opts.promptLength / 4));
  const completionTokens = Math.max(1, Math.round(result.text.length / 4));
  writeChunk(
    {},
    result.status === "tool_calls" ? "tool_calls" : "stop",
    {
      prompt_tokens: promptTokens,
      completion_tokens: completionTokens,
      total_tokens: promptTokens + completionTokens,
    },
  );
  if (!opts.res.destroyed && !opts.res.writableEnded) {
    opts.res.write("data: [DONE]\n\n");
    opts.res.end();
  }
  return result;
}

async function handleGrokCompaction(opts: {
  res: http.ServerResponse;
  config: BridgeConfig;
  body: OpenAiChatCompletionRequest;
  messages: readonly any[];
  cursorModel: string;
  modelDisplayName?: string;
  displayModel?: string;
  id: string;
  created: number;
  toolCount: number;
}): Promise<void> {
  const timeoutMs = opts.config.compactionTimeoutMs ?? 90_000;
  const keychainToken = readKeychainToken();
  const executionConfig: BridgeConfig = {
    ...opts.config,
    timeoutMs,
    acpEnv: {
      ...opts.config.acpEnv,
      ...(keychainToken
        ? {
            CURSOR_API_KEY: keychainToken,
            CURSOR_AUTH_TOKEN: keychainToken,
          }
        : {}),
    },
    acpSkipAuthenticate:
      opts.config.acpSkipAuthenticate || Boolean(keychainToken),
  };
  if (!executionConfig.useAcp) {
    json(opts.res, 501, {
      error: {
        message: "Grok compaction isolation requires ACP mode",
        code: "compaction_requires_acp",
        type: "api_error",
      },
    });
    return;
  }

  const { workspaceDir, tempDir } = resolveWorkspace(
    executionConfig,
    undefined,
    true,
  );
  const isolatedConfigDir = path.join(workspaceDir, ".cursor");
  const prompt = `${GROK_COMPACTION_INSTRUCTION}\n\n${buildPromptFromMessages(
    [...opts.messages],
  )}`;
  const cmdArgs = buildAgentFixedArgs(
    executionConfig,
    workspaceDir,
    opts.cursorModel,
    false,
    "ask",
    true,
  );
  const abortController = new AbortController();
  abortOnClientDisconnect(opts.res, abortController);
  opts.res.setHeader("X-Cursor-Proxy-Request-Kind", "compaction");
  console.log(
    "[cursor-api-proxy] Grok compaction detected; dropping %d caller tool%s; timeout=%dms",
    opts.toolCount,
    opts.toolCount === 1 ? "" : "s",
    timeoutMs,
  );

  reportRequestStart(undefined);
  const startedAt = Date.now();
  let out;
  try {
    out = await runAgentSync(
      executionConfig,
      workspaceDir,
      true,
      cmdArgs,
      tempDir,
      prompt,
      isolatedConfigDir,
      abortController.signal,
      opts.modelDisplayName,
      true,
    );
  } catch (error) {
    const latencyMs = Date.now() - startedAt;
    reportRequestEnd(undefined);
    reportRequestError(undefined, latencyMs);
    console.warn(
      "[cursor-api-proxy] Grok compaction ACP startup failed: %s",
      error instanceof Error ? error.message : String(error),
    );
    if (!opts.res.destroyed) {
      json(opts.res, 502, {
        error: {
          message: "Cursor compaction failed to start",
          code: "compaction_agent_error",
          type: "api_error",
        },
      });
    }
    return;
  }
  const latencyMs = Date.now() - startedAt;
  reportRequestEnd(undefined);

  if (abortController.signal.aborted) return;
  if (out.code !== 0) {
    reportRequestError(undefined, latencyMs);
    const toolViolation = out.stderr.includes("ACP tool call rejected");
    const timeout = out.code === 124;
    const code = toolViolation
      ? "compaction_tool_violation"
      : timeout
        ? "compaction_timeout"
        : "compaction_agent_error";
    console.warn(
      "[cursor-api-proxy] Grok compaction failed: code=%s duration=%dms",
      code,
      latencyMs,
    );
    json(opts.res, toolViolation ? 422 : 502, {
      error: {
        message: toolViolation
          ? "Cursor attempted a tool call during text-only compaction"
          : timeout
            ? `Cursor compaction exceeded ${timeoutMs}ms`
            : "Cursor compaction failed",
        code,
        type: "api_error",
      },
    });
    return;
  }

  const validated = validateGrokCompactionOutput(out.stdout);
  if (!validated.ok) {
    reportRequestError(undefined, latencyMs);
    json(opts.res, 502, {
      error: {
        message: `Cursor returned invalid compaction output: ${validated.reason}`,
        code: "compaction_invalid_output",
        type: "api_error",
      },
    });
    return;
  }

  reportRequestSuccess(undefined, latencyMs);
  const summary = validated.summary;
  const promptTokens = Math.max(1, Math.round(prompt.length / 4));
  const completionTokens = Math.max(1, Math.round(summary.length / 4));
  const usage = {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: promptTokens + completionTokens,
  };
  logTrafficResponse(
    executionConfig.verbose,
    opts.displayModel ?? opts.cursorModel,
    summary,
    !!opts.body.stream,
  );

  if (opts.body.stream) {
    writeSseHeaders(opts.res);
    const write = (delta: Record<string, unknown>, finishReason: string | null) =>
      opts.res.write(
        `data: ${JSON.stringify({
          id: opts.id,
          object: "chat.completion.chunk",
          created: opts.created,
          model: opts.displayModel,
          choices: [{ index: 0, delta, finish_reason: finishReason }],
          ...(finishReason ? { usage } : {}),
        })}\n\n`,
      );
    write({ role: "assistant" }, null);
    write({ content: summary }, null);
    write({}, "stop");
    opts.res.write("data: [DONE]\n\n");
    opts.res.end();
    return;
  }

  json(opts.res, 200, {
    id: opts.id,
    object: "chat.completion",
    created: opts.created,
    model: opts.displayModel,
    choices: [
      {
        index: 0,
        message: { role: "assistant", content: summary },
        finish_reason: "stop",
      },
    ],
    usage,
  });
}

export async function handleChatCompletions(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  ctx: ChatCompletionsCtx,
  rawBody: string,
  method: string,
  pathname: string,
  remoteAddress: string,
): Promise<void> {
  const { config, lastRequestedModelRef, modelCacheRef } = ctx;
  const body = JSON.parse(rawBody || "{}") as OpenAiChatCompletionRequest;
  const cleanMessages = sanitizeMessages(body.messages ?? []);
  const compaction = isGrokCompactionRequest(
    cleanMessages,
    readHttpHeader(req.headers, "x-grok-request-kind"),
  );
  const rawToolCount =
    (Array.isArray(body.tools) ? body.tools.length : 0) +
    (Array.isArray(body.functions) ? body.functions.length : 0);
  let selectedTools: ClientToolDefinition[];
  let toolInstruction: string | undefined;
  let requireToolCall = false;
  let maxParallelToolCalls: number | undefined;
  let submittedToolOutputs: ClientToolOutput[];
  try {
    if (compaction) {
      selectedTools = [];
      submittedToolOutputs = [];
    } else {
      const parsedTools = parseOpenAiFunctionTools(body.tools, body.functions);
      const choice = resolveToolChoice(
        parsedTools,
        body.tool_choice ?? body.function_call,
        {
          parallelToolCalls: (body as any).parallel_tool_calls,
        },
      );
      selectedTools = choice.tools;
      toolInstruction = choice.instruction;
      requireToolCall = choice.required;
      maxParallelToolCalls = choice.maxParallelToolCalls;
      submittedToolOutputs = chatToolOutputs(body.messages ?? []);
    }
  } catch (error) {
    json(res, 400, {
      error: {
        message: error instanceof Error ? error.message : String(error),
        code: "invalid_tools",
        type: "invalid_request_error",
      },
    });
    return;
  }
  const ownerKey = toolSessionOwnerKey(req, remoteAddress);
  const grokConversationId = readHttpHeader(req.headers, "x-grok-conv-id");
  const requested = normalizeModelId(body.model);
  const model = resolveModel(requested, lastRequestedModelRef, config);
  const models = await getCachedCursorModels(config, modelCacheRef);
  const decision = resolveModelForExecution({
    requested: model,
    defaultModel: config.defaultModel,
    availableCursorIds: models.map((m) => m.id),
  });
  const cursorModel = decision.final;
  rememberResolvedModel(cursorModel, lastRequestedModelRef);
  logModelResolution(config.verbose, decision);
  // When request is "default", use defaultModel for response display (dashboard) if set; else echo "default"
  const displayModel =
    decision.requestedWasDefault && config.defaultModel !== "default"
      ? config.defaultModel
      : model;
  const modelCatalogName = models.find(
    (item) => item.id === cursorModel,
  )?.name;
  const id = `chatcmpl_${randomUUID().replace(/-/g, "")}`;
  const created = Math.floor(Date.now() / 1000);

  if (compaction) {
    await handleGrokCompaction({
      res,
      config,
      body,
      messages: cleanMessages,
      cursorModel,
      modelDisplayName: modelCatalogName,
      displayModel,
      id,
      created,
      toolCount: rawToolCount,
    });
    return;
  }

  const conversationKey = grokConversationId
    ? ctx.conversationSessions.key(ownerKey, grokConversationId, cursorModel)
    : undefined;
  const requestFingerprint = conversationKey
    ? ctx.conversationSessions.fingerprint(cleanMessages)
    : undefined;

  let recoveryReplay = false;
  let structuredToolStart =
    config.useAcp &&
    selectedTools.length > 0 &&
    submittedToolOutputs.length === 0;
  let toolsText = structuredToolStart
    ? undefined
    : body.tool_choice === "none"
      ? undefined
      : toolsToSystemText(body.tools, body.functions);
  let messagesWithTools = [
    ...(structuredToolStart
      ? [
          {
            role: "system",
            content: structuredToolInstruction(toolInstruction),
          },
        ]
      : []),
    ...(toolsText ? [{ role: "system", content: toolsText }] : []),
    ...cleanMessages,
  ];
  let prompt = buildPromptFromMessages(messagesWithTools);

  const trafficMessages: TrafficMessage[] = cleanMessages.map((m: any) => {
    const content =
      typeof m?.content === "string"
        ? m.content
        : Array.isArray(m?.content)
          ? (m.content as Array<{ type?: string; text?: string }>)
              .filter((p) => p.type === "text")
              .map((p) => p.text ?? "")
              .join("")
          : "";
    return { role: String(m?.role ?? "user"), content };
  });
  logTrafficRequest(
    config.verbose,
    model ?? cursorModel,
    trafficMessages,
    !!body.stream,
  );

  if (config.useAcp && structuredToolStart && conversationKey) {
    const liveRecord = ctx.toolSessions.findByConversationKey(
      "chat",
      ownerKey,
      conversationKey,
    );
    if (
      liveRecord &&
      liveRecord.requestFingerprint === requestFingerprint
    ) {
      const session = liveRecord.session;
      if (session.sessionId) {
        res.setHeader("X-Cursor-Proxy-Session-Id", session.sessionId);
        res.setHeader("X-Cursor-Proxy-Session-Binding", "live-retry");
      }
      try {
        const result = await writeStructuredChatTurn({
          res,
          stream: !!body.stream,
          id,
          created,
          model: displayModel,
          promptLength: 0,
          run: (listener) => ctx.toolSessions.collect(liveRecord, listener),
        });
        recordConversationTurn(ctx, {
          key: conversationKey,
          conversationId: grokConversationId,
          model: cursorModel,
          session,
          messages: cleanMessages,
          result,
        });
        logTrafficResponse(
          config.verbose,
          model ?? cursorModel,
          result.text,
          !!body.stream,
        );
        if (session.closed || session.terminal) {
          ctx.toolSessions.remove(liveRecord);
        }
      } catch (error) {
        if (!res.headersSent) {
          json(res, 500, {
            error: {
              message: error instanceof Error ? error.message : String(error),
              code: "tool_session_error",
              type: "api_error",
            },
          });
        }
      }
      return;
    }
    if (liveRecord) {
      ctx.toolSessions.remove(liveRecord);
      await liveRecord.session.close().catch(() => undefined);
    }
  }

  if (config.useAcp && submittedToolOutputs.length > 0) {
    const record = ctx.toolSessions.findByCallIds(
      "chat",
      ownerKey,
      submittedToolOutputs.map((output) => output.callId),
    );
    if (record) {
      const configDir = record.configDir;
      logAccountAssigned(configDir);
      reportRequestStart(configDir);
      const startedAt = Date.now();
      const abortController = new AbortController();
      abortOnClientDisconnect(res, abortController);
      abortController.signal.addEventListener(
        "abort",
        () => void record.session.close(),
        { once: true },
      );
      if (record.session.sessionId) {
        res.setHeader("X-Cursor-Proxy-Session-Id", record.session.sessionId);
        res.setHeader("X-Cursor-Proxy-Session-Binding", "live-tool");
      }
      try {
        const result = await writeStructuredChatTurn({
          res,
          stream: !!body.stream,
          id,
          created,
          model: displayModel,
          promptLength: prompt.length,
          run: (listener) =>
            ctx.toolSessions.resume(record, submittedToolOutputs, listener),
        });
        recordConversationTurn(ctx, {
          key: conversationKey,
          conversationId: grokConversationId,
          model: cursorModel,
          session: record.session,
          messages: cleanMessages,
          result,
        });
        reportRequestSuccess(configDir, Date.now() - startedAt);
        logTrafficResponse(
          config.verbose,
          model ?? cursorModel,
          result.text,
          !!body.stream,
        );
      } catch (error) {
        reportRequestError(configDir, Date.now() - startedAt);
        if (!res.headersSent) {
          json(res, error instanceof ToolSessionError ? error.status : 500, {
            error: {
              message: error instanceof Error ? error.message : String(error),
              code:
                error instanceof ToolSessionError
                  ? error.code
                  : "tool_session_error",
            },
          });
        } else if (!res.writableEnded) {
          res.write(
            `data: ${JSON.stringify({
              error: {
                message: error instanceof Error ? error.message : String(error),
                code: "tool_session_error",
              },
            })}\n\n`,
          );
          res.write("data: [DONE]\n\n");
          res.end();
        }
      } finally {
        reportRequestEnd(configDir);
        logAccountStats(config.verbose, getAccountStats());
      }
      return;
    }

    if (!grokConversationId) {
      json(res, 409, {
        error: {
          message:
            "Tool session is missing or expired; restart the conversation",
          code: "tool_session_expired",
          type: "invalid_request_error",
        },
      });
      return;
    }
    let recoveredCalls: RecoveredToolCall[];
    try {
      recoveredCalls = recoveredToolCalls(cleanMessages, submittedToolOutputs);
    } catch (error) {
      json(res, 409, {
        error: {
          message: error instanceof Error ? error.message : String(error),
          code: "tool_session_recovery_invalid",
          type: "invalid_request_error",
        },
      });
      return;
    }
    structuredToolStart = selectedTools.length > 0;
    requireToolCall = false;
    toolInstruction = undefined;
    toolsText = structuredToolStart
      ? undefined
      : body.tool_choice === "none"
        ? undefined
        : toolsToSystemText(body.tools, body.functions);
    const recoveredMessages = annotateRecoveredToolMessages(
      cleanMessages,
      recoveredCalls,
    );
    messagesWithTools = [
      {
        role: "system",
        content: [
          "A prior Cursor ACP session ended while Grok Build was waiting for external tool results.",
          "The recovered trailing tool results in this conversation are authoritative.",
          "Do not execute those recovered calls again. Continue from their results.",
        ].join(" "),
      },
      ...(structuredToolStart
        ? [
            {
              role: "system",
              content: structuredToolInstruction(),
            },
          ]
        : []),
      ...(toolsText ? [{ role: "system", content: toolsText }] : []),
      ...recoveredMessages,
    ];
    prompt = buildPromptFromMessages(messagesWithTools);
    submittedToolOutputs = [];
    recoveryReplay = true;
    if (conversationKey) ctx.conversationSessions.invalidate(conversationKey);
    res.setHeader("X-Cursor-Proxy-Tool-Recovery", "replay");
    console.warn(
      "[cursor-api-proxy] replaying expired tool session for Grok conversation %s (%d result%s)",
      grokConversationId,
      recoveredCalls.length,
      recoveredCalls.length === 1 ? "" : "s",
    );
  }

  let mode: CursorExecutionMode;
  try {
    mode = resolveRequestMode(
      config,
      req.headers["x-cursor-mode"],
      body.mode,
    );
  } catch (e) {
    const msg = e instanceof Error ? e.message : "Invalid mode";
    json(res, 400, { error: { message: msg, code: "invalid_mode" } });
    return;
  }

  const effectiveChatOnly =
    mode === "ask"
      ? config.chatOnlyWorkspace
      : config.chatOnlyWorkspaceExplicit && config.chatOnlyWorkspace;

  const headerWs = req.headers["x-cursor-workspace"];
  let workspaceDir: string;
  let tempDir: string | undefined;
  try {
    const ws = resolveWorkspace(config, headerWs, effectiveChatOnly);
    workspaceDir = ws.workspaceDir;
    tempDir = ws.tempDir;
  } catch (e) {
    const msg = e instanceof Error ? e.message : "Invalid workspace";
    json(res, 400, { error: { message: msg, code: "invalid_workspace" } });
    return;
  }

  const agentPrompt = config.contextPreamble
    ? `${buildBridgeContextPreamble({
        headers: req.headers,
        bridgeWorkspaceBase: config.workspace,
        agentWorkspaceDir: workspaceDir,
        isolatedChatOnly: tempDir !== undefined,
        cursorMode: mode,
        contextExtra: config.contextExtra,
      })}${BRIDGE_AGENT_PROMPT_SEPARATOR}${prompt}`
    : prompt;

  let sessionPrompt = agentPrompt;
  let resumeSessionId: string | undefined;
  if (structuredToolStart && conversationKey && !recoveryReplay) {
    const binding = ctx.conversationSessions.find(conversationKey);
    if (binding && binding.cwd === workspaceDir) {
      const deltaMessages = ctx.conversationSessions.delta(
        binding,
        cleanMessages,
      );
      if (deltaMessages) {
        sessionPrompt =
          deltaMessages.length > 0
            ? buildPromptFromMessages(deltaMessages)
            : CONTINUE_INTERRUPTED_SESSION_PROMPT;
        resumeSessionId = binding.cursorSessionId;
      } else {
        ctx.conversationSessions.invalidate(conversationKey);
      }
    } else if (binding) {
      ctx.conversationSessions.invalidate(conversationKey);
    }
  }

  const fixedArgs = buildAgentFixedArgs(
    config,
    workspaceDir,
    cursorModel,
    !!body.stream,
    mode,
    effectiveChatOnly,
  );
  const fit = fitPromptToWinCmdline(config.agentBin, fixedArgs, agentPrompt, {
    maxCmdline: config.winCmdlineMax,
    platform: process.platform,
    cwd: workspaceDir,
  });
  if (!fit.ok) {
    json(res, 500, {
      error: {
        message: fit.error,
        code: "windows_cmdline_limit",
        type: "api_error",
      },
    });
    return;
  }
  if (fit.truncated) {
    warnPromptTruncated(fit.originalLength, fit.finalPromptLength);
  }
  // When the prompt is delivered via stdin (or ACP), keep it OUT of argv,
  // otherwise a long prompt still blows past the kernel ARG_MAX (spawn E2BIG
  // on Linux). fit.args appends the full prompt for the argv path only.
  const cmdArgs =
    config.promptViaStdin || config.useAcp ? fixedArgs : fit.args;

  const promptForAgent =
    config.promptViaStdin || config.useAcp ? agentPrompt : undefined;

  const truncatedHeaders = fit.truncated
    ? { "X-Cursor-Proxy-Prompt-Truncated": "true" }
    : undefined;

  if (structuredToolStart) {
    const configDir = getNextAccountConfigDir();
    logAccountAssigned(configDir);
    reportRequestStart(configDir);
    const startedAt = Date.now();
    const abortController = new AbortController();
    abortOnClientDisconnect(res, abortController);
    const preserveForConversation = Boolean(conversationKey);
    let record: ToolSessionRecord | undefined;
    try {
      const session = await startAgentToolSession({
        config,
        workspaceDir,
        effectiveChatOnly,
        cmdArgs,
        prompt: sessionPrompt,
        resumeSessionId,
        fallbackPrompt: agentPrompt,
        tools: selectedTools,
        tempDir,
        configDir,
        signal: preserveForConversation ? undefined : abortController.signal,
        modelDisplayName: modelCatalogName,
        requireToolCall,
        maxParallelToolCalls,
      });
      if (session.sessionId) {
        res.setHeader("X-Cursor-Proxy-Session-Id", session.sessionId);
        res.setHeader(
          "X-Cursor-Proxy-Session-Binding",
          recoveryReplay ? "replay" : session.resumed ? "load" : "new",
        );
      }
      record = ctx.toolSessions.createRecord({
        api: "chat",
        ownerKey,
        model: displayModel ?? cursorModel,
        configDir,
        conversationKey,
        requestFingerprint,
        session,
      });
      recordPendingConversation(ctx, {
        key: conversationKey,
        conversationId: grokConversationId,
        model: cursorModel,
        session,
        messages: cleanMessages,
      });
      if (!preserveForConversation) {
        abortController.signal.addEventListener(
          "abort",
          () => void session.close(),
          { once: true },
        );
      }
      const result = await writeStructuredChatTurn({
        res,
        stream: !!body.stream,
        id,
        created,
        model: displayModel,
        promptLength: session.resumed
          ? sessionPrompt.length
          : agentPrompt.length,
        run: (listener) => ctx.toolSessions.collect(record!, listener),
      });
      recordConversationTurn(ctx, {
        key: conversationKey,
        conversationId: grokConversationId,
        model: cursorModel,
        session,
        messages: cleanMessages,
        result,
      });
      reportRequestSuccess(configDir, Date.now() - startedAt);
      if (
        result.status === "completed" &&
        result.stderr &&
        isRateLimited(result.stderr)
      ) {
        reportRateLimit(configDir, 60_000);
      }
      logTrafficResponse(
        config.verbose,
        model ?? cursorModel,
        result.text,
        !!body.stream,
      );
    } catch (error) {
      if (record) {
        ctx.toolSessions.remove(record);
        await record.session.close().catch(() => undefined);
      }
      reportRequestError(configDir, Date.now() - startedAt);
      if (!res.headersSent) {
        json(res, 500, {
          error: {
            message: error instanceof Error ? error.message : String(error),
            code: "tool_session_error",
            type: "api_error",
          },
        });
      } else if (!res.writableEnded) {
        res.write(
          `data: ${JSON.stringify({
            error: {
              message: error instanceof Error ? error.message : String(error),
              code: "tool_session_error",
            },
          })}\n\n`,
        );
        res.write("data: [DONE]\n\n");
        res.end();
      }
    } finally {
      reportRequestEnd(configDir);
      logAccountStats(config.verbose, getAccountStats());
    }
    return;
  }

  if (body.stream) {
    const configDir = getNextAccountConfigDir();
    logAccountAssigned(configDir);
    reportRequestStart(configDir);
    const streamStart = Date.now();

    const abortController = new AbortController();
    abortOnClientDisconnect(res, abortController);

    writeSseHeaders(res, truncatedHeaders);
    res.on("error", () => {
      /* client disconnected mid-stream */
    });

    if (config.useAcp && typeof promptForAgent === "string") {
      let accumulated = "";
      runAgentStream(
        config,
        workspaceDir,
        effectiveChatOnly,
        cmdArgs,
        (chunk) => {
          accumulated += chunk;
          res.write(
            `data: ${JSON.stringify({
              id,
              object: "chat.completion.chunk",
              created,
              model: displayModel,
              choices: [
                { index: 0, delta: { content: chunk }, finish_reason: null },
              ],
            })}\n\n`,
          );
        },
        tempDir,
        promptForAgent,
        configDir,
        abortController.signal,
        modelCatalogName,
      )
        .then(({ code, stderr: stderrOut }) => {
          const latencyMs = Date.now() - streamStart;
          reportRequestEnd(configDir);

          if (stderrOut && isRateLimited(stderrOut)) {
            reportRateLimit(configDir, 60000);
          }

          if (abortController.signal.aborted) {
            /* client disconnected — do not count as success or failure */
          } else if (code !== 0) {
            reportRequestError(configDir, latencyMs);
            const publicMsg = logAgentError(
              config.sessionsLogPath,
              method,
              pathname,
              remoteAddress,
              code,
              stderrOut,
            );
            res.write(
              `data: ${JSON.stringify({
                error: { message: publicMsg, code: "cursor_cli_error" },
              })}\n\n`,
            );
            res.write("data: [DONE]\n\n");
            logAccountStats(config.verbose, getAccountStats());
            res.end();
            return;
          } else {
            reportRequestSuccess(configDir, latencyMs);
          }
          logAccountStats(config.verbose, getAccountStats());
          logTrafficResponse(
            config.verbose,
            model ?? cursorModel,
            accumulated,
            true,
          );
          const promptTokens = Math.max(1, Math.round(agentPrompt.length / 4));
          const completionTokens = Math.max(
            1,
            Math.round(accumulated.length / 4),
          );
          res.write(
            `data: ${JSON.stringify({
              id,
              object: "chat.completion.chunk",
              created,
              model: displayModel,
              choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
              usage: {
                prompt_tokens: promptTokens,
                completion_tokens: completionTokens,
                total_tokens: promptTokens + completionTokens,
              },
            })}\n\n`,
          );
          res.write("data: [DONE]\n\n");
          res.end();
        })
        .catch((err) => {
          reportRequestEnd(configDir);
          if (!abortController.signal.aborted) {
            reportRequestError(configDir, Date.now() - streamStart);
            res.write(
              `data: ${JSON.stringify({
                error: {
                  message:
                    "The Cursor agent stream failed. See server logs for details.",
                  code: "cursor_cli_error",
                },
              })}\n\n`,
            );
            res.write("data: [DONE]\n\n");
          }
          console.error(
            `[${new Date().toISOString()}] Agent stream error:`,
            err,
          );
          res.end();
        });
      return;
    }

    let accumulated = "";
    const parseLine = createStreamParser(
      (text) => {
        accumulated += text;
        res.write(
          `data: ${JSON.stringify({
            id,
            object: "chat.completion.chunk",
            created,
            model: displayModel,
            choices: [
              { index: 0, delta: { content: text }, finish_reason: null },
            ],
          })}\n\n`,
        );
      },
      () => {
        logTrafficResponse(
          config.verbose,
          model ?? cursorModel,
          accumulated,
          true,
        );
        const promptTokens = Math.max(1, Math.round(agentPrompt.length / 4));
        const completionTokens = Math.max(
          1,
          Math.round(accumulated.length / 4),
        );
        res.write(
          `data: ${JSON.stringify({
            id,
            object: "chat.completion.chunk",
            created,
            model: displayModel,
            choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
            usage: {
              prompt_tokens: promptTokens,
              completion_tokens: completionTokens,
              total_tokens: promptTokens + completionTokens,
            },
          })}\n\n`,
        );
        res.write("data: [DONE]\n\n");
      },
    );

    runAgentStream(
      config,
      workspaceDir,
      effectiveChatOnly,
      cmdArgs,
      parseLine,
      tempDir,
      promptForAgent,
      configDir,
      abortController.signal,
      modelCatalogName,
    )
      .then(({ code, stderr: stderrOut }) => {
        const latencyMs = Date.now() - streamStart;
        reportRequestEnd(configDir);

        if (stderrOut && isRateLimited(stderrOut)) {
          reportRateLimit(configDir, 60000);
        }

        if (abortController.signal.aborted) {
          /* client disconnected — do not count as success or failure */
        } else if (code !== 0) {
          reportRequestError(configDir, latencyMs);
          logAgentError(
            config.sessionsLogPath,
            method,
            pathname,
            remoteAddress,
            code,
            stderrOut,
          );
        } else {
          reportRequestSuccess(configDir, latencyMs);
        }
        logAccountStats(config.verbose, getAccountStats());
        res.end();
      })
      .catch((err) => {
        reportRequestEnd(configDir);
        if (!abortController.signal.aborted) {
          reportRequestError(configDir, Date.now() - streamStart);
        }
        console.error(
          `[${new Date().toISOString()}] Agent stream error:`,
          err,
        );
        res.end();
      });
    return;
  }

  const configDir = getNextAccountConfigDir();
  logAccountAssigned(configDir);
  reportRequestStart(configDir);
  const syncStart = Date.now();

  const abortController = new AbortController();
  abortOnClientDisconnect(res, abortController);

  const out = await runAgentSync(
    config,
    workspaceDir,
    effectiveChatOnly,
    cmdArgs,
    tempDir,
    promptForAgent,
    configDir,
    abortController.signal,
    modelCatalogName,
  );
  const syncLatency = Date.now() - syncStart;
  reportRequestEnd(configDir);

  if (out.stderr && isRateLimited(out.stderr)) {
    reportRateLimit(configDir, 60000);
  }

  if (out.code !== 0) {
    reportRequestError(configDir, syncLatency);
    logAccountStats(config.verbose, getAccountStats());
    const errMsg = logAgentError(
      config.sessionsLogPath,
      method,
      pathname,
      remoteAddress,
      out.code,
      out.stderr,
    );
    json(res, 500, {
      error: { message: errMsg, code: "cursor_cli_error" },
    });
    return;
  }

  reportRequestSuccess(configDir, syncLatency);
  const content = out.stdout.trim();
  logTrafficResponse(config.verbose, model ?? cursorModel, content, false);

  const promptTokens = Math.max(1, Math.round(agentPrompt.length / 4));
  const completionTokens = Math.max(1, Math.round(content.length / 4));
  const totalTokens = promptTokens + completionTokens;

  logAccountStats(config.verbose, getAccountStats());
  json(
    res,
    200,
    {
      id,
      object: "chat.completion",
      created,
      model: displayModel,
      choices: [
        {
          index: 0,
          message: { role: "assistant", content },
          finish_reason: "stop",
        },
      ],
      usage: {
        prompt_tokens: promptTokens,
        completion_tokens: completionTokens,
        total_tokens: totalTokens,
      },
    },
    truncatedHeaders,
  );
}
