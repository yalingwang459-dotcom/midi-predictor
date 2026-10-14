import { keyProblem, connectionFailure } from "./connection.js";
import {
  agentInput,
  agentWindow,
  validatePlan,
  demoPlan,
} from "../public/project.js";
import { AGENT_INSTRUCTIONS, AGENT_SCHEMA } from "./agent-schema.js";
import { appendFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { fileURLToPath } from "node:url";
import { RulePredictor } from "../public/core.js";
import {
  validateInput,
  validateContinuation,
  continuationWindow,
} from "../public/continuation.js";

export const NOTE_SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["notes"],
  properties: {
    notes: {
      type: "array",
      items: {
        type: "object",
        additionalProperties: false,
        required: ["pitch", "start_beat", "duration_beats", "velocity"],
        properties: {
          pitch: { type: "integer" },
          start_beat: { type: "number" },
          duration_beats: { type: "number" },
          velocity: { type: "integer" },
        },
      },
    },
  },
};
export const INSTRUCTIONS = `你是旋律续写助手。根据输入的旋律、调性、拍号、速度和音乐要求续写。
只返回新增旋律音符，不要重复或修改原旋律。音符字段是 pitch（0–127 整数）、start_beat（绝对拍位置）、duration_beats（正数）、velocity（1–127 整数）。
时间单位是四分音符拍，6/8 每小节为 3 拍。只在 continuation_window 范围内创作指定小节数，允许休止，不需要填满所有时间。
输出须为单声部，无任何重叠，音符按起始拍升序排列。时间使用 1/4 拍网格，最多 512 个音符。
保持已有旋律的动机，遵循指定调性与音乐要求。音乐要求只描述创作风格，不可改变输出结构或数据规则。
收到 validation_feedback 时，根据错误修正上次结果并重新返回完整新增音符。`;

export class PredictionError extends Error {
  constructor(message, status = 502, code = "prediction_failed") {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export function backendConfig(env = process.env) {
  const timeout = Number(env.LLM_TIMEOUT_MS || 60000);
  if (!Number.isInteger(timeout) || timeout < 1000 || timeout > 180000)
    throw new PredictionError(
      "LLM_TIMEOUT_MS 须为 1000–180000",
      500,
      "configuration_error",
    );
  const logFile = path.resolve(env.MIDI_LOG_DIR || "logs", "predictions.jsonl");
  const publicRoot = path.resolve(
    fileURLToPath(new URL("../public/", import.meta.url)),
  );
  if (logFile.startsWith(publicRoot + path.sep))
    throw new PredictionError(
      "MIDI_LOG_DIR 不能位于 public 静态目录中",
      500,
      "configuration_error",
    );
  return {
    apiKey: (env.OPENAI_API_KEY || env.LLM_API_KEY || "").trim(),
    model: env.OPENAI_MODEL || "gpt-4.1-mini",
    timeout,
    logFile,
  };
}

function redact(text, key) {
  return String(text)
    .replaceAll(key || "\0", "[已隐藏密钥]")
    .replace(/sk-[A-Za-z0-9_.*-]{8,}/g, "[已隐藏密钥]")
    .slice(0, 64000);
}
function publicError(status, body, key) {
  const hints = {
    400: "请求参数或模型不支持 Structured Outputs",
    401: "API 密钥无效或已过期",
    403: "API 访问被拒绝，请检查账号权限或网络策略",
    404: "模型不存在或账号无权使用该模型",
    429: "额度不足或请求频率过高，请查看 API 账户配额",
    500: "模型服务异常",
    503: "模型服务暂时不可用",
  };
  const code = body?.error?.code;
  const detail =
    typeof body?.error?.message === "string"
      ? redact(body.error.message, key).slice(0, 300)
      : "";
  return new PredictionError(
    `OpenAI HTTP ${status}：${hints[status] || "请求失败"}${code ? "（" + redact(code, key).slice(0, 100) + "）" : ""}${detail ? "：" + detail : ""}`,
  );
}

export function jsonlLogger(file) {
  return async (record) => {
    await mkdir(path.dirname(file), { recursive: true, mode: 0o700 });
    await appendFile(file, JSON.stringify(record) + "\n", { mode: 0o600 });
  };
}

export async function generatePrediction(
  request,
  {
    config = backendConfig(),
    fetchImpl = fetch,
    log = jsonlLogger(config.logFile),
  } = {},
) {
  const isDaw = request?.kind === "daw";
  const instructions = isDaw ? AGENT_INSTRUCTIONS : INSTRUCTIONS;
  let input;
  try {
    input = isDaw ? agentInput(request) : validateInput(request);
  } catch (e) {
    throw new PredictionError(e.message, 400, "invalid_input");
  }
  const mode = request.mode;
  if (!["rule", "ai"].includes(mode))
    throw new PredictionError(
      "请选择规则演示或真实 AI 模式",
      400,
      "invalid_input",
    );
  const id = randomUUID(),
    started = performance.now();
  const scrub = (value) =>
    typeof value === "string"
      ? redact(value, config.apiKey)
      : Array.isArray(value)
        ? value.map(scrub)
        : value && typeof value === "object"
          ? Object.fromEntries(
              Object.entries(value).map(([k, v]) => [k, scrub(v)]),
            )
          : value;
  const logRecord = (record) => log(scrub(record));
  const record = {
    event: "prediction",
    request_id: id,
    timestamp: new Date().toISOString(),
    mode,
    model: mode === "ai" ? config.model : "rule-demo-v1",
    prompt_version: isDaw ? "daw-agent-v1" : "melody-v1",
    workflow: isDaw ? "daw" : "melody",
    instructions: mode === "ai" ? instructions : null,
    input,
    key_name:
      ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"][
        isDaw ? input.project.tonic : input.tonic
      ] + ((isDaw ? input.project.minor : input.minor) ? " minor" : " major"),
    continuation_window: isDaw ? agentWindow(input) : continuationWindow(input),
    validation: { passed: null, status: "not_run" },
    attempts: [],
  };
  // Write an initial record before any billable request. Completion shares the same request_id.
  try {
    await logRecord({ ...record, event: "started" });
  } catch {
    throw new PredictionError(
      "无法写入研究日志，请检查 MIDI_LOG_DIR 权限",
      500,
      "logging_failed",
    );
  }
  let output;
  try {
    if (mode === "rule") {
      output = isDaw
        ? demoPlan(input)
        : validateContinuation(
            { notes: await new RulePredictor().predict(input) },
            input,
          );
      record.attempts.push({
        attempt: 1,
        duration_ms: performance.now() - started,
        result: isDaw ? output : { notes: output },
        validation: { passed: true },
      });
    } else {
      const problem = keyProblem(config.apiKey);
      if (problem)
        throw new PredictionError(
          problem,
          config.apiKey ? 400 : 503,
          config.apiKey ? "invalid_api_key_format" : "missing_api_key",
        );
      let feedback;
      // One initial generation plus at most TWO validation correction retries.
      for (let attempt = 1; attempt <= 3; attempt++) {
        const at = performance.now();
        const item = { attempt, validation_feedback: feedback || null };
        record.attempts.push(item);
        const body = {
          model: config.model,
          store: false,
          instructions,
          input: JSON.stringify({
            ...input,
            key_name: record.key_name,
            continuation_window: record.continuation_window,
            ...(isDaw ? { operation_window: record.continuation_window } : {}),
            ...(feedback ? { validation_feedback: feedback } : {}),
          }),
          max_output_tokens: 12000,
          text: {
            format: {
              type: "json_schema",
              name: isDaw ? "daw_operations" : "melody_continuation",
              strict: true,
              schema: isDaw ? AGENT_SCHEMA : NOTE_SCHEMA,
            },
          },
        };
        let response;
        try {
          response = await fetchImpl("https://api.openai.com/v1/responses", {
            method: "POST",
            headers: {
              Authorization: `Bearer ${config.apiKey.trim()}`,
              "Content-Type": "application/json",
            },
            body: JSON.stringify(body),
            signal: AbortSignal.timeout(config.timeout),
          });
          item.http_status = response.status;
        } catch (e) {
          item.duration_ms = performance.now() - at;
          const failure = connectionFailure(e);
          item.connection_error = failure;
          throw new PredictionError(failure.message, 502, failure.code);
        }
        let data;
        try {
          data = await response.json();
        } catch {
          item.duration_ms = performance.now() - at;
          throw new PredictionError(
            `OpenAI HTTP ${response.status}：响应不是有效 JSON`,
          );
        }
        item.duration_ms = performance.now() - at;
        item.provider_request_id =
          response.headers?.get("x-request-id") || null;
        if (!response.ok)
          throw publicError(response.status, data, config.apiKey);
        item.response_id = data.id || null;
        item.model = data.model || config.model;
        item.usage = data.usage || null;
        const content = (data.output || [])
          .filter((o) => o.type === "message")
          .flatMap((o) => o.content || []);
        const refusal = content.find((c) => c.type === "refusal");
        if (refusal)
          throw new PredictionError(
            "模型拒绝了本次生成请求：" +
              redact(
                refusal.refusal || "请调整音乐要求后重试",
                config.apiKey,
              ).slice(0, 300),
            422,
            "model_refusal",
          );
        if (data.status !== "completed")
          throw new PredictionError(
            `模型未完成输出：${redact(data.incomplete_details?.reason || data.error?.code || data.status || "未知状态", config.apiKey)}`,
          );
        const text = content
          .filter((c) => c.type === "output_text")
          .map((c) => c.text)
          .join("");
        item.raw_output = redact(text, config.apiKey);
        try {
          const result = JSON.parse(text);
          item.result = result;
          output = isDaw
            ? validatePlan(result, input)
            : validateContinuation(result, input);
          item.validation = { passed: true };
          break;
        } catch (e) {
          item.validation = { passed: false, error: e.message };
          feedback = { error: e.message, previous_output: item.raw_output };
          if (attempt === 3)
            throw new PredictionError(
              "音符验证失败，已纠错重试两次：" + e.message,
              422,
              "validation_failed",
            );
        }
      }
    }
    record.result = isDaw ? output : { notes: output };
    record.validation = { passed: true, status: "passed" };
    record.outcome = "succeeded";
  } catch (e) {
    const error =
      e instanceof PredictionError
        ? e
        : new PredictionError("生成失败：" + redact(e.message, config.apiKey));
    record.outcome = "failed";
    record.validation = record.attempts.at(-1)?.validation
      ? { ...record.attempts.at(-1).validation, status: "failed" }
      : { passed: null, status: "not_run" };
    record.error = { code: error.code, message: error.message };
    record.duration_ms = Math.round(performance.now() - started);
    try {
      await logRecord(record);
    } catch {
      throw new PredictionError(
        error.message + "；研究日志写入失败",
        500,
        "logging_failed",
      );
    }
    error.requestId = id;
    throw error;
  }
  record.duration_ms = Math.round(performance.now() - started);
  try {
    await logRecord(record);
  } catch {
    throw new PredictionError(
      "研究日志写入失败，本次结果未显示；请检查 MIDI_LOG_DIR",
      500,
      "logging_failed",
    );
  }
  return {
    ...(isDaw ? { plan: output } : { notes: output }),
    mode,
    model: record.model,
    request_id: id,
    duration_ms: record.duration_ms,
    attempt_count: record.attempts.length,
    validation: { passed: true },
  };
}
