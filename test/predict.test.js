import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, readFile, stat, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import {
  backendConfig,
  generatePrediction,
  jsonlLogger,
  NOTE_SCHEMA,
} from "../backend/predict.js";
import { validateInput, validateContinuation } from "../public/continuation.js";
import { example } from "../public/core.js";
import { createServer } from "../server.js";
const input = () => ({
  mode: "ai",
  notes: example(),
  tempo: 120,
  numerator: 4,
  denominator: 4,
  bars: 2,
  tonic: 0,
  minor: false,
  requirements: "温柔抒情，延续动机",
});
const note = (changes = {}) => ({
  pitch: 64,
  start_beat: 8,
  duration_beats: 1,
  velocity: 90,
  ...changes,
});
const config = {
  apiKey: "test-backend-only-key",
  model: "configured-model",
  timeout: 1000,
  logFile: "/tmp/unused-midi-test-log",
};
const response = (notes, status = "completed") =>
  new Response(
    JSON.stringify({
      id: "resp_test",
      status,
      model: "configured-model",
      usage: { input_tokens: 30, output_tokens: 10 },
      output: [
        {
          type: "message",
          content: [{ type: "output_text", text: JSON.stringify({ notes }) }],
        },
      ],
    }),
    { headers: { "x-request-id": "provider-123" } },
  );
function runner(fetchImpl) {
  const records = [],
    requests = [];
  return {
    records,
    requests,
    options: {
      config,
      fetchImpl: async (url, init) => {
        requests.push({ url, init });
        return fetchImpl(url, init);
      },
      log: async (r) => records.push(structuredClone(r)),
    },
  };
}

test("真实 API 请求契约：完整音乐输入、严格结构化输出和后端密钥", async () => {
  const r = runner(() => response([note()]));
  const original = input(),
    saved = structuredClone(original);
  const result = await generatePrediction(original, r.options);
  assert.deepEqual(original, saved);
  assert.equal(result.mode, "ai");
  assert.equal(result.model, config.model);
  assert.equal(result.attempt_count, 1);
  const { url, init } = r.requests[0],
    body = JSON.parse(init.body);
  assert.equal(url, "https://api.openai.com/v1/responses");
  assert.equal(init.headers.Authorization, "Bearer " + config.apiKey);
  assert.equal(body.model, config.model);
  assert.equal(body.store, false);
  assert.equal(body.text.format.strict, true);
  assert.deepEqual(body.text.format.schema, NOTE_SCHEMA);
  const sent = JSON.parse(body.input);
  for (const k of [
    "notes",
    "tempo",
    "numerator",
    "denominator",
    "bars",
    "tonic",
    "minor",
    "requirements",
  ])
    assert.deepEqual(sent[k], original[k]);
  assert.equal(sent.continuation_window.start_beat, 8);
  assert.equal(sent.continuation_window.end_beat, 16);
  const record = r.records.at(-1);
  assert.equal(record.validation.passed, true);
  assert.equal(record.attempts[0].provider_request_id, "provider-123");
  assert.deepEqual(record.result.notes, [note()]);
  assert.ok(record.duration_ms >= 0);
  assert.ok(!JSON.stringify(r.records).includes(config.apiKey));
});
test("验证失败反馈错误并最多纠错两次，第三次可成功", async () => {
  let calls = 0;
  const r = runner(() => response([note(calls++ < 2 ? { pitch: 200 } : {})]));
  const d = await generatePrediction(input(), r.options);
  assert.equal(d.attempt_count, 3);
  for (const request of r.requests.slice(1)) {
    const sent = JSON.parse(JSON.parse(request.init.body).input);
    assert.match(sent.validation_feedback.error, /音高/);
    assert.match(sent.validation_feedback.previous_output, /200/);
  }
  assert.deepEqual(
    r.records.at(-1).attempts.map((a) => a.validation.passed),
    [false, false, true],
  );
});
test("三次均验证失败后终止，无第四次调用", async () => {
  const r = runner(() => response([note({ start_beat: 0 })]));
  await assert.rejects(
    generatePrediction(input(), r.options),
    (e) => e.code === "validation_failed" && e.status === 422,
  );
  assert.equal(r.requests.length, 3);
  assert.equal(r.records.at(-1).outcome, "failed");
});
test("损坏结构化 JSON 会反馈后重试", async () => {
  let i = 0;
  const r = runner(() =>
    i++ === 0
      ? new Response(
          JSON.stringify({
            status: "completed",
            output: [
              {
                type: "message",
                content: [{ type: "output_text", text: "not JSON" }],
              },
            ],
          }),
        )
      : response([note()]),
  );
  assert.equal((await generatePrediction(input(), r.options)).attempt_count, 2);
  assert.equal(r.records.at(-1).attempts[0].validation.passed, false);
});
test("网络、超时、额度和鉴权错误显示原因，不进行音乐纠错重试", async () => {
  for (const [fetcher, reason] of [
    [
      () => {
        throw new TypeError("network");
      },
      /无法连接/,
    ],
    [
      () => {
        throw new DOMException("timeout", "TimeoutError");
      },
      /超时/,
    ],
    [
      () =>
        new Response(
          JSON.stringify({ error: { code: "insufficient_quota" } }),
          { status: 429 },
        ),
      /额度/,
    ],
    [() => new Response("{}", { status: 401 }), /密钥无效/],
    [() => new Response("{}", { status: 404 }), /模型不存在/],
  ]) {
    const r = runner(fetcher);
    await assert.rejects(generatePrediction(input(), r.options), reason);
    assert.equal(r.requests.length, 1);
    assert.equal(r.records.at(-1).validation.status, "not_run");
    assert.equal(r.records.at(-1).outcome, "failed");
  }
});
test("模型拒绝与未完成输出不能成为可接受建议", async () => {
  for (const res of [
    new Response(
      JSON.stringify({
        status: "completed",
        output: [
          { type: "message", content: [{ type: "refusal", refusal: "no" }] },
        ],
      }),
    ),
    response([note()], "incomplete"),
  ]) {
    const r = runner(() => res);
    await assert.rejects(generatePrediction(input(), r.options));
    assert.equal(r.requests.length, 1);
  }
});
test("未配置密钥时规则模式可用，AI 说明缺少变量", async () => {
  const r = runner(() => {
    throw Error("不应调用");
  });
  r.options.config = { ...config, apiKey: "" };
  const d = await generatePrediction({ ...input(), mode: "rule" }, r.options);
  assert.equal(d.mode, "rule");
  assert.equal(d.model, "rule-demo-v1");
  assert.equal(d.notes.length, 8);
  assert.equal(r.requests.length, 0);
  await assert.rejects(
    generatePrediction(input(), r.options),
    /OPENAI_API_KEY/,
  );
});
test("范围、结构、单声部重叠和导出精度均进行语义验证", () => {
  const p = validateInput(input());
  for (const notes of [
    [note({ pitch: 128 })],
    [note({ velocity: 0 })],
    [note({ duration_beats: 0 })],
    [note({ start_beat: 7 })],
    [note({ start_beat: 16 })],
    [note(), note({ pitch: 65, start_beat: 8.5 })],
    [note({ duration_beats: 0.0001 })],
    [{ ...note(), extra: true }],
    [],
  ])
    assert.throws(() => validateContinuation({ notes }, p));
  assert.throws(() =>
    validateContinuation({ notes: [note()], extra: true }, p),
  );
  assert.throws(() => validateInput({ ...input(), notes: [null] }));
  assert.throws(() =>
    validateInput({ ...input(), requirements: "x".repeat(2001) }),
  );
});
test("真实 JSONL 日志记录输入结果且位于静态目录外", async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "midi-log-"));
  try {
    const file = path.join(dir, "research", "predictions.jsonl");
    const r = runner(() => response([note()]));
    r.options.log = jsonlLogger(file);
    await generatePrediction(input(), r.options);
    const rows = (await readFile(file, "utf8"))
      .trim()
      .split("\n")
      .map(JSON.parse);
    assert.equal(rows.length, 2);
    assert.equal(rows[0].event, "started");
    assert.equal(rows[1].request_id, rows[0].request_id);
    assert.equal(rows[1].input.requirements, input().requirements);
    assert.equal(rows[1].attempts[0].validation.passed, true);
    assert.equal((await stat(file)).mode & 0o777, 0o600);
  } finally {
    await rm(dir, { recursive: true });
  }
});
test("日志无法写入时不发起计费请求", async () => {
  const r = runner(() => response([note()]));
  r.options.log = async () => {
    throw Error("permission denied");
  };
  await assert.rejects(generatePrediction(input(), r.options), /研究日志/);
  assert.equal(r.requests.length, 0);
});
test("环境变量读取与默认模型", () => {
  assert.equal(backendConfig({}).model, "gpt-4.1-mini");
  assert.equal(
    backendConfig({ OPENAI_API_KEY: "one", LLM_API_KEY: "two" }).apiKey,
    "one",
  );
  assert.equal(backendConfig({ LLM_API_KEY: "two" }).apiKey, "two");
  assert.throws(() => backendConfig({ LLM_TIMEOUT_MS: "bad" }));
});
test("HTTP 集成：响应不泄漏密钥，输入错误和跨站请求不调用模型", async () => {
  const r = runner(() => response([note()]));
  const server = createServer({
    config,
    predict: (req) => generatePrediction(req, r.options),
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const url = "http://127.0.0.1:" + server.address().port;
  try {
    const cfg = await (await fetch(url + "/api/config")).json();
    assert.deepEqual(cfg, {
      ai_configured: true,
      model: config.model,
      app_version: "0.4-music-evidence",
    });
    const res = await fetch(url + "/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input()),
    });
    assert.equal(res.status, 200);
    assert.ok(!(await res.text()).includes(config.apiKey));
    const invalid = await fetch(url + "/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    assert.equal(invalid.status, 400);
    const cross = await fetch(url + "/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Origin: "https://other-site.invalid",
      },
      body: JSON.stringify(input()),
    });
    assert.equal(cross.status, 403);
    assert.equal(r.requests.length, 1);
    const hidden = await fetch(url + "/backend/predict.js");
    assert.equal(hidden.status, 404);
    const home = await fetch(url + "/");
    assert.equal(home.status, 200);
    assert.match(await home.text(), /作曲 Agent/);
    const envFile = await fetch(url + "/.env");
    assert.equal(envFile.status, 404);
    const logs = await fetch(url + "/logs/predictions.jsonl");
    assert.equal(logs.status, 404);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});

test("公开日志目录配置会被拒绝，日志和错误中隐藏后端密钥", async () => {
  assert.throws(
    () => backendConfig({ MIDI_LOG_DIR: "public/logs" }),
    /不能位于 public/,
  );
  const r = runner(
    () =>
      new Response(
        JSON.stringify({
          error: {
            code: "invalid_api_key",
            message: "invalid key: " + config.apiKey,
          },
        }),
        { status: 401 },
      ),
  );
  await assert.rejects(
    generatePrediction(input(), r.options),
    (error) => !error.message.includes(config.apiKey),
  );
  assert.ok(!JSON.stringify(r.records).includes(config.apiKey));
});
