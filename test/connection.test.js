import { test } from "node:test";
import assert from "node:assert/strict";
import { connectionFailure, keyProblem } from "../backend/connection.js";
import { diagnose } from "../scripts/doctor.js";
import { generatePrediction } from "../backend/predict.js";
import { example } from "../public/core.js";
test("诊断区分代理、DNS、TLS 与超时，且不返回原始错误里的密钥", () => {
  for (const code of [
    "ECONNREFUSED",
    "ECONNRESET",
    "ENOTFOUND",
    "UND_ERR_CONNECT_TIMEOUT",
    "CERT_HAS_EXPIRED",
  ]) {
    const e = new TypeError("secret-key", {
      cause: Object.assign(new Error("secret-key"), { code }),
    });
    const d = connectionFailure(e);
    assert.equal(d.code, code);
    assert.ok(!d.message.includes("secret-key"));
  }
  assert.equal(
    connectionFailure(new DOMException("timeout", "TimeoutError")).code,
    "REQUEST_TIMEOUT",
  );
});
test("密钥字符格式错误在网络请求前被识别", async () => {
  assert.ok(keyProblem("这里填写密钥"));
  assert.ok(keyProblem("abc\ndef"));
  assert.equal(keyProblem(" test-key "), null);
  let called = false;
  await assert.rejects(
    generatePrediction(
      {
        notes: example(),
        mode: "ai",
        tempo: 80,
        numerator: 4,
        denominator: 4,
        tonic: 0,
        minor: false,
        bars: 2,
        requirements: "",
      },
      {
        config: { apiKey: "这里填写密钥", model: "test", timeout: 1000 },
        log: async () => {},
        fetchImpl: async () => {
          called = true;
        },
      },
    ),
    (e) => e.code === "invalid_api_key_format",
  );
  assert.equal(called, false);
});
test("doctor 只调用模型列表，不生成音乐或显示密钥", async () => {
  const output = [],
    key = "test-only-backend-key";
  const exit = await diagnose({
    env: {
      OPENAI_API_KEY: key,
      OPENAI_MODEL: "model",
      HTTPS_PROXY: "http://127.0.0.1:7890",
    },
    output: (s) => output.push(s),
    fetchImpl: async (url, init) => {
      assert.equal(url, "https://api.openai.com/v1/models");
      assert.equal(init.headers.Authorization, "Bearer " + key);
      return new Response(JSON.stringify({ data: [{ id: "model" }] }));
    },
  });
  assert.equal(exit, 0);
  assert.ok(output.join("\n").includes("认证连接正常"));
  assert.ok(!output.join("\n").includes(key));
});
test("doctor 报告认证失败和底层连接错误", async () => {
  for (const [fetchImpl, match] of [
    [async () => new Response("{}", { status: 401 }), /密钥无效/],
    [
      async () => {
        throw new TypeError("fetch failed", {
          cause: Object.assign(new Error("secret"), { code: "ECONNREFUSED" }),
        });
      },
      /代理端口拒绝连接/,
    ],
  ]) {
    const output = [];
    assert.equal(
      await diagnose({
        env: { OPENAI_API_KEY: "fake-key" },
        fetchImpl,
        output: (s) => output.push(s),
      }),
      1,
    );
    assert.match(output.join("\n"), match);
  }
});
