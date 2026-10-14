import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm, readFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import http from "node:http";
import {
  LocalNextEngine,
  localConfig,
  localJson,
} from "../backend/local-next.js";
import { example } from "../public/core.js";
import {
  nextInput,
  decodeCandidates,
  appendCandidate,
  promptForNext,
} from "../public/next-note.js";
import { createServer } from "../server.js";
const config = {
  url: "http://127.0.0.1:11434",
  model: "test-local",
  timeout: 1000,
  cacheSize: 8,
  ttl: 60000,
};
const input = () =>
  nextInput({
    notes: example(),
    tempo: 80,
    numerator: 4,
    denominator: 4,
    tonic: null,
    chords: "",
  });
const generated = () => ({
  response: JSON.stringify({
    events: [
      { pitch: 64, gap_ticks: 0, duration_ticks: 480, velocity: 85 },
      { pitch: 67, gap_ticks: 240, duration_ticks: 960, velocity: 90 },
    ],
  }),
  prompt_eval_duration: 1000000,
  eval_duration: 2000000,
  load_duration: 3000000,
  eval_count: 20,
  prompt_eval_count: 100,
});
async function fixture(fn, request = async () => generated(), extra = {}) {
  const dir = await mkdtemp(path.join(os.tmpdir(), "local-note-"));
  const engine = new LocalNextEngine({
    config: { ...config, ...extra },
    request,
    logFile: path.join(dir, "notes.jsonl"),
  });
  try {
    await fn(engine, dir);
  } finally {
    await engine.idle();
    await rm(dir, { recursive: true });
  }
}
test("无提示词和和弦也能构造下一事件请求；候选不改变原旋律", () => {
  const i = input(),
    saved = structuredClone(i);
  assert.ok(promptForNext(i).includes('"chords":null'));
  const candidates = decodeCandidates(JSON.parse(generated().response), i);
  assert.equal(candidates.length, 2);
  assert.equal(candidates[0].start_beat, 7.75);
  assert.deepEqual(i, saved);
  for (const result of [
    { events: [] },
    {
      events: [{ pitch: 128, gap_ticks: 0, duration_ticks: 480, velocity: 80 }],
    },
    {
      events: [{ pitch: 60, gap_ticks: -1, duration_ticks: 480, velocity: 80 }],
    },
  ])
    assert.throws(() => decodeCandidates(result, i));
});
test("Ollama 仅本地地址，禁用思考、紧凑上下文、有限输出且不发送密钥", async () => {
  assert.throws(() => localConfig({ OLLAMA_URL: "https://api.openai.com" }));
  assert.throws(() =>
    localConfig({ OLLAMA_URL: "http://user:secret@localhost:11434" }),
  );
  assert.throws(() =>
    localConfig({ OLLAMA_URL: "http://localhost:11434/?key=secret" }),
  );
  await fixture(
    async (engine) => {
      const result = await engine.predict(input(), { prefetch: false });
      assert.equal(result.cache_hit, false);
      assert.equal(result.runtime.decode_ms, 2);
    },
    async (url, { body }) => {
      assert.equal(url, config.url + "/api/generate");
      assert.equal(body.think, false);
      assert.equal(body.stream, false);
      assert.equal(body.keep_alive, "10m");
      assert.equal(body.options.num_predict, 192);
      assert.ok(!Object.hasOwn(body, "Authorization"));
      return generated();
    },
  );
});
test("候选命中、并发去重、前缀修改失效及有界缓存", async () => {
  let calls = 0;
  await fixture(
    async (engine) => {
      const [a, b] = await Promise.all([
        engine.predict(input(), { prefetch: false }),
        engine.predict(input(), { prefetch: false }),
      ]);
      assert.equal(calls, 1);
      assert.deepEqual(a.candidates, b.candidates);
      assert.equal(
        (await engine.predict(input(), { prefetch: false })).cache_hit,
        true,
      );
      const edit = input();
      edit.notes[2].pitch = 65;
      assert.equal(
        (await engine.predict(edit, { prefetch: false })).cache_hit,
        false,
      );
      assert.equal(calls, 2);
      assert.ok(engine.cache.size <= 1);
    },
    async () => {
      calls++;
      await new Promise((r) => setTimeout(r, 5));
      return generated();
    },
    { cacheSize: 1 },
  );
});
test("候选树只展开一层；接受分支后可命中预取缓存", async () => {
  let calls = 0;
  await fixture(
    async (engine) => {
      const i = input(),
        r = await engine.predict(i);
      await engine.idle();
      assert.equal(calls, 3);
      const next = await engine.predict(appendCandidate(i, r.candidates[0]), {
        prefetch: false,
      });
      assert.equal(next.cache_hit, true);
      assert.equal(calls, 3);
    },
    async () => {
      calls++;
      return generated();
    },
  );
});
test("日志区分模型推理、缓存命中、非法结果与失败，不伪造概率", async () => {
  await fixture(async (engine, dir) => {
    await engine.predict(input(), { prefetch: false });
    await engine.predict(input(), { prefetch: false });
    const rows = (await readFile(path.join(dir, "notes.jsonl"), "utf8"))
      .trim()
      .split("\n")
      .map(JSON.parse);
    assert.deepEqual(
      rows.map((r) => r.event),
      ["inference", "served", "served"],
    );
    assert.equal(rows.at(-1).result.cache_hit, true);
    assert.ok(!Object.hasOwn(rows.at(-1).result.candidates[0], "probability"));
  });
  await fixture(
    async (engine) => {
      await assert.rejects(
        engine.predict(input(), { prefetch: false }),
        (e) => e.code === "local_validation_failed",
      );
      assert.equal(engine.cache.size, 0);
    },
    async () => ({ response: "invalid" }),
  );
});
test("本地 HTTP 请求不读取外部认证或代理，API 贯通验证范围与候选", async () => {
  const stub = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    assert.equal(req.headers.authorization, undefined);
    const b = JSON.parse(Buffer.concat(chunks));
    assert.equal(b.model, "test-local");
    res.end(JSON.stringify(generated()));
  });
  await new Promise((r) => stub.listen(0, "127.0.0.1", r));
  const url = "http://127.0.0.1:" + stub.address().port;
  try {
    const response = await localJson(url + "/api/generate", {
      body: { model: "test-local" },
      timeout: 1000,
    });
    assert.equal(response.eval_count, 20);
  } finally {
    await new Promise((r) => stub.close(r));
  }
  await fixture(async (engine) => {
    const server = createServer({ localEngine: engine });
    await new Promise((r) => server.listen(0, "127.0.0.1", r));
    const url = "http://127.0.0.1:" + server.address().port;
    try {
      const bad = await fetch(url + "/api/local/next", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      assert.equal(bad.status, 400);
      const good = await fetch(url + "/api/local/next", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...input(), prefetch: false }),
      });
      assert.equal(good.status, 200);
      assert.equal((await good.json()).candidates.length, 2);
    } finally {
      await new Promise((r) => server.close(r));
    }
  });
});
test("交互请求优先于后台预取，并取消正在运行的无关预取", async () => {
  let calls = 0,
    aborted = false;
  await fixture(
    async (engine) => {
      const i = input();
      const result = await engine.predict(i);
      await new Promise((r) => setTimeout(r, 5));
      const modified = input();
      modified.notes[0].pitch = 61;
      const fg = await engine.predict(modified, { prefetch: false });
      assert.equal(fg.candidates.length, 2);
      assert.equal(aborted, true);
    },
    async (url, { signal }) => {
      calls++;
      if (calls === 2)
        return new Promise((resolve, reject) => {
          const timer = setTimeout(() => resolve(generated()), 200);
          signal.addEventListener(
            "abort",
            () => {
              aborted = true;
              clearTimeout(timer);
              reject(new DOMException("cancelled", "AbortError"));
            },
            { once: true },
          );
        });
      return generated();
    },
  );
});
