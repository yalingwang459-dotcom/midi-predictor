import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { createHash } from "node:crypto";
import os from "node:os";
import path from "node:path";
import {
  workflowInput,
  workflowPrompt,
  validateWorkflowPlan,
} from "../public/music-workflows.js";
import {
  emptyProject,
  applyPlan,
  exportProjectMidi,
  projectFromMidi,
  instruments,
  newTrack,
} from "../public/project.js";
import { example } from "../public/core.js";
import { SCENES } from "../public/composition-presets.js";
import { LocalNextEngine, localConfig } from "../backend/local-next.js";
import { ensembleFixture, compactFixture } from "./fixtures/ensemble.js";
const request = (task = "compose", project = emptyProject(), extra = {}) => ({
  task,
  project,
  selected_track_id: project.tracks[0].id,
  bars: 8,
  scene: "story",
  style: "cinematic",
  palette: "chamber",
  ...extra,
});
test("八小节完整多声部、真实GM乐器映射及 MIDI 导出再导入一致", () => {
  const input = workflowInput(request()),
    plan = ensembleFixture(input);
  validateWorkflowPlan(plan, input);
  const p = applyPlan(input.project, plan);
  assert.equal(p.tracks.length, 4);
  assert.equal(p.bars, 8);
  assert.equal(p.tracks[0].instrument, "flute");
  assert.equal(new Set(p.tracks.map((t) => t.instrument)).size, 4);
  const imported = projectFromMidi(exportProjectMidi(p));
  for (let i = 0; i < p.tracks.length; i++) {
    assert.equal(imported.tracks[i].instrument, p.tracks[i].instrument);
    assert.deepEqual(imported.tracks[i].notes, p.tracks[i].notes);
  }
  for (const [id] of Object.entries(instruments).filter(
    ([id]) => id !== "drums",
  )) {
    const p = emptyProject();
    p.tracks[0].instrument = id;
    p.tracks[0].notes = example();
    assert.equal(
      projectFromMidi(exportProjectMidi(p)).tracks[0].instrument,
      id,
    );
  }
});
test("保留已有旋律完整编配，同时扩展主旋律到八小节；副旋律独立", () => {
  const p = emptyProject();
  p.tracks[0].notes = example();
  const saved = structuredClone(p);
  const input = workflowInput(
      request("ensemble", p, { want_counter: true, palette: "electronic" }),
    ),
    plan = ensembleFixture(input);
  validateWorkflowPlan(plan, input);
  const result = applyPlan(p, plan);
  assert.deepEqual(
    result.tracks[0].notes.slice(0, p.tracks[0].notes.length),
    p.tracks[0].notes,
  );
  assert.deepEqual(p, saved);
  assert.equal(result.tracks.length, 5);
  assert.ok(result.tracks.some((t) => t.instrument === "pad"));
  const counter = plan.operations.find((o) => o.role === "counter");
  counter.notes = plan.operations
    .find((o) => o.role === "melody")
    .notes.map((n) => ({ ...n }));
  assert.throws(() => validateWorkflowPlan(plan, input), /覆盖每个小节|复制/);
});
test("同步续写所有已有有音符轨道，共用时间窗口且不覆盖原曲", () => {
  const initial = workflowInput(request()),
    p = applyPlan(initial.project, ensembleFixture(initial));
  const input = workflowInput(request("continue_all", p, { bars: 2 }));
  assert.deepEqual(input.window, { start_beat: 32, end_beat: 40 });
  assert.equal(input.requirements.length, 4);
  const plan = ensembleFixture(input);
  validateWorkflowPlan(plan, input);
  const result = applyPlan(p, plan);
  for (let i = 0; i < p.tracks.length; i++)
    assert.deepEqual(
      result.tracks[i].notes.slice(0, p.tracks[i].notes.length),
      p.tracks[i].notes,
    );
  assert.equal(result.bars, 10);
});
test("拒绝缺声部、一个音、漏小节、改变其他轨道、过高低音、非网格时间", () => {
  const input = workflowInput(request()),
    valid = ensembleFixture(input);
  const checks = [
    (p) => p.operations.pop(),
    (p) => p.operations[1].notes.splice(1),
    (p) => p.operations[1].notes.splice(3),
    (p) => (p.operations[1].target_track_id = "wrong"),
    (p) => (p.operations.find((o) => o.role === "bass").notes[0].pitch = 80),
    (p) => (p.operations[0].notes[0].duration_beats = 0.09),
  ];
  for (const edit of checks) {
    const plan = structuredClone(valid);
    edit(plan);
    assert.throws(() => validateWorkflowPlan(plan, input));
  }
  const p = emptyProject();
  p.tracks[0].notes = example();
  assert.throws(() => workflowInput(request("compose", p)), /空白/);
  assert.throws(() => workflowInput(request("continue_all", p)), /同步续写/);
});
test("五种场景和七种风格是独立条件，发送不同创作约束而不是固定音符库", () => {
  const prompts = Object.keys(SCENES).map((scene) =>
    workflowPrompt(
      workflowInput(request("compose", emptyProject(), { scene })),
    ),
  );
  assert.equal(new Set(prompts).size, 5);
  assert.ok(prompts.every((s) => s.includes("operation_specs")));
  const jazz = workflowPrompt(
    workflowInput(request("compose", emptyProject(), { style: "jazz" })),
  );
  assert.match(jazz, /syncopation|chromatic/);
  assert.throws(
    () =>
      workflowInput(request("compose", emptyProject(), { scene: "unknown" })),
    /场景/,
  );
});
test("编曲使用独立模型，验证失败反馈并最多纠正两次；失败日志保留输入和无效结果", async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "ensemble-test-"));
  const req = request(),
    input = workflowInput(req),
    good = ensembleFixture(input);
  let calls = 0;
  const config = { ...localConfig({}), url: "http://localhost:11434" };
  const engine = new LocalNextEngine({
    config,
    logFile: path.join(dir, "local-next.jsonl"),
    request: async (url, { body }) => {
      calls++;
      assert.equal(body.model, "qwen3:4b");
      assert.equal(body.options.num_predict, 16384);
      if (calls > 1) assert.match(body.prompt, /Validation feedback/);
      return {
        response: JSON.stringify(
          calls < 3
            ? { summary: "不完整", parts: [] }
            : compactFixture(input, good),
        ),
      };
    },
  });
  try {
    const result = await engine.arrange(req);
    assert.equal(calls, 3);
    assert.equal(result.attempts.length, 3);
    assert.equal(result.attempts[2].passed, true);
    calls = 0;
    engine.request = async () => {
      calls++;
      return { response: '{"summary":"不完整","operations":[]}' };
    };
    await assert.rejects(() => engine.arrange(req), /纠正重试两次/);
    assert.equal(calls, 3);
    const log = await readFile(path.join(dir, "local-next.jsonl"), "utf8");
    assert.match(log, /arrangement_validation_failed/);
    assert.match(log, /operation|requirements/);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
test("内置八种采样音源文件完整、来源固定且校验和匹配", async () => {
  const root = new URL("../public/soundfonts/", import.meta.url),
    manifest = JSON.parse(
      await readFile(new URL("manifest.json", root), "utf8"),
    );
  assert.equal(Object.keys(manifest.instruments).length, 8);
  for (const [id, entry] of Object.entries(manifest.instruments)) {
    const data = await readFile(new URL(id + ".json", root));
    assert.equal(
      createHash("sha256").update(data).digest("hex"),
      entry.output_sha256,
    );
    const samples = JSON.parse(data);
    assert.equal(Object.keys(samples).length, 25);
    assert.ok(
      Object.values(samples).every((v) =>
        v.startsWith("data:audio/mp3;base64,"),
      ),
    );
  }
});

test("Ollama 下载遵循官方 model 字段，重复点击共用任务；状态分别识别两个模型", async () => {
  let calls = 0,
    release;
  const engine = new LocalNextEngine({
    config: localConfig({}),
    request: async (url, options) => {
      if (url.endsWith("/api/tags"))
        return { models: [{ name: "qwen3:0.6b" }] };
      calls++;
      assert.ok(url.endsWith("/api/pull"));
      assert.deepEqual(options.body, { model: "qwen3:4b", stream: false });
      assert.ok(!Object.hasOwn(options.body, "insecure"));
      await new Promise((r) => (release = r));
      return { status: "success" };
    },
  });
  const a = engine.installArranger(),
    b = engine.installArranger();
  assert.equal(calls, 1);
  const state = await engine.status();
  assert.equal(state.model_ready, true);
  assert.equal(state.arrangement_ready, false);
  assert.equal(state.installing, true);
  release();
  assert.equal((await a).installed, true);
  assert.equal((await b).model, "qwen3:4b");
  assert.equal((await engine.status()).installing, false);
});

test("取消本地编曲会终止正在进行的模型请求并释放队列", async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "ensemble-cancel-"));
  let started;
  const ready = new Promise((resolve) => (started = resolve)),
    controller = new AbortController();
  const engine = new LocalNextEngine({
    config: localConfig({}),
    logFile: path.join(dir, "cancel.jsonl"),
    request: async (url, { signal }) => {
      started();
      return new Promise((resolve, reject) =>
        signal.addEventListener(
          "abort",
          () => reject(new DOMException("已取消", "AbortError")),
          { once: true },
        ),
      );
    },
  });
  try {
    const task = engine.arrange(request(), { signal: controller.signal });
    const rejected = assert.rejects(task, /取消/);
    await ready;
    controller.abort();
    await rejected;
    await engine.idle();
    assert.equal(engine.running, false);
    assert.equal(engine.foreground.length, 0);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
