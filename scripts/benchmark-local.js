import { mkdir, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { LocalNextEngine, localConfig } from "../backend/local-next.js";
import { example } from "../public/core.js";
import { appendCandidate, nextInput } from "../public/next-note.js";
const args = process.argv.slice(2),
  mock = args.includes("--mock");
const idx = args.indexOf("--runs");
const runs = idx < 0 ? 10 : Number(args[idx + 1]);
if (!Number.isInteger(runs) || runs < 3 || runs > 100)
  throw Error("--runs 须为 3–100");
const base = nextInput({
    notes: example(),
    tempo: 80,
    numerator: 4,
    denominator: 4,
    tonic: null,
    minor: false,
    chords: "",
  }),
  config = localConfig();
const request = mock
  ? async () => ({
      response: JSON.stringify({
        events: [
          { pitch: 64, gap_ticks: 0, duration_ticks: 480, velocity: 90 },
          { pitch: 67, gap_ticks: 0, duration_ticks: 960, velocity: 85 },
        ],
      }),
      load_duration: 0,
      prompt_eval_duration: 1e6,
      eval_duration: 1e6,
      prompt_eval_count: 100,
      eval_count: 30,
    })
  : undefined;
const dir = path.resolve(
  "logs/local-bench-" + new Date().toISOString().replace(/[:.]/g, "-"),
);
await mkdir(dir, { recursive: true });
const engine = new LocalNextEngine({
  config,
  ...(request ? { request } : {}),
  logFile: path.join(dir, "requests.jsonl"),
});
if (!mock) {
  const status = await engine.status();
  if (!status.available || !status.model_ready) {
    console.error(status.error || "请先运行 ollama pull " + config.model);
    process.exit(1);
  }
}
const rows = [];
async function measure(kind, input, prefetch = false) {
  const start = performance.now();
  try {
    const result = await engine.predict(input, { prefetch });
    rows.push({
      kind,
      ok: true,
      latency_ms: performance.now() - start,
      cache_hit: result.cache_hit,
      runtime: result.runtime,
      model_inference_ms: result.inference_ms,
      input,
      candidates: result.candidates,
    });
    return result;
  } catch (e) {
    rows.push({
      kind,
      ok: false,
      error: e.message,
      latency_ms: performance.now() - start,
      input,
    });
    return null;
  }
}
const first = await measure("first_request", base, true);
await engine.idle();
if (first) {
  await measure(
    "prefetched_branch",
    appendCandidate(base, first.candidates[0]),
  );
  const hitInput = appendCandidate(base, first.candidates[0]);
  for (let i = 0; i < runs; i++) await measure("cache_hit", hitInput);
}
for (let i = 0; i < runs; i++) {
  const modified = {
    ...base,
    notes: base.notes.map((n, j) =>
      j === base.notes.length - 1
        ? { ...n, pitch: 48 + (i % 64), velocity: 75 + Math.floor(i / 64) }
        : n,
    ),
  };
  await measure("unseen_append", {
    ...modified,
    notes: [
      ...modified.notes,
      { pitch: 75, start_beat: 8, duration_beats: 0.5, velocity: 80 },
    ],
  });
  await measure("middle_edit", {
    ...base,
    notes: base.notes.map((n, j) =>
      j === 2
        ? { ...n, pitch: 40 + (i % 64), velocity: 80 + Math.floor(i / 64) }
        : n,
    ),
  });
}
const percentile = (xs, q) =>
  xs.length
    ? [...xs].sort((a, b) => a - b)[Math.ceil(q * xs.length) - 1]
    : null;
const summary = {
  mock,
  hardware: {
    platform: os.platform(),
    architecture: os.arch(),
    cpu: os.cpus()[0]?.model,
    memory_gb: os.totalmem() / 1024 ** 3,
  },
  model: config.model,
  runs,
  measure: "Node调用到有效候选；不含浏览器网络及绘制",
  quality: "未做音乐专用训练；没有真实概率、预测准确率或试听质量结论",
  groups: {},
  stats: engine.stats,
};
for (const kind of new Set(rows.map((r) => r.kind))) {
  const group = rows.filter((r) => r.kind === kind),
    valid = group.filter((r) => r.ok);
  summary.groups[kind] = {
    count: group.length,
    passed: valid.length,
    failed: group.length - valid.length,
    p50_ms: percentile(
      valid.map((r) => r.latency_ms),
      0.5,
    ),
    p95_ms: percentile(
      valid.map((r) => r.latency_ms),
      0.95,
    ),
    hit_rate: valid.length
      ? valid.filter((r) => r.cache_hit).length / valid.length
      : null,
  };
}
await writeFile(
  path.join(dir, "report.json"),
  JSON.stringify({ summary, rows }, null, 2),
);
console.log(JSON.stringify(summary, null, 2));
console.log("结果：" + path.join(dir, "report.json"));
if (mock) console.log("这是模拟响应测试，不能当作 M4 模型性能。");
if (rows.some((r) => !r.ok)) process.exitCode = 1;
