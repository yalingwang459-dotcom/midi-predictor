import { test } from "node:test";
import assert from "node:assert/strict";
import {
  estimateKey,
  extractMotifs,
  planHarmony,
  parseChord,
  analyzeMusic,
  metricalWeight,
} from "../public/music-analysis.js";
import { reviewMusic } from "../public/music-review.js";
import {
  compactSchema,
  decodeCompactPlan,
} from "../public/compact-arrangement.js";
import {
  emptyProject,
  applyPlan,
  exportProjectMidi,
  projectFromMidi,
} from "../public/project.js";
import {
  workflowInput,
  workflowPrompt,
  validateWorkflowPlan,
} from "../public/music-workflows.js";
import { ensembleFixture, compactFixture } from "./fixtures/ensemble.js";
const note = (pitch, start_beat, duration_beats = 1) => ({
  pitch,
  start_beat,
  duration_beats,
  velocity: 80,
});
function request(extra = {}, p = emptyProject()) {
  return {
    task: "compose",
    project: p,
    selected_track_id: p.tracks[0].id,
    bars: 4,
    scene: "story",
    style: "lyrical",
    palette: "chamber",
    seed: 71,
    ...extra,
  };
}
const melody = [
  note(60, 0),
  note(64, 1),
  note(67, 2, 2),
  note(69, 4),
  note(72, 5),
  note(76, 6, 2),
];
test("调性分析移调等变，短旋律明确保留不确定性，不伪造概率或风格", () => {
  const p = emptyProject(),
    a = estimateKey(melody, p),
    b = estimateKey(
      melody.map((n) => ({ ...n, pitch: n.pitch + 6 })),
      p,
    );
  assert.equal(b.chosen.tonic, (a.chosen.tonic + 6) % 12);
  assert.equal(b.chosen.minor, a.chosen.minor);
  assert.equal(estimateKey([note(60, 0)], p).ambiguous, true);
  assert.ok(a.candidates.every((c) => !Object.hasOwn(c, "probability")));
  const explicit = estimateKey(melody, p, [7, true]);
  assert.equal(explicit.source, "user");
  assert.equal(explicit.chosen.name, "G小调");
  assert.equal(metricalWeight(0, { numerator: 6, denominator: 8 }), 1.6);
  assert.ok(
    metricalWeight(1.5, { numerator: 6, denominator: 8 }) >
      metricalWeight(0.5, { numerator: 6, denominator: 8 }),
  );
});
test("和声候选确实随旋律证据变化，不按固定 C G Am F 进行；用户和弦优先", () => {
  const p = emptyProject(),
    key = estimateKey(melody, p, [0, false]),
    window = { start_beat: 0, end_beat: 4 };
  const c = planHarmony(melody.slice(0, 3), p, window, key),
    am = planHarmony(
      [note(69, 0), note(72, 1), note(76, 2, 2)],
      p,
      window,
      key,
    );
  assert.equal(c[0].chord.label, "C");
  assert.equal(am[0].chord.label, "Am");
  const explicit = planHarmony(
    melody,
    p,
    { start_beat: 0, end_beat: 8 },
    key,
    "F | G7",
  );
  assert.deepEqual(
    explicit.map((h) => h.chord.label),
    ["F", "G7"],
  );
  assert.ok(explicit.every((h) => h.source === "user"));
  assert.equal(parseChord("C/G").bass_pc, 7);
  assert.equal(parseChord("C/G").label, "C/G");
  assert.deepEqual(parseChord("Bm7b5").pitch_classes, [11, 2, 5, 9]);
  assert.throws(() => parseChord("invalid"));
});
test("音程动机检测支持移调重复，后续无观察到的和声标为假设", () => {
  const theme = [note(60, 0), note(62, 1), note(64, 2), note(67, 3)],
    repeat = theme.map((n) => ({
      ...n,
      pitch: n.pitch + 5,
      start_beat: n.start_beat + 4,
    }));
  assert.ok(extractMotifs([...theme, ...repeat]).repeated.length > 0);
  const p = emptyProject();
  p.tracks[0].notes = [...theme, ...repeat];
  const input = workflowInput(request({ task: "ensemble", bars: 4 }, p));
  assert.ok(
    input.analysis.harmony
      .slice(2)
      .every((h) => h.source === "reference_phrase_hypothesis" && h.ambiguous),
  );
  assert.ok(input.analysis.rhythm_cells[0].bars.length >= 2);
  assert.match(workflowPrompt(input), /musical_evidence/);
  assert.match(workflowPrompt(input), /voice_plan/);
  assert.match(workflowPrompt(input), /NEVER add notes just/);
});
test("没有旋律时使用工程调性起点而不是声称识别成功；分析不改原工程", () => {
  const p = emptyProject();
  p.tonic = 3;
  p.minor = true;
  const saved = structuredClone(p),
    input = workflowInput(request({}, p));
  assert.equal(input.analysis.note_count, 0);
  assert.equal(input.analysis.key.source, "project_starting_point");
  assert.equal(input.analysis.key.ambiguous, true);
  assert.ok(
    input.analysis.harmony.every((h) => h.source === "no_melody_evidence"),
  );
  assert.deepEqual(p, saved);
  assert.throws(() => workflowInput(request({ seed: -1 })), /种子/);
});
test("声部规划根据场景和乐器改变长音/分解织体与留白，不生成规则替代音符", () => {
  const quiet = workflowInput(request({ scene: "study", palette: "chamber" })),
    busy = workflowInput(request({ scene: "game", palette: "acoustic" }));
  assert.match(
    quiet.voice_plan.find((v) => v.role === "accompaniment").texture,
    /长和弦/,
  );
  assert.match(
    busy.voice_plan.find((v) => v.role === "accompaniment").texture,
    /分解/,
  );
  assert.equal(
    quiet.voice_plan.find((v) => v.role === "drums").onset_range_per_bar[0],
    0,
  );
  assert.ok(
    busy.voice_plan.find((v) => v.role === "drums").onset_range_per_bar[0] > 0,
  );
  assert.ok(quiet.voice_plan.every((v) => !Object.hasOwn(v, "notes")));
});
test("长和弦与低音跨小节、稀疏副旋律休止均可通过；仍拒绝漏声部", () => {
  const input = workflowInput(
      request({ style: "ambient", scene: "study", want_counter: true }),
    ),
    plan = ensembleFixture(input);
  plan.operations.find((o) => o.role === "accompaniment").notes = [
    48, 52, 55,
  ].map((p) => note(p, 0, 16));
  plan.operations.find((o) => o.role === "bass").notes = [note(36, 0, 16)];
  plan.operations.find((o) => o.role === "counter").notes = [note(76, 12, 1)];
  plan.operations.find((o) => o.role === "drums").notes = [note(42, 0, 0.25)];
  validateWorkflowPlan(plan, input);
  const midi = exportProjectMidi(applyPlan(input.project, plan));
  assert.equal(projectFromMidi(midi).tracks.length, 5);
  assert.throws(
    () =>
      validateWorkflowPlan(
        { ...plan, operations: plan.operations.slice(1) },
        input,
      ),
    /全部|所有|声部/,
  );
});
test("紧凑模型输出转换只补入可信轨道元数据和起点，不捏造或重写音符", () => {
  const initial = workflowInput(request()),
    p = applyPlan(initial.project, ensembleFixture(initial)),
    input = workflowInput(request({ task: "continue_all", bars: 2 }, p));
  const original = ensembleFixture(input),
    packed = compactFixture(input, original),
    decoded = decodeCompactPlan(packed, input);
  assert.deepEqual(
    decoded.operations.map((o) => o.notes),
    original.operations.map((o) => o.notes),
  );
  validateWorkflowPlan(decoded, input);
  assert.ok(
    JSON.stringify(packed).length < JSON.stringify(original).length * 0.65,
  );
  assert.equal(compactSchema(input).properties.parts.minItems, 4);
  const duplicate = structuredClone(packed);
  duplicate.parts[1].part_id = duplicate.parts[0].part_id;
  assert.throws(() => decodeCompactPlan(duplicate, input), /重复/);
  const nan = structuredClone(packed);
  nan.parts[0].notes[0].p = "60";
  assert.throws(() => decodeCompactPlan(nan, input), /数值/);
});
test("音乐关系报告暴露主题脱节与持续冲突，不标注风格识别成功或审美分数", () => {
  const p = emptyProject();
  p.tracks[0].notes = melody;
  const input = workflowInput(request({ task: "ensemble" }, p)),
    plan = ensembleFixture(input);
  const review = reviewMusic(plan, input);
  assert.equal(review.target.recognized_style, null);
  assert.ok(!Object.hasOwn(review, "score"));
  const badInput = workflowInput(request()),
    bad = ensembleFixture(badInput);
  bad.operations.find((o) => o.role === "melody").notes = [note(64, 0, 16)];
  bad.operations.find((o) => o.role === "accompaniment").notes = [
    63, 65, 77,
  ].map((p) => note(p, 0, 16));
  const r = reviewMusic(bad, badInput);
  assert.ok(r.blocking_errors.some((e) => e.includes("冲突")));
  assert.ok(r.metrics.sustained_close_clash_ratio > 0.65);
  assert.throws(() => validateWorkflowPlan(bad, badInput), /冲突/);
});

test("和声推断也参考已知伴奏；用户和弦条件仍最高优先级", () => {
  const p = emptyProject(),
    key = estimateKey(melody, p, [0, false]);
  const lead = [note(64, 0, 4)],
    support = [48, 52, 57].map((p) => note(p, 0, 4));
  const inferred = planHarmony(
    lead,
    p,
    { start_beat: 0, end_beat: 4 },
    key,
    "",
    "lyrical",
    support,
  );
  assert.equal(inferred[0].source, "known_parts_and_melody");
  assert.equal(inferred[0].chord.label, "Am");
  const forced = planHarmony(
    lead,
    p,
    { start_beat: 0, end_beat: 4 },
    key,
    "F",
    "lyrical",
    support,
  );
  assert.equal(forced[0].chord.label, "F");
});

test("真实本地 HTTP 接口把模拟模型紧凑输出还原为多轨计划，并返回分析与检查而不泄漏远程密钥", async () => {
  const { mkdtemp, rm } = await import("node:fs/promises"),
    os = await import("node:os"),
    path = await import("node:path");
  const { createServer } = await import("../server.js"),
    { LocalNextEngine, localConfig } = await import("../backend/local-next.js");
  const dir = await mkdtemp(path.join(os.tmpdir(), "music-pipeline-")),
    req = request({ seed: 123 }),
    input = workflowInput(req);
  let modelCalled = false;
  const engine = new LocalNextEngine({
    config: localConfig({}),
    logFile: path.join(dir, "test.jsonl"),
    request: async (url, { body }) => {
      modelCalled = true;
      assert.equal(body.options.seed, 123);
      assert.ok(body.format.properties.parts);
      assert.match(body.prompt, /musical_evidence/);
      return {
        response: JSON.stringify(compactFixture(input)),
        eval_count: 99,
      };
    },
  });
  const server = createServer({
    config: { apiKey: "PRIVATE_TEST_CREDENTIAL", model: "unused" },
    localEngine: engine,
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  try {
    const res = await fetch(
      `http://127.0.0.1:${server.address().port}/api/local/arrange`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(req),
      },
    );
    const text = await res.text();
    assert.equal(res.status, 200, text);
    assert.ok(!text.includes("PRIVATE_TEST_CREDENTIAL"));
    const data = JSON.parse(text);
    assert.equal(modelCalled, true);
    assert.equal(data.plan.operations.length, 4);
    assert.equal(data.seed, 123);
    assert.equal(data.review.target.recognized_style, null);
    assert.equal(data.attempts[0].runtime.eval_count, 99);
    assert.equal(data.output_format, "compact-relative-beats-v1");
    validateWorkflowPlan(data.plan, input);
  } finally {
    await new Promise((r) => server.close(r));
    await rm(dir, { recursive: true, force: true });
  }
});

test('report exposes mechanical repetition without rejecting intentional ostinatos', () => {
  const input = workflowInput(request());
  const plan = ensembleFixture(input);
  const report = reviewMusic(plan, input);
  assert.ok(report.issues.some(x => x.code === 'flat_dynamics'));
  assert.ok(report.issues.some(x => x.code === 'uniform_rhythm'));
  assert.ok(report.issues.some(x => x.code === 'unchanged_accompaniment'));
  assert.deepEqual(report.blocking_errors, []);
  const harmony = plan.operations.find(o => o.role === 'accompaniment');
  harmony.notes.forEach(n => { n.pitch += Math.floor(n.start_beat / 4) * 2; });
  const changed = reviewMusic(plan, input);
  assert.ok(!changed.issues.some(x => x.code === 'unchanged_accompaniment'));
});
