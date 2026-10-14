import { test } from "node:test";
import assert from "node:assert/strict";
import {
  emptyProject,
  newTrack,
  validateProject,
  demoPlan,
  agentInput,
  validatePlan,
  applyPlan,
  exportProjectMidi,
  projectFromMidi,
  audibleTracks,
} from "../public/project.js";
import { generatePrediction } from "../backend/predict.js";
import { example } from "../public/core.js";
const req = (project = emptyProject(), task = "compose") => ({
  project,
  task,
  selected_track_id: project.tracks[0].id,
  bars: 4,
  requirements: "温柔音乐，加伴奏、贝斯与鼓",
  mode: "rule",
  kind: "daw",
});
test("空白作曲创建多个声部；建议接受前保留空白工程", () => {
  const request = agentInput(req()),
    original = structuredClone(request.project),
    plan = demoPlan(request);
  assert.deepEqual(request.project, original);
  assert.ok(plan.operations.length >= 3);
  const next = applyPlan(request.project, plan);
  assert.equal(original.tracks[0].notes.length, 0);
  assert.equal(next.tracks.length, 4);
  assert.ok(next.tracks.every((t) => t.notes.length > 0));
});
test("为已有旋律配伴奏，主旋律原样保留", () => {
  const p = emptyProject();
  p.tracks[0].notes = example();
  const input = agentInput(req(p, "accompany"));
  const next = applyPlan(p, demoPlan(input));
  assert.deepEqual(next.tracks[0].notes, p.tracks[0].notes);
  assert.ok(next.tracks.some((t) => t.role === "accompaniment"));
  assert.ok(next.tracks.some((t) => t.role === "bass"));
});
test("续写追加选中声部；其他声部不变；非编辑任务不能替换已有音符", () => {
  const p = emptyProject();
  p.tracks[0].notes = example();
  p.tracks.push(newTrack("弦乐", "strings", "accompaniment"));
  const input = agentInput(req(p, "continue"));
  const plan = demoPlan(input);
  assert.equal(plan.operations[0].action, "append");
  assert.ok(plan.operations[0].notes[0].start_beat >= 8);
  assert.deepEqual(applyPlan(p, plan).tracks[1], p.tracks[1]);
  assert.throws(
    () =>
      validatePlan(
        { ...plan, operations: [{ ...plan.operations[0], action: "replace" }] },
        input,
      ),
    /替换/,
  );
});
test("编辑 Agent 可以重写所选轨道，不能覆盖其他轨道", () => {
  const p = emptyProject();
  p.tracks[0].notes = example();
  p.tracks.push(newTrack());
  const input = agentInput(req(p, "edit")),
    plan = demoPlan(input);
  assert.equal(plan.operations[0].action, "replace");
  assert.throws(
    () =>
      validatePlan(
        {
          ...plan,
          operations: [
            { ...plan.operations[0], target_track_id: p.tracks[1].id },
          ],
        },
        input,
      ),
    /选中/,
  );
});
test("多轨 MIDI 保留音符、音色、鼓通道、拍号和混音", () => {
  const initial = emptyProject();
  const p = applyPlan(initial, demoPlan(agentInput(req(initial))));
  p.tracks[1].volume = 0.4;
  p.tracks[1].pan = -0.5;
  const read = projectFromMidi(exportProjectMidi(p));
  assert.equal(read.tracks.length, p.tracks.length);
  assert.equal(read.tempo, p.tempo);
  p.tracks.forEach((t, i) => {
    assert.equal(read.tracks[i].name, t.name);
    assert.equal(read.tracks[i].instrument, t.instrument);
    assert.equal(read.tracks[i].notes.length, t.notes.length);
    assert.ok(Math.abs(read.tracks[i].volume - t.volume) < 1 / 127);
    assert.ok(Math.abs(read.tracks[i].pan - t.pan) < 1 / 63.5);
    t.notes.forEach((n, j) => {
      assert.equal(read.tracks[i].notes[j].pitch, n.pitch);
      assert.equal(read.tracks[i].notes[j].velocity, n.velocity);
      assert.ok(
        Math.abs(read.tracks[i].notes[j].start_beat - n.start_beat) < 1 / 960,
      );
      assert.ok(
        Math.abs(read.tracks[i].notes[j].duration_beats - n.duration_beats) <
          1 / 960,
      );
    });
  });
});
test("静音独奏只影响试听，不修改轨道音符", () => {
  const tracks = [newTrack("A"), newTrack("B"), newTrack("C")];
  tracks[0].mute = true;
  tracks[1].solo = true;
  assert.deepEqual(
    audibleTracks(tracks).map((t) => t.name),
    ["B"],
  );
  tracks[1].mute = true;
  assert.deepEqual(
    audibleTracks(tracks).map((t) => t.name),
    ["C"],
  );
});
test("工程/Agent 校验拒绝重复轨道、越界、重叠和无效引用", () => {
  const p = emptyProject();
  const copy = structuredClone(p);
  copy.tracks.push(copy.tracks[0]);
  assert.throws(() => validateProject(copy));
  const input = agentInput(req()),
    plan = demoPlan(input);
  for (const edit of [
    { target_track_id: "missing", action: "append" },
    { notes: [{ pitch: 200, start_beat: 0, duration_beats: 1, velocity: 80 }] },
    {
      notes: [{ pitch: 60, start_beat: 100, duration_beats: 1, velocity: 80 }],
    },
  ])
    assert.throws(() =>
      validatePlan(
        { ...plan, operations: [{ ...plan.operations[0], ...edit }] },
        input,
      ),
    );
});
test("真实 DAW Agent 使用操作 schema、上下文、纠错和研究日志", async () => {
  const request = req(),
    input = agentInput(request),
    plan = demoPlan(input),
    sent = [],
    logs = [];
  let calls = 0;
  const result = await generatePrediction(
    { ...request, mode: "ai" },
    {
      config: {
        apiKey: "fake-test-key",
        model: "test-model",
        timeout: 1000,
        logFile: "/tmp/unused-agent-log",
      },
      log: async (r) => logs.push(r),
      fetchImpl: async (url, init) => {
        sent.push(JSON.parse(init.body));
        const output =
          calls++ === 0
            ? {
                summary: "坏引用",
                operations: [
                  {
                    ...plan.operations[0],
                    target_track_id: "bad",
                    action: "append",
                  },
                ],
              }
            : plan;
        return new Response(
          JSON.stringify({
            status: "completed",
            output: [
              {
                type: "message",
                content: [
                  { type: "output_text", text: JSON.stringify(output) },
                ],
              },
            ],
          }),
        );
      },
    },
  );
  assert.equal(result.attempt_count, 2);
  assert.ok(result.plan.operations.length > 1);
  assert.equal(sent[0].text.format.name, "daw_operations");
  assert.deepEqual(JSON.parse(sent[0].input).project, request.project);
  assert.ok(JSON.parse(sent[1].input).validation_feedback.error);
  assert.equal(logs.at(-1).workflow, "daw");
  assert.equal(logs.at(-1).validation.passed, true);
});
