import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { emptyProject, newTrack, applyPlan } from "../public/project.js";
import { example } from "../public/core.js";
import { nextInput, promptForNext } from "../public/next-note.js";
import {
  voicesNear,
  normalizeVoices,
  assessCandidates,
  balancedMix,
} from "../public/music-context.js";
import {
  workflowInput,
  validateWorkflowPlan,
  workflowPrompt,
} from "../public/music-workflows.js";
import { LocalNextEngine } from "../backend/local-next.js";
const note = (pitch, start_beat, duration_beats = 1) => ({
  pitch,
  start_beat,
  duration_beats,
  velocity: 75,
});
function project() {
  const p = emptyProject();
  p.tracks[0].notes = example();
  const t = newTrack("伴奏", "epiano", "accompaniment");
  t.notes = [note(60, 8, 2), note(64, 8, 2), note(67, 8, 2)];
  p.tracks.push(t);
  return p;
}
function request(task, p = project()) {
  return {
    project: p,
    selected_track_id: p.tracks[0].id,
    task,
    bars: 2,
    region_start: 0,
    style: "lyrical",
    density: "balanced",
    use_key: false,
    use_chords: false,
  };
}
function op(p, { action = "append", role, notes, instrument } = {}) {
  return {
    action,
    target_track_id: action === "append" ? p.tracks[0].id : "",
    name: action === "append" ? p.tracks[0].name : "新声部",
    role: role || p.tracks[0].role,
    instrument: instrument || p.tracks[0].instrument,
    notes: notes || [note(64, 8)],
  };
}
test("其他声部包括同期和未来伴奏，重叠音高按轨道校验，不混为同一轨道", () => {
  const p = project(),
    t = newTrack("弦乐", "strings", "accompaniment");
  t.notes = [note(60, 8, 1)];
  p.tracks.push(t);
  const voices = voicesNear(p, p.tracks[0].id, 8, 12);
  assert.equal(voices.length, 2);
  const input = nextInput({
    notes: p.tracks[0].notes,
    voices,
    role: "melody",
    style: "lyrical",
  });
  assert.match(promptForNext(input), /伴奏/);
  assert.match(promptForNext(input), /strings|弦乐/);
  assert.equal(input.voices[0].notes.length, 3);
  const copied = structuredClone(voices);
  copied[1].id = copied[0].id;
  assert.throws(() => normalizeVoices(copied), /声部上下文/);
});
test("规则重排保留模型原始音符，标明理由，避免将其当作模型概率", () => {
  const p = project();
  const input = nextInput({
    notes: p.tracks[0].notes,
    voices: voicesNear(p, p.tracks[0].id, 8, 12),
  });
  const candidates = [note(61, 8), note(64, 8)],
    saved = structuredClone(candidates);
  const assessed = assessCandidates(candidates, input);
  assert.equal(assessed[0].note.pitch, 64);
  assert.match(assessed[1].reasons.join(""), /半音/);
  assert.deepEqual(candidates, saved);
  assert.ok(!Object.hasOwn(assessed[0], "probability"));
  assert.match(assessed[0].method, /规则/);
});
test("短句续写在原旋律后面，不修改已有声部、角色或音色", () => {
  const p = project(),
    input = workflowInput(request("phrase", p));
  assert.equal(input.window.start_beat, 8);
  const plan = { summary: "续写", operations: [op(p)] };
  validateWorkflowPlan(plan, input);
  const next = applyPlan(p, plan);
  assert.deepEqual(next.tracks[0].notes.slice(0, 8), p.tracks[0].notes);
  assert.deepEqual(next.tracks[1], p.tracks[1]);
  assert.throws(() =>
    validateWorkflowPlan(
      { summary: "错误", operations: [{ ...op(p), action: "replace" }] },
      input,
    ),
  );
  assert.throws(() =>
    validateWorkflowPlan(
      {
        summary: "错误",
        operations: [{ ...op(p), target_track_id: p.tracks[1].id }],
      },
      input,
    ),
  );
});
test("空缺补全仅填休止区间，禁止覆盖任何原音符或越界", () => {
  const p = project();
  p.tracks[0].notes = [note(60, 0), note(67, 3)];
  const input = workflowInput(request("gap", p));
  const plan = {
    summary: "补空缺",
    operations: [op(p, { notes: [note(62, 1), note(64, 2)] })],
  };
  validateWorkflowPlan(plan, input);
  assert.throws(
    () =>
      validateWorkflowPlan(
        { summary: "覆盖", operations: [op(p, { notes: [note(64, 0.5)] })] },
        input,
      ),
    /原有旋律/,
  );
  assert.throws(
    () =>
      validateWorkflowPlan(
        { summary: "越界", operations: [op(p, { notes: [note(64, 9)] })] },
        input,
      ),
    /范围/,
  );
});
test("配和弦/贝斯/对旋律各自新建正确角色，旋律与贝斯不重叠", () => {
  for (const [task, role, instrument] of [
    ["accompany", "accompaniment", "epiano"],
    ["bass", "bass", "bass"],
    ["counter", "counter", "strings"],
  ]) {
    const p = project(),
      input = workflowInput(request(task, p));
    const plan = {
      summary: "配器",
      operations: [
        op(p, {
          action: "create",
          role,
          instrument,
          notes:
            role === "accompaniment"
              ? [note(48, 0), note(52, 0), note(55, 0)]
              : [note(role === "bass" ? 36 : 64, 0)],
        }),
      ],
    };
    validateWorkflowPlan(plan, input);
    assert.deepEqual(applyPlan(p, plan).tracks[0], p.tracks[0]);
    if (task !== "accompany")
      assert.throws(
        () =>
          validateWorkflowPlan(
            {
              summary: "重叠",
              operations: [
                op(p, {
                  action: "create",
                  role,
                  instrument,
                  notes: [note(64, 0), note(67, 0.5)],
                }),
              ],
            },
            input,
          ),
        /重叠/,
      );
  }
});
test("从空白创作必须填充空旋律并新建伴奏及贝斯，已有非空轨道不能覆盖", () => {
  const p = emptyProject(),
    input = workflowInput(request("start", p));
  const plan = {
    summary: "三声部",
    operations: [
      op(p, { notes: [note(60, 0)] }),
      op(p, {
        action: "create",
        role: "accompaniment",
        instrument: "epiano",
        notes: [note(60, 0), note(64, 0), note(67, 0)],
      }),
      op(p, {
        action: "create",
        role: "bass",
        instrument: "bass",
        notes: [note(36, 0)],
      }),
    ],
  };
  validateWorkflowPlan(plan, input);
  assert.equal(applyPlan(p, plan).tracks.length, 3);
  assert.throws(() =>
    validateWorkflowPlan(
      { summary: "缺声部", operations: plan.operations.slice(0, 1) },
      input,
    ),
  );
  assert.throws(() => workflowInput(request("start", project())), /空轨道/);
});
test("声部平衡只改变混音，不改音符且不改原工程", () => {
  const p = project(),
    saved = structuredClone(p),
    next = balancedMix(p);
  assert.deepEqual(p, saved);
  assert.deepEqual(
    next.tracks.map((t) => t.notes),
    p.tracks.map((t) => t.notes),
  );
  assert.ok(next.tracks[1].volume < next.tracks[0].volume);
});
test("本地无指令编曲调用和验证均有日志，提示包含真实声部", async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "workflow-"));
  const p = project(),
    req = request("accompany", p),
    plan = {
      summary: "建议",
      operations: [
        op(p, {
          action: "create",
          role: "accompaniment",
          instrument: "epiano",
          notes: [note(60, 0), note(64, 0), note(67, 0)],
        }),
      ],
    };
  let sent;
  const engine = new LocalNextEngine({
    config: {
      url: "http://127.0.0.1:11434",
      model: "test",
      timeout: 1000,
      cacheSize: 4,
      ttl: 1000,
    },
    logFile: path.join(dir, "local.jsonl"),
    request: async (url, options) => {
      sent = options.body;
      return { response: JSON.stringify(plan) };
    },
  });
  try {
    p.tracks[1].notes = [note(60, 0, 2), note(64, 0, 2)];
    const result = await engine.arrange(req);
    assert.deepEqual(result.plan, plan);
    assert.equal(sent.think, false);
    assert.match(sent.prompt, /伴奏/);
    assert.match(sent.prompt, /append/);
    assert.equal(sent.format.type, "object");
  } finally {
    await engine.idle();
    await rm(dir, { recursive: true });
  }
});
test("拒绝把主旋律原封不动复制成对旋律，以及长期高于旋律的贝斯", () => {
  const p = project();
  assert.throws(
    () =>
      validateWorkflowPlan(
        {
          summary: "复制",
          operations: [
            op(p, {
              action: "create",
              role: "counter",
              instrument: "strings",
              notes: p.tracks[0].notes,
            }),
          ],
        },
        workflowInput(request("counter", p)),
      ),
    /复制/,
  );
  assert.throws(
    () =>
      validateWorkflowPlan(
        {
          summary: "高音贝斯",
          operations: [
            op(p, {
              action: "create",
              role: "bass",
              instrument: "bass",
              notes: [note(84, 0), note(86, 1)],
            }),
          ],
        },
        workflowInput(request("bass", p)),
      ),
    /贝斯/,
  );
});
test("多轨 MIDI 导入识别贝斯与多音和弦角色，避免将所有轨道当作主旋律", async () => {
  const { exportProjectMidi, projectFromMidi } = await import(
    "../public/project.js"
  );
  const p = project(),
    b = newTrack("贝斯", "bass", "bass");
  b.notes = [note(36, 0)];
  p.tracks.push(b);
  const q = projectFromMidi(exportProjectMidi(p));
  assert.equal(q.tracks[1].role, "accompaniment");
  assert.equal(q.tracks[2].role, "bass");
});
