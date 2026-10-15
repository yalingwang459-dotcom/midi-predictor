import {
  validateProject,
  applyPlan,
  exportProjectMidi,
  instruments,
} from "./project.js";
import { validateNotes } from "./core.js";
import { compositionBrief, PALETTES } from "./composition-presets.js";
export const ENSEMBLE_TASKS = ["ensemble", "compose", "continue_all"];
const monophonic = new Set(["melody", "counter", "bass"]);
export function ensembleInput(request) {
  validateProject(request.project);
  const p = structuredClone(request.project),
    selected = p.tracks.find((t) => t.id === request.selected_track_id);
  if (!selected) throw Error("请选中旋律轨道");
  const bars = request.bars ?? 8,
    bar = (p.numerator * 4) / p.denominator;
  if (
    !Number.isInteger(bars) ||
    bars < 1 ||
    bars > 8 ||
    !Number.isFinite(request.region_start ?? 0) ||
    (request.region_start ?? 0) < 0
  )
    throw Error("编曲范围须为1至8小节");
  const scene = request.scene ?? "everyday",
    style = request.style ?? "lyrical",
    palette = request.palette ?? "acoustic";
  const brief = compositionBrief(scene, style, palette),
    density = request.density ?? "balanced";
  if (!["sparse", "balanced", "active"].includes(density))
    throw Error("音符密度无效");
  if (p.tracks.reduce((n, t) => n + t.notes.length, 0) > 2000)
    throw Error("编曲上下文最多2000个音符");
  const active = p.tracks.filter((t) => t.notes.length);
  const last = (t) =>
    Math.max(0, ...t.notes.map((n) => n.start_beat + n.duration_beats));
  let start = request.region_start ?? 0;
  if (request.task === "continue_all") {
    if (
      !["melody", "accompaniment", "bass", "drums"].every((role) =>
        active.some((t) => t.role === role),
      )
    )
      throw Error(
        "同步续写需先有旋律、伴奏、低音与节奏；单旋律请用“一键完整编配”",
      );
    start = Math.ceil((Math.max(...active.map(last)) - 1e-8) / bar) * bar;
  } else if (request.task === "compose") {
    if (active.length)
      throw Error(
        "从空白创作已停止：工程中已有音符，本次没有调用模型。保留旋律请选“保留旋律 · 一键完整编配”；从零开始请先保存工程，再点顶部“新建空白”。",
      );
    if (selected.role !== "melody" || selected.instrument === "drums")
      throw Error("空白创作请选中主旋律轨道");
  } else {
    if (
      !selected.notes.length ||
      selected.role !== "melody" ||
      selected.instrument === "drums"
    )
      throw Error("请选中有音符的主旋律轨道，再一键完整编配");
    if (active.some((t) => t.id !== selected.id))
      throw Error(
        "已有多个有音符声部，请用“全部声部 · 同步续写”；完整编配先从单旋律工程开始",
      );
  }
  const end = start + bars * bar;
  if (end > 64 * bar) throw Error("生成后工程不能超过64小节");
  const requirements = [];
  const add = (role, instrument) =>
    requirements.push({
      action: "create",
      target_track_id: "",
      role,
      instrument,
      start_beat: start,
      end_beat: end,
    });
  if (request.task === "continue_all") {
    for (const t of active)
      requirements.push({
        action: "append",
        target_track_id: t.id,
        role: t.role,
        instrument: t.instrument,
        start_beat: start,
        end_beat: end,
      });
  } else {
    const melodyStart =
      request.task === "compose"
        ? start
        : Math.max(start, Math.ceil((last(selected) - 1e-8) / bar) * bar);
    if (melodyStart < end)
      requirements.push({
        action: "append",
        target_track_id: selected.id,
        role: "melody",
        instrument:
          request.task === "compose"
            ? PALETTES[palette].lead
            : selected.instrument,
        start_beat: melodyStart,
        end_beat: end,
      });
    add("accompaniment", PALETTES[palette].harmony);
    add("bass", PALETTES[palette].bass);
    const drum = p.tracks.find((t) => t.instrument === "drums");
    requirements.push({
      action: drum ? "append" : "create",
      target_track_id: drum?.id || "",
      role: "drums",
      instrument: "drums",
      start_beat: start,
      end_beat: end,
    });
    if (request.want_counter === true)
      add("counter", PALETTES[palette].counter);
  }
  if (
    p.tracks.length + requirements.filter((r) => r.action === "create").length >
    16
  )
    throw Error("轨道数量将超过16条，请先删除不用的空轨道");
  return {
    project: p,
    selected_track_id: selected.id,
    source_track_id: selected.id,
    task: request.task,
    bars,
    scene,
    style,
    palette,
    density,
    brief,
    requirements,
    window: { start_beat: start, end_beat: end },
    key_condition: request.use_key === true ? [p.tonic, p.minor] : null,
    chords: request.use_chords === true ? p.chords : "",
  };
}
export function ensemblePrompt(input) {
  const bar = (input.project.numerator * 4) / input.project.denominator;
  return (
    `Compose a coordinated multi-track MIDI arrangement, not single-note suggestions. Output JSON matching schema. Preserve ALL original notes. Follow EXACT operation_specs: one output operation per spec with same action,target_track_id,role,instrument. Each part must cover EVERY bar of its spec, with at least two distinct onsets per bar for melody/counter/bass/drums and at least three notes per bar for harmony. No one-note placeholders. Harmony can be voiced chords or arpeggios. Melody/counter/bass monophonic; same-pitch notes never overlap. Drums use ONLY pitches36,38,42,46,49,51 with short durations. Bass stays below melody. Countervoice must be independent, not a copied lead. Use 1/4 beat grid. All notes pitch0..127,velocity1..127,duration>0,absolute quarter-note beats within each spec window. Phrase plan: first half introduces motif, second half varies it, final bar resolves or loops as requested. Chords inferred from original melody unless specified; no compulsory fixed progression. At most768 generated notes and16 operations. Return a short Chinese summary of musical development, roles and scene. Never substitute a rule-based canned song.\n` +
    JSON.stringify({
      task: input.task,
      scene_and_style: input.brief,
      density: input.density,
      bpm: input.project.tempo,
      meter: [input.project.numerator, input.project.denominator],
      beats_per_bar: bar,
      key: input.key_condition,
      chords: input.chords || null,
      operation_specs: input.requirements,
      structure: ["主题", "回应", "变化", "收束/循环"],
      note_columns: ["pitch", "start_beat", "duration_beats", "velocity"],
      tracks: input.project.tracks
        .filter((t) => t.notes.length || t.id === input.selected_track_id)
        .map((t) => ({
          id: t.id,
          name: t.name,
          role: t.role,
          instrument: t.instrument,
          notes: t.notes
            .filter(
              (n) =>
                n.start_beat < input.window.end_beat &&
                n.start_beat + n.duration_beats >
                  Math.max(0, input.window.start_beat - 4 * bar),
            )
            .slice(t.id === input.selected_track_id ? -96 : -32)
            .map((n) => [n.pitch, n.start_beat, n.duration_beats, n.velocity]),
        })),
    })
  );
}
export function validateEnsemblePlan(plan, input) {
  if (
    !plan ||
    typeof plan.summary !== "string" ||
    plan.summary.length > 1000 ||
    !Array.isArray(plan.operations) ||
    plan.operations.length !== input.requirements.length
  )
    throw Error("完整编曲必须返回所有所需声部，不能只生成一个音或一个声部");
  const unmatched = [...input.requirements],
    bar = (input.project.numerator * 4) / input.project.denominator;
  let count = 0;
  for (const op of plan.operations) {
    if (
      !op ||
      typeof op.name !== "string" ||
      !op.name.trim() ||
      op.name.length > 60 ||
      !Object.hasOwn(instruments, op.instrument)
    )
      throw Error("编曲声部格式无效");
    const index = unmatched.findIndex(
      (r) =>
        r.action === op.action &&
        r.target_track_id === op.target_track_id &&
        r.role === op.role &&
        r.instrument === op.instrument,
    );
    if (index < 0) throw Error("声部角色、乐器或目标轨道不符合编曲方案");
    const spec = unmatched.splice(index, 1)[0];
    validateNotes(op.notes);
    count += op.notes.length;
    if (op.notes.length < 2)
      throw Error("声部过于简陋：不能把一个音当作完整编曲");
    let lastEnd = -1;
    for (const n of [...op.notes].sort((a, b) => a.start_beat - b.start_beat)) {
      if (
        Object.keys(n).length !== 4 ||
        n.start_beat < spec.start_beat - 1e-8 ||
        n.start_beat + n.duration_beats > spec.end_beat + 1e-8
      )
        throw Error("音符字段或编曲时间范围无效");
      if (
        Math.abs(n.start_beat * 4 - Math.round(n.start_beat * 4)) > 1e-7 ||
        Math.abs(n.duration_beats * 4 - Math.round(n.duration_beats * 4)) > 1e-7
      )
        throw Error("编曲音符须在四分之一拍网格上");
      if (monophonic.has(op.role) && n.start_beat < lastEnd - 1e-8)
        throw Error("旋律、副旋律或低音不可重叠");
      lastEnd = Math.max(lastEnd, n.start_beat + n.duration_beats);
      if (
        op.role === "drums" &&
        (![36, 38, 42, 46, 49, 51].includes(n.pitch) || n.duration_beats > 1)
      )
        throw Error("鼓组需使用支持的GM鼓件与短时值");
      if (op.role === "bass" && (n.pitch < 24 || n.pitch > 55))
        throw Error("低音声部超出建议音域24–55");
      if (
        ["melody", "counter"].includes(op.role) &&
        (n.pitch < 48 || n.pitch > 96)
      )
        throw Error("旋律声部超出建议音域48–96");
    }
    for (
      let start = spec.start_beat;
      start < spec.end_beat - 1e-8;
      start += bar
    ) {
      const notes = op.notes.filter(
        (n) =>
          n.start_beat >= start - 1e-8 &&
          n.start_beat < Math.min(start + bar, spec.end_beat) - 1e-8,
      );
      if (
        op.role === "accompaniment"
          ? notes.length < 3
          : new Set(notes.map((n) => n.start_beat)).size < 2
      )
        throw Error(`声部「${op.name}」没有覆盖每个小节，不能作为完整编曲`);
    }
  }
  if (count > 768) throw Error("完整编曲最多768个新增音符");
  const result = applyPlan(input.project, plan);
  const active = result.tracks.filter((t) =>
    t.notes.some(
      (n) =>
        n.start_beat < input.window.end_beat &&
        n.start_beat + n.duration_beats > input.window.start_beat,
    ),
  );
  if (
    !["melody", "accompaniment", "bass", "drums"].every((role) =>
      active.some((t) => t.role === role),
    )
  )
    throw Error("完整编曲缺少旋律、和声、低音或节奏");
  if (new Set(active.map((t) => t.instrument)).size < 3)
    throw Error("完整编曲至少使用三种乐器");
  const lead = active
    .filter((t) => t.role === "melody")
    .flatMap((t) => t.notes);
  for (const t of active.filter((t) => ["counter", "bass"].includes(t.role))) {
    const notes = t.notes.filter(
      (n) =>
        n.start_beat >= input.window.start_beat &&
        n.start_beat < input.window.end_beat,
    );
    if (
      t.role === "counter" &&
      notes.length >= 4 &&
      notes.filter((n) =>
        lead.some(
          (o) =>
            o.pitch === n.pitch && Math.abs(o.start_beat - n.start_beat) < 1e-8,
        ),
      ).length /
        notes.length >=
        0.8
    )
      throw Error("副旋律几乎复制了主旋律");
    if (
      t.role === "bass" &&
      notes.some((n) =>
        lead.some(
          (o) =>
            o.start_beat < n.start_beat + n.duration_beats &&
            o.start_beat + o.duration_beats > n.start_beat &&
            o.pitch <= n.pitch,
        ),
      )
    )
      throw Error("低音声部与主旋律发生音域交叉");
  }
  validateProject(result);
  exportProjectMidi(result);
  return plan;
}

export function ensembleSchema(input) {
  const operation = (spec) => ({
    type: "object",
    additionalProperties: false,
    required: [
      "action",
      "target_track_id",
      "name",
      "instrument",
      "role",
      "notes",
    ],
    properties: {
      action: { type: "string", enum: [spec.action] },
      target_track_id: { type: "string", enum: [spec.target_track_id] },
      name: { type: "string" },
      instrument: { type: "string", enum: [spec.instrument] },
      role: { type: "string", enum: [spec.role] },
      notes: {
        type: "array",
        minItems: 2,
        maxItems: 256,
        items: {
          type: "object",
          additionalProperties: false,
          required: ["pitch", "start_beat", "duration_beats", "velocity"],
          properties: {
            pitch:
              spec.role === "drums"
                ? { type: "integer", enum: [36, 38, 42, 46, 49, 51] }
                : {
                    type: "integer",
                    minimum: spec.role === "bass" ? 24 : 0,
                    maximum: spec.role === "bass" ? 55 : 127,
                  },
            start_beat: {
              type: "number",
              minimum: spec.start_beat,
              maximum: spec.end_beat - 0.25,
              multipleOf: 0.25,
            },
            duration_beats: {
              type: "number",
              minimum: 0.25,
              maximum:
                spec.role === "drums" ? 1 : spec.end_beat - spec.start_beat,
              multipleOf: 0.25,
            },
            velocity: { type: "integer", minimum: 1, maximum: 127 },
          },
        },
      },
    },
  });
  return {
    type: "object",
    additionalProperties: false,
    required: ["summary", "operations"],
    properties: {
      summary: { type: "string" },
      operations: {
        type: "array",
        minItems: input.requirements.length,
        maxItems: input.requirements.length,
        items: { anyOf: input.requirements.map(operation) },
      },
    },
  };
}
