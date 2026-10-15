import {
  ENSEMBLE_TASKS,
  ensembleInput,
  ensemblePrompt,
  validateEnsemblePlan,
} from "./ensemble-workflows.js";
import { compositionBrief } from "./composition-presets.js";
import { validateProject, applyPlan, exportProjectMidi } from "./project.js";
import { validateNotes } from "./core.js";
import { voicesNear, STYLES, DENSITIES } from "./music-context.js";
export const WORKFLOWS = {
  ensemble: "一键完整编配",
  compose: "从空白创作多声部",
  continue_all: "全部声部同步续写",
  phrase: "续写短句",
  gap: "补全空缺",
  accompany: "配和弦伴奏",
  bass: "配贝斯",
  counter: "增加对旋律",
  start: "从空白开始",
};
export function workflowInput(request) {
  if (!request || !Object.hasOwn(WORKFLOWS, request.task))
    throw Error("创作情形无效");
  if (ENSEMBLE_TASKS.includes(request.task)) return ensembleInput(request);
  validateProject(request.project);
  const p = structuredClone(request.project),
    selected = p.tracks.find((t) => t.id === request.selected_track_id);
  if (!selected) throw Error("请选择轨道");
  const bars = request.bars ?? 2,
    regionStart = request.region_start ?? 0,
    style = request.style ?? "lyrical",
    density = request.density ?? "balanced";
  if (
    !Number.isInteger(bars) ||
    bars < 1 ||
    bars > 4 ||
    !Number.isFinite(regionStart) ||
    regionStart < 0 ||
    regionStart > 10000 ||
    !Object.hasOwn(STYLES, style) ||
    !Object.hasOwn(DENSITIES, density)
  )
    throw Error("创作长度、位置或风格无效");
  if (p.tracks.reduce((a, t) => a + t.notes.length, 0) > 2000)
    throw Error("多声部创作上下文最多2000个音符");
  if (["phrase", "gap"].includes(request.task) && selected.role === "drums")
    throw Error("短句续写和补空缺请先选择旋律或贝斯声部；鼓组仍可手动编辑");
  const source = selected.notes.length
    ? selected
    : p.tracks.find((t) => t.role === "melody" && t.notes.length) ||
      p.tracks.find((t) => t.notes.length);
  if (request.task !== "start" && !source) throw Error("请先输入或导入旋律");
  if (["phrase", "gap"].includes(request.task) && !selected.notes.length)
    throw Error("请先选择有旋律的轨道");
  const unit = (p.numerator * 4) / p.denominator;
  const start =
    request.task === "phrase"
      ? Math.ceil(
          (Math.max(
            ...selected.notes.map((n) => n.start_beat + n.duration_beats),
          ) -
            1e-8) /
            unit,
        ) * unit
      : regionStart;
  const end = start + bars * unit;
  let free = [];
  if (request.task === "gap") {
    let cursor = start;
    for (const n of [...selected.notes].sort(
      (a, b) => a.start_beat - b.start_beat,
    )) {
      if (n.start_beat >= end) break;
      if (n.start_beat + n.duration_beats <= start) continue;
      if (n.start_beat > cursor)
        free.push([cursor, Math.min(n.start_beat, end)]);
      cursor = Math.max(cursor, n.start_beat + n.duration_beats);
    }
    if (cursor < end) free.push([cursor, end]);
    free = free.filter(([a, b]) => b - a >= 0.25);
    if (!free.length) throw Error("所选范围没有至少四分之一拍的空缺");
  }
  if (request.task === "start" && selected.notes.length)
    throw Error("从空白开始需要选中空轨道，或先新建工程");
  return {
    project: p,
    selected_track_id: selected.id,
    source_track_id: source?.id || null,
    task: request.task,
    bars,
    style,
    density,
    brief: compositionBrief(request.scene, style, request.palette),
    window: { start_beat: start, end_beat: end },
    free_intervals: free,
    key_condition: request.use_key === false ? null : [p.tonic, p.minor],
    chords: request.use_chords === true ? p.chords : "",
    voices:
      request.use_voices === false
        ? []
        : voicesNear(p, selected.id, start, end),
  };
}
export function workflowPrompt(input) {
  if (ENSEMBLE_TASKS.includes(input.task)) return ensemblePrompt(input);
  const p = input.project,
    selected = p.tracks.find((t) => t.id === input.selected_track_id);
  return (
    `You are a MIDI composition model. Return executable note operations, no prose beyond a short Chinese summary. Preserve ALL existing notes and other tracks. No fixed chord template: infer harmony from the supplied voices unless chords are explicitly supplied.\nTasks: phrase=append a melodic phrase to selected track; gap=fill ONLY free_intervals, append without touching existing notes; accompany=create one soft polyphonic chord accompaniment; bass=create one monophonic bass part; counter=create one separate counter-role melodic countervoice with independent rhythm that leaves room for the original melody; start=fill the selected empty track with a melody and create soft accompaniment and bass.\nAll times are quarter-note beats, use 1/4 beat grid, valid pitch 0..127, velocity1..127, positive duration. Window is absolute, do not exceed it. No same-pitch overlap in a track. Melody, counter and bass should be monophonic. Respect roles: bass normally below melody, accompaniment quieter and rhythmically supportive, avoid unnecessary voice crossing and persistent close semitone collisions. Style=${input.style}; density=${input.density}. At most 160 generated notes and 3 operations. Existing track action must be append, never replace. New tracks action=create with target_track_id="". Instruments: piano,epiano,strings,bass,guitar,flute,synth,pad. Roles: melody,counter,accompaniment,bass.\n` +
    JSON.stringify({
      task: input.task,
      scene_and_style: input.brief,
      window: input.window,
      free_intervals: input.free_intervals,
      key: input.key_condition,
      chords: input.chords || null,
      bpm: p.tempo,
      meter: [p.numerator, p.denominator],
      selected_track: { ...selected, notes: selected.notes.slice(-48) },
      source_track: (() => {
        const t = p.tracks.find((t) => t.id === input.source_track_id);
        if (!t) return null;
        const notes = t.notes.filter(
          (n) =>
            n.start_beat + n.duration_beats >
              Math.max(0, input.window.start_beat - 4) &&
            n.start_beat < input.window.end_beat + 4,
        );
        return {
          id: t.id,
          name: t.name,
          role: t.role,
          notes: notes.slice(0, 64),
        };
      })(),
      other_voices: input.voices,
    })
  );
}
export function validateWorkflowPlan(plan, input) {
  if (ENSEMBLE_TASKS.includes(input.task))
    return validateEnsemblePlan(plan, input);
  if (
    !plan ||
    typeof plan.summary !== "string" ||
    plan.summary.length > 1000 ||
    !Array.isArray(plan.operations) ||
    !plan.operations.length ||
    plan.operations.length > 3
  )
    throw Error("模型须返回说明和1–3个声部操作");
  const selected = input.project.tracks.find(
    (t) => t.id === input.selected_track_id,
  );
  let count = 0;
  const touched = new Set();
  const wanted = {
    accompany: "accompaniment",
    bass: "bass",
    counter: "counter",
  }[input.task];
  for (const op of plan.operations) {
    if (
      !op ||
      !["append", "create"].includes(op.action) ||
      typeof op.target_track_id !== "string" ||
      typeof op.name !== "string" ||
      !op.name.trim() ||
      op.name.length > 60 ||
      ![
        "piano",
        "epiano",
        "strings",
        "bass",
        "guitar",
        "flute",
        "synth",
        "pad",
      ].includes(op.instrument) ||
      !["melody", "counter", "accompaniment", "bass"].includes(op.role)
    )
      throw Error("声部操作结构无效");
    if (op.action === "append" && op.target_track_id !== selected.id)
      throw Error("不允许修改其他已有轨道");
    if (op.action === "create" && op.target_track_id !== "")
      throw Error("新声部不能指定已有轨道ID");
    if (
      ["phrase", "gap"].includes(input.task) &&
      (plan.operations.length !== 1 || op.action !== "append")
    )
      throw Error("续写或补空缺只能追加选中轨道");
    if (
      wanted &&
      (plan.operations.length !== 1 ||
        op.action !== "create" ||
        op.role !== wanted)
    )
      throw Error("模型返回的声部与所选情形不符");
    if (op.action === "append") {
      if (touched.has(op.target_track_id)) throw Error("同一轨道操作重复");
      touched.add(op.target_track_id);
      if (op.role !== selected.role || op.instrument !== selected.instrument)
        throw Error("追加音符不能更改已有声部角色或音色");
    }
    validateNotes(op.notes);
    if (!op.notes.length) throw Error("生成声部为空");
    if (input.task === "accompany" && op.notes.length < 3)
      throw Error("和弦伴奏不能只有一个音，至少需要三个音组成和声或分解和弦");
    count += op.notes.length;
    const sorted = [...op.notes].sort((a, b) => a.start_beat - b.start_beat);
    let last = -1;
    for (const n of sorted) {
      if (Object.keys(n).length !== 4) throw Error("音符只能包含标准四字段");
      if (
        n.start_beat < input.window.start_beat - 1e-8 ||
        n.start_beat + n.duration_beats > input.window.end_beat + 1e-8
      )
        throw Error("音符超出创作范围");
      if (
        Math.abs(n.start_beat * 960 - Math.round(n.start_beat * 960)) > 1e-6 ||
        Math.abs(n.duration_beats * 960 - Math.round(n.duration_beats * 960)) >
          1e-6
      )
        throw Error("音符时间不符合 MIDI 精度");
      if (op.role !== "accompaniment" && n.start_beat < last - 1e-8)
        throw Error("旋律或贝斯不可重叠");
      last = Math.max(last, n.start_beat + n.duration_beats);
      if (
        input.task === "gap" &&
        !input.free_intervals.some(
          ([a, b]) =>
            n.start_beat >= a - 1e-8 &&
            n.start_beat + n.duration_beats <= b + 1e-8,
        )
      )
        throw Error("补全结果占用了原有旋律");
    }
  }
  if (count > 160) throw Error("本次创作最多160个音符");
  if (
    input.task === "start" &&
    (!plan.operations.some(
      (o) => o.action === "append" && o.target_track_id === selected.id,
    ) ||
      !plan.operations.some(
        (o) => o.action === "create" && o.role === "accompaniment",
      ) ||
      !plan.operations.some((o) => o.action === "create" && o.role === "bass"))
  )
    throw Error("空白创作需包含主旋律、伴奏和贝斯");
  const source = input.project.tracks.find(
    (t) => t.id === input.source_track_id,
  );
  if (input.task === "counter" && source) {
    const generated = plan.operations[0].notes;
    const same = generated.filter((n) =>
      source.notes.some(
        (o) =>
          o.pitch === n.pitch &&
          Math.abs(o.start_beat - n.start_beat) < 1e-8 &&
          Math.abs(o.duration_beats - n.duration_beats) < 1e-8,
      ),
    ).length;
    if (generated.length >= 4 && same / generated.length >= 0.8)
      throw Error("对旋律几乎复制了主旋律，未形成独立声部");
  }
  if (input.task === "bass" && source?.role !== "bass" && source) {
    const checks = plan.operations[0].notes
      .map((n) => {
        const lead = source.notes.filter(
          (o) =>
            o.start_beat < n.start_beat + n.duration_beats &&
            o.start_beat + o.duration_beats > n.start_beat,
        );
        return lead.length
          ? n.pitch >= Math.min(...lead.map((o) => o.pitch))
          : null;
      })
      .filter((x) => x !== null);
    if (checks.length && checks.filter(Boolean).length / checks.length >= 0.8)
      throw Error("贝斯大部分时间不低于主旋律，声部位置不合理");
  }
  const p = applyPlan(input.project, plan);
  validateProject(p);
  exportProjectMidi(p);
  return plan;
}
