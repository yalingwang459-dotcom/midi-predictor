import { validateNotes, exportMidi, importMidi } from "./core.js";
export const instruments = {
  piano: { name: "钢琴", program: 0 },
  epiano: { name: "电钢琴", program: 4 },
  strings: { name: "弦乐", program: 48 },
  bass: { name: "贝斯", program: 32 },
  guitar: { name: "尼龙吉他", program: 24 },
  flute: { name: "长笛", program: 73 },
  synth: { name: "合成主音", program: 81 },
  pad: { name: "暖氛围", program: 89 },
  drums: { name: "鼓组", program: 0 },
};
export const uid = () => globalThis.crypto.randomUUID();
export function newTrack(name = "旋律", instrument = "piano", role = "melody") {
  return {
    id: uid(),
    name,
    instrument,
    role,
    volume: 0.75,
    pan: 0,
    mute: false,
    solo: false,
    notes: [],
  };
}
export function emptyProject() {
  return {
    version: 1,
    title: "未命名作品",
    tempo: 80,
    numerator: 4,
    denominator: 4,
    tonic: 0,
    minor: false,
    bars: 4,
    chords: "C | G | Am | F",
    tracks: [newTrack()],
  };
}
export function validateProject(p) {
  if (
    !p ||
    p.version !== 1 ||
    typeof p.title !== "string" ||
    p.title.length > 100
  )
    throw Error("项目格式或名称无效");
  if (
    !Number.isFinite(p.tempo) ||
    p.tempo < 20 ||
    p.tempo > 300 ||
    !Number.isInteger(p.numerator) ||
    p.numerator < 1 ||
    p.numerator > 16 ||
    ![2, 4, 8, 16].includes(p.denominator)
  )
    throw Error("速度或拍号无效");
  if (
    !Number.isInteger(p.tonic) ||
    p.tonic < 0 ||
    p.tonic > 11 ||
    typeof p.minor !== "boolean" ||
    !Number.isInteger(p.bars) ||
    p.bars < 1 ||
    p.bars > 64
  )
    throw Error("调性或小节数无效");
  if (typeof p.chords !== "string" || p.chords.length > 500)
    throw Error("和弦文字无效");
  if (!Array.isArray(p.tracks) || p.tracks.length < 1 || p.tracks.length > 16)
    throw Error("项目需有 1–16 条轨道");
  const ids = new Set();
  let total = 0;
  for (const t of p.tracks) {
    if (!t || typeof t.id !== "string" || t.id.length > 100 || ids.has(t.id))
      throw Error("轨道 ID 无效或重复");
    ids.add(t.id);
    if (
      typeof t.name !== "string" ||
      !t.name.trim() ||
      t.name.length > 60 ||
      !Object.hasOwn(instruments, t.instrument) ||
      !["melody", "counter", "accompaniment", "bass", "drums"].includes(t.role)
    )
      throw Error("轨道名称、音色或角色无效");
    if (
      !Number.isFinite(t.volume) ||
      t.volume < 0 ||
      t.volume > 1 ||
      !Number.isFinite(t.pan) ||
      t.pan < -1 ||
      t.pan > 1 ||
      typeof t.mute !== "boolean" ||
      typeof t.solo !== "boolean"
    )
      throw Error("混音参数无效");
    validateNotes(t.notes);
    total += t.notes.length;
  }
  if (p.tracks.filter((t) => t.instrument === "drums").length > 1)
    throw Error("当前支持一条鼓轨道，可在同一鼓轨道添加多个鼓件");
  if (p.tracks.filter((t) => t.instrument !== "drums").length > 15)
    throw Error("MIDI 最多支持 15 条非鼓声部及 1 条鼓声部");
  if (total > 10000) throw Error("项目音符总数不能超过 10000");
  return p;
}
export function audibleTracks(tracks) {
  const solo = tracks.some((t) => t.solo && !t.mute);
  return tracks.filter((t) => !t.mute && (!solo || t.solo));
}
const vlq = (n) => {
  const a = [n & 127];
  while ((n >>= 7)) a.unshift((n & 127) | 128);
  return a;
};
const chunk = (tag, data) => [
  ...new TextEncoder().encode(tag),
  (data.length >>> 24) & 255,
  (data.length >>> 16) & 255,
  (data.length >>> 8) & 255,
  data.length & 255,
  ...data,
];
export function exportProjectMidi(p) {
  validateProject(p);
  const seed = exportMidi([], p);
  const conductor = Array.from(seed.slice(22));
  const chunks = [chunk("MTrk", conductor)];
  let channel = 0;
  for (const t of p.tracks) {
    let ch;
    if (t.instrument === "drums") ch = 9;
    else {
      if (channel === 9) channel++;
      if (channel > 15) throw Error("MIDI 最多支持 15 条非鼓轨道");
      ch = channel++;
    }
    const name = new TextEncoder().encode(t.name);
    const events = [
      { tick: 0, order: 0, bytes: [255, 3, ...vlq(name.length), ...name] },
      {
        tick: 0,
        order: 0,
        bytes: [192 | ch, instruments[t.instrument].program],
      },
      { tick: 0, order: 0, bytes: [176 | ch, 7, Math.round(t.volume * 127)] },
      {
        tick: 0,
        order: 0,
        bytes: [176 | ch, 10, Math.round((t.pan + 1) * 63.5)],
      },
    ];
    for (const n of t.notes) {
      const s = Math.round(n.start_beat * 960),
        e = Math.round((n.start_beat + n.duration_beats) * 960);
      if (e <= s) throw Error("音符时值小于 MIDI 精度");
      events.push(
        { tick: s, order: 2, bytes: [144 | ch, n.pitch, n.velocity] },
        { tick: e, order: 1, bytes: [128 | ch, n.pitch, 0] },
      );
    }
    events.sort((a, b) => a.tick - b.tick || a.order - b.order);
    let last = 0,
      raw = [];
    for (const e of events) {
      raw.push(...vlq(e.tick - last), ...e.bytes);
      last = e.tick;
    }
    raw.push(
      ...vlq(
        Math.max(0, ((p.bars * p.numerator * 4) / p.denominator) * 960 - last),
      ),
      255,
      47,
      0,
    );
    chunks.push(chunk("MTrk", raw));
  }
  return new Uint8Array([
    ...chunk("MThd", [0, 1, 0, chunks.length, 3, 192]),
    ...chunks.flat(),
  ]);
}
export function projectFromMidi(bytes) {
  const m = importMidi(bytes),
    p = emptyProject();
  Object.assign(p, {
    tempo: m.tempo,
    numerator: m.numerator,
    denominator: m.denominator,
    tonic: m.tonic,
    minor: m.minor,
    title: "导入的 MIDI",
  });
  p.tracks = m.tracks.map((t) => ({
    ...newTrack(
      t.name,
      t.instrument || "piano",
      t.instrument === "drums"
        ? "drums"
        : t.instrument === "bass"
          ? "bass"
          : /对旋律|counter/i.test(t.name)
            ? "counter"
            : t.notes.some(
                  (n, i) =>
                    i > 0 &&
                    n.start_beat <
                      t.notes[i - 1].start_beat +
                        t.notes[i - 1].duration_beats -
                        1e-8,
                )
              ? "accompaniment"
              : "melody",
    ),
    notes: t.notes,
    volume: t.volume ?? 0.75,
    pan: t.pan ?? 0,
  }));
  p.bars = Math.max(
    4,
    Math.ceil(
      Math.max(
        ...p.tracks.flatMap((t) =>
          t.notes.map((n) => n.start_beat + n.duration_beats),
        ),
      ) /
        ((p.numerator * 4) / p.denominator),
    ),
  );
  return validateProject(p);
}
export function agentInput(request) {
  if (
    !request ||
    !["compose", "accompany", "continue", "edit"].includes(request.task)
  )
    throw Error("请选择作曲任务");
  validateProject(request.project);
  if (!Number.isInteger(request.bars) || request.bars < 1 || request.bars > 8)
    throw Error("Agent 每次处理 1–8 小节");
  if (
    typeof request.requirements !== "string" ||
    !request.requirements.trim() ||
    request.requirements.length > 2000
  )
    throw Error("请输入不超过 2000 字的创作要求");
  if (!request.project.tracks.some((t) => t.id === request.selected_track_id))
    throw Error("选中轨道不存在");
  if (request.project.tracks.reduce((n, t) => n + t.notes.length, 0) > 2000)
    throw Error("Agent 当前最多接收 2000 个上下文音符");
  return structuredClone({
    project: request.project,
    task: request.task,
    bars: request.bars,
    requirements: request.requirements,
    selected_track_id: request.selected_track_id,
  });
}
export function agentWindow(input) {
  const t = input.project.tracks.find((t) => t.id === input.selected_track_id);
  const unit = (input.project.numerator * 4) / input.project.denominator;
  const start =
    input.task === "continue"
      ? Math.ceil(
          (Math.max(0, ...t.notes.map((n) => n.start_beat + n.duration_beats)) -
            1e-8) /
            unit,
        ) * unit
      : 0;
  return {
    start_beat: Math.max(0, start),
    end_beat: Math.max(0, start) + input.bars * unit,
    beats_per_bar: unit,
  };
}
export function validatePlan(plan, input) {
  if (
    !plan ||
    typeof plan.summary !== "string" ||
    plan.summary.length > 2000 ||
    !Array.isArray(plan.operations) ||
    !plan.operations.length ||
    plan.operations.length > 16
  )
    throw Error("Agent 须返回说明及 1–16 个轨道操作");
  const win = agentWindow(input);
  let total = 0;
  const targets = new Set();
  for (const op of plan.operations) {
    if (
      !op ||
      !["create", "append", "replace"].includes(op.action) ||
      typeof op.target_track_id !== "string" ||
      typeof op.name !== "string" ||
      !op.name.trim() ||
      op.name.length > 60 ||
      !Object.hasOwn(instruments, op.instrument) ||
      !["melody", "counter", "accompaniment", "bass", "drums"].includes(op.role)
    )
      throw Error("Agent 操作结构无效");
    if (op.action === "create" && op.target_track_id !== "")
      throw Error("新建轨道不能指定已有 ID");
    const track = input.project.tracks.find((t) => t.id === op.target_track_id);
    if (op.action !== "create" && !track) throw Error("Agent 指向不存在的轨道");
    if (track) {
      if (targets.has(track.id)) throw Error("每条轨道一次只能有一个操作");
      targets.add(track.id);
      if (
        op.action === "replace" &&
        track.notes.length &&
        input.task !== "edit"
      )
        throw Error("只有“修改选中轨道”任务允许替换已有音符");
      if (input.task === "edit" && track.id !== input.selected_track_id)
        throw Error("修改任务只能替换选中轨道");
    }
    validateNotes(op.notes);
    if (!op.notes.length) throw Error("生成轨道不能没有音符");
    total += op.notes.length;
    for (const n of op.notes) {
      if (
        n.start_beat < win.start_beat - 1e-8 ||
        n.start_beat + n.duration_beats > win.end_beat + 1e-8
      )
        throw Error(`Agent 音符必须位于 ${win.start_beat}–${win.end_beat} 拍`);
      if (
        Math.abs(n.start_beat * 960 - Math.round(n.start_beat * 960)) > 1e-6 ||
        Math.abs(n.duration_beats * 960 - Math.round(n.duration_beats * 960)) >
          1e-6
      )
        throw Error("Agent 音符须符合 1/960 拍精度");
    }
    if (op.action === "append") validateNotes([...track.notes, ...op.notes]);
  }
  if (total > 512) throw Error("Agent 一次最多生成 512 个音符");
  const next = applyPlan(input.project, plan);
  validateProject(next);
  exportProjectMidi(next);
  return plan;
}
export function applyPlan(project, plan) {
  const p = structuredClone(project);
  for (const op of plan.operations) {
    if (op.action === "create")
      p.tracks.push({
        ...newTrack(op.name, op.instrument, op.role),
        notes: structuredClone(op.notes),
      });
    else {
      const t = p.tracks.find((t) => t.id === op.target_track_id);
      if (!t) throw Error("目标轨道已不存在");
      t.notes =
        op.action === "append"
          ? [...t.notes, ...structuredClone(op.notes)]
          : structuredClone(op.notes);
      t.name = op.name;
      t.instrument = op.instrument;
      t.role = op.role; /* Existing mix settings are preserved. */
    }
  }
  p.bars = Math.min(
    64,
    Math.max(
      p.bars,
      Math.ceil(
        Math.max(
          0,
          ...p.tracks.flatMap((t) =>
            t.notes.map((n) => n.start_beat + n.duration_beats),
          ),
        ) /
          ((p.numerator * 4) / p.denominator),
      ),
    ),
  );
  return validateProject(p);
}
export function demoPlan(input) {
  const p = input.project,
    win = agentWindow(input),
    selected = p.tracks.find((t) => t.id === input.selected_track_id),
    scale = p.minor ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];
  const n = (pitch, start_beat, duration_beats, velocity) => ({
    pitch: Math.max(0, Math.min(127, pitch)),
    start_beat: Math.round(start_beat * 960) / 960,
    duration_beats: Math.max(1, Math.round(duration_beats * 960)) / 960,
    velocity,
  });
  const ops = [],
    existing = p.tracks.find((t) => t.role === "melody" && t.notes.length),
    source = selected.notes.length ? selected : existing;
  function operation(
    name,
    role,
    instrument,
    notes,
    target = "",
    action = "create",
  ) {
    ops.push({
      action,
      target_track_id: target,
      name,
      role,
      instrument,
      notes,
    });
  }
  if (input.task === "continue" || input.task === "edit") {
    if (!selected.notes.length)
      throw Error("请先在选中轨道输入音符，或选择“从零作曲”");
    const pattern = [...selected.notes]
      .sort((a, b) => a.start_beat - b.start_beat)
      .slice(-8);
    let cursor = win.start_beat,
      i = 0;
    const notes = [];
    while (cursor < win.end_beat - 1e-8 && notes.length < 256) {
      const v = pattern[i % pattern.length],
        duration = Math.min(
          Math.max(0.25, Math.round(v.duration_beats * 4) / 4),
          win.end_beat - cursor,
        );
      notes.push(n(v.pitch, cursor, duration, v.velocity));
      cursor += duration;
      i++;
    }
    operation(
      selected.name,
      selected.role,
      selected.instrument,
      notes,
      selected.id,
      input.task === "edit" ? "replace" : "append",
    );
  } else {
    if (input.task === "compose") {
      const notes = [];
      for (let b = 0; b < input.bars; b++)
        for (let i = 0; i < 4; i++) {
          const step = [0, 2, 4, 2, 4, 6, 4, 1, 2, 5, 6, 4, 3, 2, 1, 0][
            (b * 4 + i) % 16
          ];
          const time = b * win.beats_per_bar + (i * win.beats_per_bar) / 4;
          notes.push(
            n(
              60 + p.tonic + scale[step],
              time,
              (win.beats_per_bar / 4) * 0.75,
              82 + (i % 2) * 5,
            ),
          );
        }
      operation(
        "主旋律",
        "melody",
        "piano",
        notes,
        selected.notes.length ? "" : selected.id,
        selected.notes.length ? "create" : "replace",
      );
    } else if (!source) throw Error("先录入或导入旋律，再让 Agent 配伴奏");
    const acc = [],
      bass = [],
      drums = [];
    const chordNames = p.chords
      .split(/[|｜,，]/)
      .map((s) => s.trim())
      .filter(Boolean);
    const chroma = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
    for (let b = 0; b < input.bars; b++) {
      let root = p.tonic + [0, 7, 9, 5][b % 4],
        minor = b % 4 === 2;
      const match = chordNames[b % Math.max(1, chordNames.length)]?.match(
        /^([A-G])([#b]?)(m?)(?:7)?$/,
      );
      if (match) {
        root =
          (chroma[match[1]] +
            (match[2] === "#" ? 1 : match[2] === "b" ? -1 : 0) +
            12) %
          12;
        minor = match[3] === "m";
      } else if (p.minor) {
        root = p.tonic + [0, 5, 7, 3][b % 4];
        minor = b % 4 < 2;
      }
      root = ((root % 12) + 12) % 12;
      const chord = [48 + root, 48 + root + (minor ? 3 : 4), 48 + root + 7];
      const start = b * win.beats_per_bar,
        step = win.beats_per_bar / 8;
      for (let i = 0; i < 8; i++)
        acc.push(
          n(
            chord[[0, 2, 1, 2][i % 4]],
            start + i * step,
            step * 0.75,
            52 + (i % 2) * 4,
          ),
        );
      bass.push(n(36 + root, start, win.beats_per_bar * 0.9, 65));
      if (/鼓|节奏组/.test(input.requirements))
        for (let i = 0; i < 4; i++) {
          drums.push(
            n(i % 2 ? 38 : 36, start + (i * win.beats_per_bar) / 4, 0.125, 70),
          );
          drums.push(n(42, start + (i * win.beats_per_bar) / 4, 0.125, 46));
        }
    }
    operation("和弦伴奏", "accompaniment", "epiano", acc);
    operation("贝斯", "bass", "bass", bass);
    if (drums.length) operation("鼓组", "drums", "drums", drums);
  }
  const plan = {
    summary:
      "规则演示：按项目和弦、选中旋律和任务生成多轨建议。不是 AI，也不会完整理解自然语言风格。",
    operations: ops,
  };
  return validatePlan(plan, input);
}
