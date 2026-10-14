import { validateNotes, exportMidi } from "./core.js";

export function validateInput(input) {
  if (!input || typeof input !== "object" || Array.isArray(input))
    throw Error("请求必须是对象");
  const {
    notes,
    tempo,
    numerator,
    denominator,
    bars,
    tonic,
    minor,
    requirements = "",
  } = input;
  validateNotes(notes);
  if (!notes.length || notes.length > 1000)
    throw Error("续写输入须包含 1–1000 个音符");
  if (!Number.isFinite(tempo) || tempo < 20 || tempo > 300)
    throw Error("速度须为 20–300 BPM");
  if (
    !Number.isInteger(numerator) ||
    numerator < 1 ||
    numerator > 16 ||
    ![2, 4, 8, 16].includes(denominator)
  )
    throw Error("拍号无效");
  if (!Number.isInteger(bars) || bars < 1 || bars > 8)
    throw Error("续写小节数须为 1–8");
  if (
    !Number.isInteger(tonic) ||
    tonic < 0 ||
    tonic > 11 ||
    typeof minor !== "boolean"
  )
    throw Error("调性无效");
  if (typeof requirements !== "string" || requirements.length > 2000)
    throw Error("音乐要求须为不超过 2000 字的文字");
  const clean = notes.map(
    ({ pitch, start_beat, duration_beats, velocity }) => ({
      pitch,
      start_beat,
      duration_beats,
      velocity,
    }),
  );
  exportMidi(clean, { tempo, numerator, denominator, tonic, minor });
  return {
    notes: clean,
    tempo,
    numerator,
    denominator,
    bars,
    tonic,
    minor,
    requirements,
  };
}

export function continuationWindow(input) {
  const beatsPerBar = (input.numerator * 4) / input.denominator;
  const last = Math.max(
    ...input.notes.map((n) => n.start_beat + n.duration_beats),
  );
  const start = Math.ceil((last - 1e-8) / beatsPerBar) * beatsPerBar;
  return {
    start_beat: start,
    end_beat: start + input.bars * beatsPerBar,
    beats_per_bar: beatsPerBar,
  };
}

export function validateContinuation(result, input) {
  if (
    !result ||
    Array.isArray(result) ||
    typeof result !== "object" ||
    Object.keys(result).length !== 1 ||
    !Array.isArray(result.notes)
  )
    throw Error("结果必须为仅包含 notes 数组的 JSON 对象");
  if (!result.notes.length || result.notes.length > 512)
    throw Error("生成结果须包含 1–512 个音符");
  const fields = ["pitch", "start_beat", "duration_beats", "velocity"];
  for (const n of result.notes) {
    if (
      !n ||
      typeof n !== "object" ||
      Array.isArray(n) ||
      Object.keys(n).length !== 4 ||
      !fields.every((f) => Object.hasOwn(n, f))
    )
      throw Error(
        "每个音符须且仅须包含 pitch、start_beat、duration_beats、velocity",
      );
  }
  validateNotes(result.notes);
  const window = continuationWindow(input);
  const sorted = [...result.notes].sort((a, b) => a.start_beat - b.start_beat);
  let previousEnd = window.start_beat;
  for (const n of sorted) {
    if (
      n.start_beat < window.start_beat - 1e-8 ||
      n.start_beat + n.duration_beats > window.end_beat + 1e-8
    )
      throw Error(
        `新增音符必须位于 ${window.start_beat}–${window.end_beat} 拍内`,
      );
    if (n.start_beat < previousEnd - 1e-8)
      throw Error("生成的旋律音符不能重叠（单声部）");
    previousEnd = n.start_beat + n.duration_beats;
    if (
      Math.abs(n.start_beat * 960 - Math.round(n.start_beat * 960)) > 1e-6 ||
      Math.abs(n.duration_beats * 960 - Math.round(n.duration_beats * 960)) >
        1e-6
    )
      throw Error("生成音符时间须对齐 1/960 拍 MIDI 精度，建议使用 1/4 拍网格");
  }
  validateNotes([...input.notes, ...sorted]);
  exportMidi(sorted, input);
  return sorted;
}
