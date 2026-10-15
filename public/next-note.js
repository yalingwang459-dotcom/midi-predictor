import { estimateKey, extractMotifs } from "./music-analysis.js";
import { normalizeVoices, STYLES, DENSITIES, ROLES } from "./music-context.js";
import { validateNotes } from "./core.js";
export const NEXT_SCHEMA = {
  type: "object",
  additionalProperties: false,
  required: ["events"],
  properties: {
    events: {
      type: "array",
      minItems: 1,
      maxItems: 3,
      items: {
        type: "object",
        additionalProperties: false,
        required: ["pitch", "gap_ticks", "duration_ticks", "velocity"],
        properties: {
          pitch: { type: "integer", minimum: 0, maximum: 127 },
          gap_ticks: { type: "integer", minimum: 0, maximum: 1920 },
          duration_ticks: { type: "integer", minimum: 60, maximum: 3840 },
          velocity: { type: "integer", minimum: 1, maximum: 127 },
        },
      },
    },
  },
};
export function nextInput(value) {
  if (
    !value ||
    !Array.isArray(value.notes) ||
    !value.notes.length ||
    value.notes.length > 1000
  )
    throw Error("请先输入 1–1000 个旋律音符");
  validateNotes(value.notes);
  const {
    tempo = 80,
    numerator = 4,
    denominator = 4,
    tonic = null,
    minor = false,
    chords = "",
    role = "melody",
    style = "lyrical",
    density = "balanced",
    variation = 0,
  } = value;
  if (
    !Number.isFinite(tempo) ||
    tempo < 20 ||
    tempo > 300 ||
    !Number.isInteger(numerator) ||
    numerator < 1 ||
    numerator > 16 ||
    ![2, 4, 8, 16].includes(denominator)
  )
    throw Error("速度或拍号无效");
  if (
    (tonic !== null && (!Number.isInteger(tonic) || tonic < 0 || tonic > 11)) ||
    typeof minor !== "boolean" ||
    typeof chords !== "string" ||
    chords.length > 500
  )
    throw Error("调性或和弦条件无效");
  if (
    !Object.hasOwn(ROLES, role) ||
    !Object.hasOwn(STYLES, style) ||
    !Object.hasOwn(DENSITIES, density)
  )
    throw Error("声部角色、风格或密度无效");
  if (!Number.isInteger(variation) || variation < 0 || variation > 10000)
    throw Error("候选变体编号无效");
  const voices = normalizeVoices(value.voices ?? []);
  const notes = value.notes
    .map(({ pitch, start_beat, duration_beats, velocity }) => ({
      pitch,
      start_beat,
      duration_beats,
      velocity,
    }))
    .sort((a, b) => a.start_beat - b.start_beat || a.pitch - b.pitch);
  const context = value.context ?? [];
  if (!Array.isArray(context) || context.length > 128)
    throw Error("其他声部上下文过长");
  validateNotes(context);
  return {
    notes,
    tempo,
    numerator,
    denominator,
    tonic,
    minor,
    chords,
    context,
    voices,
    role,
    style,
    density,
    variation,
  };
}
export function decodeCandidates(result, input) {
  if (
    !result ||
    typeof result !== "object" ||
    Object.keys(result).length !== 1 ||
    !Array.isArray(result.events) ||
    result.events.length < 1 ||
    result.events.length > 3
  )
    throw Error("模型须返回 1–3 个下一音符候选");
  const end = Math.max(
      ...input.notes.map((n) => n.start_beat + n.duration_beats),
    ),
    anchor = Math.ceil((end - 1e-8) * 960);
  const seen = new Set(),
    notes = [];
  for (const e of result.events) {
    if (
      !e ||
      Object.keys(e).length !== 4 ||
      !["pitch", "gap_ticks", "duration_ticks", "velocity"].every((k) =>
        Number.isInteger(e[k]),
      )
    )
      throw Error("模型音符字段必须为整数");
    if (
      e.pitch < 0 ||
      e.pitch > 127 ||
      e.gap_ticks < 0 ||
      e.gap_ticks > 1920 ||
      e.duration_ticks < 60 ||
      e.duration_ticks > 3840 ||
      e.velocity < 1 ||
      e.velocity > 127
    )
      throw Error("模型候选超出音符范围或时值范围");
    const n = {
      pitch: e.pitch,
      start_beat: (anchor + e.gap_ticks) / 960,
      duration_beats: e.duration_ticks / 960,
      velocity: e.velocity,
    };
    validateNotes([...input.notes, n]);
    const key = JSON.stringify(n);
    if (!seen.has(key)) {
      seen.add(key);
      notes.push(n);
    }
  }
  return notes;
}
export function appendCandidate(input, note) {
  return { ...input, notes: [...input.notes, note] };
}
export function promptForNext(input) {
  let budget = 48;
  const voices = input.voices
    .map((v) => {
      const count = Math.min(12, budget, v.notes.length);
      budget -= count;
      return {
        name: v.name,
        role: v.role,
        events: count
          ? v.notes
              .slice(-count)
              .map((n) => [
                n.pitch,
                Math.round(n.start_beat * 960),
                Math.round(n.duration_beats * 960),
              ])
          : [],
      };
    })
    .filter((v) => v.events.length);
  const keyEvidence = estimateKey(
    input.notes,
    {
      numerator: input.numerator,
      denominator: input.denominator,
      tonic: input.tonic ?? 0,
      minor: input.minor ?? false,
    },
    input.tonic === null ? null : [input.tonic, input.minor],
  );
  const motifEvidence = extractMotifs(input.notes);
  // A stable instruction prefix helps runtimes that support automatic prefix caching.
  const instructions =
    "Predict the NEXT melody note from MIDI history. Return up to 3 alternative events, NOT a sequence. Follow rhythm and motif. Chords/key are optional, do not require them. Units: quarter beat = 960 ticks. gap_ticks is rest AFTER latest note end. Output only JSON matching the schema. Respect voice roles and simultaneous voices: bass below melody, accompaniment does not double or mask lead, countervoices leave rhythmic room. Avoid persistent close semitone collisions unless jazz style. Do not require chords. Explicit key/chords override inferred key hypotheses. No explanations or thinking.";
  return (
    instructions +
    "\n" +
    JSON.stringify({
      music_evidence: {
        key_candidates: keyEvidence.candidates.slice(0, 2).map((k) => k.name),
        key_uncertain: keyEvidence.ambiguous,
        motif: motifEvidence.repeated[0] || motifEvidence.seed,
        method:
          "rule estimates, not model probabilities; preserve rhythmic motif",
      },
      melodic_features: {
        intervals: input.notes
          .slice(-12)
          .slice(1)
          .map((n, i) => n.pitch - input.notes.slice(-12)[i].pitch),
        durations_ticks: input.notes
          .slice(-12)
          .map((n) => Math.round(n.duration_beats * 960)),
        range: [
          Math.min(...input.notes.slice(-32).map((n) => n.pitch)),
          Math.max(...input.notes.slice(-32).map((n) => n.pitch)),
        ],
      },
      role: input.role,
      style: input.style,
      density: input.density,
      voices,
      meter: [input.numerator, input.denominator],
      bpm: input.tempo,
      key: input.tonic === null ? null : [input.tonic, input.minor],
      chords: input.chords || null,
      other: input.context
        .slice(-32)
        .map((n) => [
          n.pitch,
          Math.round(n.start_beat * 960),
          Math.round(n.duration_beats * 960),
        ]),
      history: input.notes
        .slice(-32)
        .map((n) => [
          n.pitch,
          Math.round(n.start_beat * 960),
          Math.round(n.duration_beats * 960),
          n.velocity,
        ]),
    })
  );
}
