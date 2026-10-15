// Transparent musical heuristics. No learned classifier, probabilities or audio style recognition.
const PC = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
const PROFILES = {
  major: [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
  ],
  minor: [
    6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
  ],
};
const round = (n) => Math.round(n * 1000) / 1000;
const pc = (n) => ((n % 12) + 12) % 12;
const overlap = (n, a, b) =>
  Math.max(
    0,
    Math.min(b, n.start_beat + n.duration_beats) - Math.max(a, n.start_beat),
  );
const sorted = (notes) =>
  [...notes].sort((a, b) => a.start_beat - b.start_beat || a.pitch - b.pitch);
export function metricalWeight(beat, project) {
  const bar = (project.numerator * 4) / project.denominator,
    phase = ((beat % bar) + bar) % bar;
  if (phase < 1e-6 || bar - phase < 1e-6) return 1.6;
  const pulse =
    project.denominator === 8 && project.numerator % 3 === 0 ? 1.5 : 1;
  return Math.abs(phase / pulse - Math.round(phase / pulse)) < 1e-6
    ? 1.15
    : 0.8;
}
function correlation(a, b) {
  const ma = a.reduce((s, v) => s + v, 0) / 12,
    mb = b.reduce((s, v) => s + v, 0) / 12;
  const numerator = a.reduce((s, v, i) => s + (v - ma) * (b[i] - mb), 0);
  const denominator = Math.sqrt(
    a.reduce((s, v) => s + (v - ma) ** 2, 0) *
      b.reduce((s, v) => s + (v - mb) ** 2, 0),
  );
  return denominator ? numerator / denominator : 0;
}
export function estimateKey(notes, project, condition = null) {
  const histogram = Array(12).fill(0);
  for (const n of notes)
    histogram[pc(n.pitch)] +=
      Math.min(n.duration_beats, 4) * metricalWeight(n.start_beat, project);
  const candidates = [];
  for (let tonic = 0; tonic < 12; tonic++)
    for (const [mode, profile] of Object.entries(PROFILES)) {
      const rotated = Array.from(
        { length: 12 },
        (_, pitch) => profile[pc(pitch - tonic)],
      );
      candidates.push({
        tonic,
        minor: mode === "minor",
        name: PC[tonic] + (mode === "minor" ? "小调" : "大调"),
        profile_similarity: round(correlation(histogram, rotated)),
      });
    }
  candidates.sort(
    (a, b) => b.profile_similarity - a.profile_similarity || a.tonic - b.tonic,
  );
  const distinct = histogram.filter((x) => x > 0).length,
    hasEvidence = notes.length > 0;
  const chosen = condition
    ? {
        tonic: condition[0],
        minor: condition[1],
        name: PC[condition[0]] + (condition[1] ? "小调" : "大调"),
      }
    : hasEvidence
      ? candidates[0]
      : {
          tonic: project.tonic,
          minor: project.minor,
          name: PC[project.tonic] + (project.minor ? "小调" : "大调"),
        };
  return {
    chosen,
    source: condition
      ? "user"
      : hasEvidence
        ? "pitch_class_profile"
        : "project_starting_point",
    ambiguous:
      !condition &&
      (!hasEvidence ||
        distinct < 4 ||
        notes.length < 6 ||
        candidates[0].profile_similarity - candidates[1].profile_similarity <
          0.04),
    candidates: hasEvidence ? candidates.slice(0, 3) : [],
    pitch_class_weights: histogram.map(round),
    method: "时值与节拍加权的音级轮廓相似度；不是概率，不识别风格，未处理转调",
  };
}
function motifSignature(notes) {
  const first = notes[0];
  return {
    intervals: notes.slice(1).map((n, i) => n.pitch - notes[i].pitch),
    onsets: notes.map((n) => round(n.start_beat - first.start_beat)),
    durations: notes.map((n) => round(n.duration_beats)),
  };
}
export function extractMotifs(notes) {
  const events = sorted(notes).slice(-96),
    groups = new Map();
  for (let i = 0; i + 3 <= events.length; i++) {
    const slice = events.slice(i, i + 4);
    if (slice.length < 3) continue;
    const sig = motifSignature(slice),
      key = JSON.stringify(sig);
    if (!groups.has(key))
      groups.set(key, {
        ...sig,
        source_pitch: slice[0].pitch,
        occurrences: [],
      });
    groups.get(key).occurrences.push(slice[0].start_beat);
  }
  const repeated = [...groups.values()]
    .filter((m) => m.occurrences.length > 1)
    .sort((a, b) => b.occurrences.length - a.occurrences.length);
  return {
    repeated: repeated.slice(0, 3),
    seed: events.length
      ? motifSignature(events.slice(-Math.min(4, events.length)))
      : null,
    method:
      "音程序列、相对起点与时值的精确重复检测，可识别整体移调；不是乐句语义识别",
  };
}
export function rhythmCells(notes, bar) {
  const cells = new Map();
  for (const n of sorted(notes)) {
    const index = Math.floor(n.start_beat / bar + 1e-8);
    if (!cells.has(index)) cells.set(index, []);
    cells
      .get(index)
      .push([round(n.start_beat - index * bar), round(n.duration_beats)]);
  }
  const groups = new Map();
  for (const [index, events] of cells) {
    const key = JSON.stringify(events);
    if (!groups.has(key)) groups.set(key, { events, bars: [] });
    groups.get(key).bars.push(index + 1);
  }
  return [...groups.values()]
    .sort((a, b) => b.bars.length - a.bars.length)
    .slice(0, 4);
}
function chord(root, quality, tones, bass = null) {
  return {
    root,
    quality,
    label:
      PC[root] +
      quality +
      (bass !== null && bass !== root ? "/" + PC[bass] : ""),
    pitch_classes: tones.map((n) => pc(n + root)),
    bass_pc: bass ?? root,
  };
}
export function parseChord(text) {
  const match =
    /^([A-G])([#b♯♭]?)(maj7|m7b5|m7|m|7|dim|sus2|sus4)?(?:\/([A-G])([#b♯♭]?))?$/.exec(
      text.trim(),
    );
  if (!match)
    throw Error(
      `和弦“${text}”暂不支持，请使用 C、Am、G7、Dm7、Cmaj7 或 C/G 等写法`,
    );
  const roots = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 },
    acc = { "": 0, "#": 1, "♯": 1, b: -1, "♭": -1 };
  const root = pc(roots[match[1]] + acc[match[2]]),
    quality = match[3] || "",
    bass = match[4] ? pc(roots[match[4]] + acc[match[5]]) : null;
  return chord(
    root,
    quality,
    {
      "": [0, 4, 7],
      m: [0, 3, 7],
      7: [0, 4, 7, 10],
      m7: [0, 3, 7, 10],
      m7b5: [0, 3, 6, 10],
      maj7: [0, 4, 7, 11],
      dim: [0, 3, 6],
      sus2: [0, 2, 7],
      sus4: [0, 5, 7],
    }[quality],
    bass,
  );
}
function vocabulary(key, jazz) {
  const scale = key.minor ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11];
  const options = [];
  for (let degree = 0; degree < 7; degree++) {
    const root = pc(key.tonic + scale[degree]);
    const tones = [0, 2, 4].map((i) =>
      pc(scale[(degree + i) % 7] - scale[degree]),
    );
    const quality = tones[1] === 4 ? "" : tones[2] === 6 ? "dim" : "m";
    options.push(chord(root, quality, tones));
    if (jazz) {
      const seventh = pc(scale[(degree + 6) % 7] - scale[degree]);
      options.push(
        chord(
          root,
          quality === "dim"
            ? "m7b5"
            : quality === "m"
              ? "m7"
              : seventh === 11
                ? "maj7"
                : "7",
          [...tones, seventh],
        ),
      );
    }
  }
  return options;
}
function harmonicFit(notes, a, b, c, project) {
  let weight = 0,
    support = 0;
  for (const n of notes) {
    const w = overlap(n, a, b) * metricalWeight(n.start_beat, project);
    weight += w;
    support += w * (c.pitch_classes.includes(pc(n.pitch)) ? 1 : -0.45);
  }
  return weight ? support / weight : 0;
}
const distance = (a, b) => Math.min(pc(a - b), pc(b - a));
function transition(a, b) {
  // Pitch-class voice-leading cost, not a prescribed chord progression.
  return (
    (a.pitch_classes.reduce(
      (s, p) => s + Math.min(...b.pitch_classes.map((q) => distance(p, q))),
      0,
    ) /
      a.pitch_classes.length) *
      0.035 +
    (a.root === b.root && a.quality === b.quality ? 0 : 0.06)
  );
}
export function planHarmony(
  notes,
  project,
  window,
  key,
  chordsText = "",
  style = "lyrical",
  supportNotes = [],
) {
  const bar = (project.numerator * 4) / project.denominator,
    count = Math.ceil((window.end_beat - window.start_beat) / bar);
  const explicit = chordsText.trim()
    ? chordsText
        .split(/\s*\|\s*/)
        .map((s) => s.trim())
        .filter(Boolean)
        .map(parseChord)
    : null;
  if (chordsText.trim() && !explicit.length) throw Error("和弦进行为空");
  const pool = vocabulary(key.chosen, style === "jazz"),
    lastEnd = Math.max(0, ...notes.map((n) => n.start_beat + n.duration_beats));
  const historyBars = Math.min(count, Math.ceil(lastEnd / bar));
  const frames = Array.from({ length: count }, (_, i) => {
    const start = window.start_beat + i * bar,
      end = Math.min(start + bar, window.end_beat);
    let a = start,
      b = end,
      source = "melody_in_window";
    if (![...notes, ...supportNotes].some((n) => overlap(n, a, b) > 0)) {
      if (historyBars) {
        a = Math.max(
          0,
          (Math.ceil(lastEnd / bar) - historyBars + (i % historyBars)) * bar,
        );
        b = a + bar;
        source = "reference_phrase_hypothesis";
      } else source = "no_melody_evidence";
    }
    const evidence = notes.filter((n) => overlap(n, a, b) > 0),
      support = supportNotes.filter((n) => overlap(n, a, b) > 0);
    if (support.length && source === "melody_in_window")
      source = "known_parts_and_melody";
    return {
      start_beat: start,
      end_beat: end,
      evidence_window: [a, b],
      evidence_notes: evidence.length,
      support_notes: support.length,
      source,
      options: pool.map((c) => ({
        chord: c,
        fit: support.length
          ? (evidence.length
              ? 0.65 * harmonicFit(evidence, a, b, c, project)
              : 0) +
            0.35 * harmonicFit(support, a, b, c, project)
          : harmonicFit(evidence, a, b, c, project),
      })),
    };
  });
  if (explicit)
    return frames.map((f, i) => ({
      ...f,
      options: undefined,
      chord: explicit[Math.floor(f.start_beat / bar) % explicit.length],
      source: "user",
      alternatives: [],
      ambiguous: false,
    }));
  let costs = pool.map((c, j) => -frames[0].options[j].fit),
    paths = pool.map((_, j) => [j]);
  for (let i = 1; i < count; i++) {
    const next = [],
      nextPaths = [];
    for (let j = 0; j < pool.length; j++) {
      let best = Infinity,
        index = 0;
      for (let k = 0; k < pool.length; k++) {
        const value =
          costs[k] + transition(pool[k], pool[j]) - frames[i].options[j].fit;
        if (value < best) {
          best = value;
          index = k;
        }
      }
      next[j] = best;
      nextPaths[j] = [...paths[index], j];
    }
    costs = next;
    paths = nextPaths;
  }
  const best = costs.indexOf(Math.min(...costs));
  return frames.map((f, i) => {
    const ranking = [...f.options].sort((a, b) => b.fit - a.fit),
      selected = pool[paths[best][i]];
    return {
      ...f,
      options: undefined,
      chord: f.evidence_notes || f.support_notes ? selected : null,
      alternatives:
        f.evidence_notes || f.support_notes
          ? ranking
              .filter((c) => c.chord.label !== selected.label)
              .slice(0, 2)
              .map((c) => c.chord.label)
          : [],
      ambiguous:
        key.ambiguous ||
        !["melody_in_window", "known_parts_and_melody"].includes(f.source) ||
        ranking[0].fit - ranking[1].fit < 0.15,
      weighted_chord_tone_fit: round(
        harmonicFit(
          notes,
          f.evidence_window[0],
          f.evidence_window[1],
          selected,
          project,
        ),
      ),
    };
  });
}
export function analyzeMusic(input) {
  const p = input.project,
    bar = (p.numerator * 4) / p.denominator;
  const selected = p.tracks.find((t) => t.id === input.selected_track_id);
  const source =
    selected?.role === "melody"
      ? selected
      : p.tracks.find((t) => t.role === "melody" && t.notes.length);
  const notes = sorted(source?.notes || [])
    .filter((n) => n.start_beat < input.window.end_beat)
    .slice(-128);
  const support = p.tracks
    .filter((t) => ["accompaniment", "bass"].includes(t.role))
    .flatMap((t) => t.notes)
    .filter((n) => n.start_beat < input.window.end_beat)
    .slice(-256);
  const key = estimateKey(notes, p, input.key_condition),
    motifs = extractMotifs(notes),
    durations = notes.map((n) => n.duration_beats).sort((a, b) => a - b);
  const endings = [];
  for (let i = 0; i < notes.length; i++) {
    const end = notes[i].start_beat + notes[i].duration_beats,
      gap = notes[i + 1] ? notes[i + 1].start_beat - end : 0;
    if (
      gap >= 0.5 ||
      notes[i].duration_beats >=
        (durations[Math.floor(durations.length / 2)] || 1) * 1.5
    )
      endings.push({
        end_beat: round(end),
        reason: gap >= 0.5 ? "rest" : "held_note",
      });
  }
  return {
    version: "music-evidence-v1",
    source_track_id: source?.id || null,
    note_count: notes.length,
    support_note_count: support.length,
    key,
    motifs,
    rhythm_cells: rhythmCells(notes, bar),
    phrase_boundary_candidates: endings.slice(-8),
    harmony: planHarmony(
      notes,
      p,
      input.window,
      key,
      input.chords,
      input.style,
      support,
    ),
    warnings: [
      ...(!notes.length
        ? ["没有已有旋律；调性是工程起点，和声仅为创作假设"]
        : []),
      ...(key.ambiguous
        ? ["调性证据不足或候选接近；不能当作已识别的调性"]
        : []),
    ],
    method:
      "规则分析与动态规划的和声候选；无风格识别、无模型概率、不是预制和弦进行",
  };
}
export function planVoices(input, analysis) {
  const bar = (input.project.numerator * 4) / input.project.denominator;
  const quiet = input.scene === "study" || input.style === "ambient",
    active = input.scene === "game" || input.style === "electronic";
  return input.requirements.map((r, index) => ({
    part_id: `part_${index}`,
    role: r.role,
    instrument: r.instrument,
    start_beat: r.start_beat,
    end_beat: r.end_beat,
    interaction:
      r.role === "counter"
        ? "回答旋律的空隙，允许整小节休止，不逐音复制主旋律"
        : r.role === "bass"
          ? "支持和声根音/转位，留在主旋律下方，连接音短而有目的"
          : r.role === "drums"
            ? quiet
              ? "很轻、可留白，避免为填满小节而敲击"
              : "与低音互补，段落结尾少量变化"
            : r.role === "accompaniment"
              ? "为主旋律提供和声支持，避免同音域持续半音碰撞"
              : "保留种子动机，重复中有变化；乐句之间呼吸",
    texture:
      r.role === "accompaniment"
        ? ["strings", "pad"].includes(r.instrument)
          ? "长和弦/保持音，可跨小节"
          : r.instrument === "guitar"
            ? "分解或轻扫和弦，声部连接平滑"
            : "和弦与留白交替"
        : r.role,
    onset_range_per_bar: quiet ? [0, 3] : active ? [2, 10] : [1, 6],
    bars: analysis.harmony
      .filter((h) => h.start_beat < r.end_beat && h.end_beat > r.start_beat)
      .map((h, i, arr) => ({
        start_beat: h.start_beat,
        end_beat: h.end_beat,
        phrase_role:
          i === arr.length - 1
            ? "收束/循环"
            : i === 0
              ? "主题"
              : i >= Math.ceil(arr.length / 2)
                ? "变化"
                : "回应",
        chord_hint: h.chord,
        source: h.source,
        uncertain: h.ambiguous,
        allow_rest: r.role === "counter" || quiet,
      })),
    beats_per_bar: bar,
  }));
}
