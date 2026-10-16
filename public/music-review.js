import { applyPlan } from "./project.js";
import { extractMotifs, rhythmCells } from "./music-analysis.js";
const pc = (n) => ((n % 12) + 12) % 12;
const rounded = (n) => Math.round(n * 1000) / 1000;
const ordered = (notes) =>
  [...notes].sort((a, b) => a.start_beat - b.start_beat || a.pitch - b.pitch);
const overlap = (a, b) =>
  Math.max(
    0,
    Math.min(a.start_beat + a.duration_beats, b.start_beat + b.duration_beats) -
      Math.max(a.start_beat, b.start_beat),
  );
export function reviewMusic(plan, input) {
  const result = applyPlan(input.project, plan),
    bar = (input.project.numerator * 4) / input.project.denominator;
  const generated = plan.operations.flatMap((o) =>
      o.notes.map((n) => ({ ...n, role: o.role })),
    ),
    lead = ordered(generated.filter((n) => n.role === "melody"));
  const originals = input.project.tracks
    .filter((t) => t.role === "melody")
    .flatMap((t) => t.notes);
  const reference = extractMotifs(originals),
    rhythms = rhythmCells(originals, bar);
  const intervals = lead.slice(1).map((n, i) => n.pitch - lead[i].pitch);
  let motifMatches = 0,
    rhythmMatches = 0;
  const signatures = [
    ...reference.repeated,
    ...(reference.seed ? [reference.seed] : []),
  ];
  for (const motif of signatures)
    for (let i = 0; i + motif.intervals.length < lead.length; i++) {
      if (
        motif.intervals.every(
          (v, k) => lead[i + k + 1].pitch - lead[i + k].pitch === v,
        )
      )
        motifMatches++;
    }
  const cells = rhythmCells(lead, bar);
  for (const cell of cells)
    if (
      rhythms.some(
        (r) => JSON.stringify(r.events) === JSON.stringify(cell.events),
      )
    )
      rhythmMatches += cell.bars.length;
  const heardLead = result.tracks
    .filter((t) => t.role === "melody")
    .flatMap((t) => t.notes);
  const accompaniment = generated.filter((n) =>
    ["accompaniment", "counter"].includes(n.role),
  );
  let allOverlap = 0,
    longClash = 0;
  for (const a of accompaniment)
    for (const b of heardLead) {
      const duration = overlap(a, b);
      allOverlap += duration;
      const gap = Math.abs(a.pitch - b.pitch);
      if (duration >= 0.75 && [1, 13].includes(gap)) longClash += duration;
    }
  const issues = [];
  const add = (code, message) => issues.push({ code, message });
  if (
    lead.length >= 4 &&
    originals.length >= 4 &&
    !motifMatches &&
    !rhythmMatches
  )
    add(
      "motif_not_reused",
      "未发现与原旋律精确匹配的短音程动机或节奏单元；可能有较大变化，也可能没有延续原主题",
    );
  const large = intervals.filter((n) => Math.abs(n) > 7).length;
  if (intervals.length >= 4 && large / intervals.length > 0.35)
    add("frequent_leaps", "生成旋律的大跳比例较高，请试听连贯性");
  if (lead.length >= 6 && new Set(lead.map((n) => n.pitch)).size < 2)
    add("static_melody", "生成旋律几乎只有同一个音高，可能缺少发展");
  const clashRatio = allOverlap ? longClash / allOverlap : 0;
  if (longClash >= 1)
    add(
      "sustained_clashes",
      "伴奏/副旋律与主旋律存在持续的小二度或小九度碰撞，请试听是否有意使用",
    );
  const harmony = generated.filter((n) => n.role === "accompaniment");
  if (harmony.length && new Set(harmony.map((n) => pc(n.pitch))).size < 2)
    add("single_pitch_harmony", "和声声部仅有一个音级，可能没有提供和声支持");
  // These observations describe repetition, not aesthetic failures: minimal
  // music may deliberately use equal durations, dynamics and repeated bars.
  for (const operation of plan.operations) {
    const notes = ordered(operation.notes);
    if (notes.length < 8 || operation.role === "drums") continue;
    const velocities = notes.map(n => n.velocity);
    if (Math.max(...velocities) - Math.min(...velocities) <= 4)
      add("flat_dynamics", `${operation.name}的生成力度几乎相同，可能缺少乐句强弱；可对比乐句演奏，但演奏处理不能修复作曲`);
    const starts = [...new Set(notes.map(n => rounded(n.start_beat)))];
    const gaps = starts.slice(1).map((t, i) => rounded(t - starts[i]));
    if (gaps.length >= 7 && new Set(gaps).size === 1 && new Set(notes.map(n => rounded(n.duration_beats))).size === 1)
      add("uniform_rhythm", `${operation.name}连续使用等间隔、等时值音符；请确认是否符合目标风格，而非缺少节奏发展`);
    if (operation.role === "accompaniment") {
      const cells = new Map();
      for (const n of notes) {
        const index = Math.floor((n.start_beat + 1e-6) / bar);
        if (!cells.has(index)) cells.set(index, []);
        cells.get(index).push([rounded(n.start_beat - index * bar), n.pitch, rounded(n.duration_beats)]);
      }
      const signatures = [...cells.values()].map(cell => JSON.stringify(cell));
      if (signatures.length >= 4 && new Set(signatures).size === 1)
        add("unchanged_accompaniment", `${operation.name}至少四小节的音高和节奏完全相同；可能是有意的固定音型，也可能缺少和声或织体发展`);
    }
  }
  const drums = generated.filter((n) => n.role === "drums"),
    bars = input.window
      ? (input.window.end_beat - input.window.start_beat) / bar
      : 1;
  if (
    (input.scene === "study" || input.style === "ambient") &&
    drums.length / Math.max(1, bars) > 8
  )
    add("busy_quiet_scene", "安静场景中的鼓点较密，可能干扰主体或旁白");
  const offbeats = lead.filter(
    (n) => Math.abs(n.start_beat - Math.round(n.start_beat)) > 1e-6,
  ).length;
  const last = lead.at(-1),
    ending = input.analysis?.harmony.at(-1);
  return {
    method: "可解释的音符关系统计；不是审美评分、风格识别或好听概率",
    target: { scene: input.scene, style: input.style, recognized_style: null },
    metrics: {
      generated_notes: generated.length,
      generated_parts: plan.operations.length,
      melody_interval_motif_matches: motifMatches,
      melody_rhythm_cell_matches: rhythmMatches,
      large_leap_ratio: intervals.length
        ? rounded(large / intervals.length)
        : null,
      melody_offbeat_ratio: lead.length
        ? rounded(offbeats / lead.length)
        : null,
      sustained_close_clash_pair_beats: rounded(longClash),
      sustained_close_clash_ratio: rounded(clashRatio),
      harmony_distinct_pitch_classes: new Set(harmony.map((n) => pc(n.pitch)))
        .size,
      drum_onsets_per_bar: rounded(drums.length / Math.max(1, bars)),
      ending_on_planned_chord:
        last && ending?.chord
          ? ending.chord.pitch_classes.includes(pc(last.pitch))
          : null,
    },
    issues,
    blocking_errors: [
      ...(harmony.length &&
      new Set(harmony.map((n) => pc(n.pitch))).size < 2 &&
      input.style !== "ambient"
        ? ["和声声部只有一个音级，未提供足够和声支持"]
        : []),
      ...(longClash >= 4 && clashRatio > (input.style === "jazz" ? 0.85 : 0.65)
        ? ["伴奏与旋律大部分重叠时间出现持续半音/小九度冲突"]
        : []),
    ],
  };
}
