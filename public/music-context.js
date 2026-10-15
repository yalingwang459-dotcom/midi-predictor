import { validateNotes } from "./core.js";
export const ROLES = {
  melody: "主旋律",
  counter: "对旋律",
  accompaniment: "和弦伴奏",
  bass: "贝斯",
  drums: "鼓组",
};
export const STYLES = {
  lyrical: "抒情",
  pop: "流行",
  ambient: "氛围",
  jazz: "爵士",
  folk: "民谣",
  electronic: "电子",
  cinematic: "影视",
};
export const DENSITIES = {
  sparse: "留白较多",
  balanced: "适中",
  active: "更活跃",
};
export function normalizeVoices(voices = []) {
  if (!Array.isArray(voices) || voices.length > 15)
    throw Error("声部上下文最多15条轨道");
  let total = 0;
  const ids = new Set();
  return voices.map((v) => {
    if (
      !v ||
      typeof v.id !== "string" ||
      v.id.length > 100 ||
      ids.has(v.id) ||
      !Object.hasOwn(ROLES, v.role) ||
      typeof v.name !== "string" ||
      v.name.length > 60
    )
      throw Error("声部上下文格式无效");
    ids.add(v.id);
    validateNotes(v.notes);
    if (v.notes.length > 64) throw Error("单声部上下文过长");
    total += v.notes.length;
    if (total > 192) throw Error("声部上下文音符总数超过192");
    return {
      id: v.id,
      name: v.name,
      role: v.role,
      notes: v.notes
        .map(({ pitch, start_beat, duration_beats, velocity }) => ({
          pitch,
          start_beat,
          duration_beats,
          velocity,
        }))
        .sort((a, b) => a.start_beat - b.start_beat || a.pitch - b.pitch),
    };
  });
}
export function voicesNear(project, selectedId, start, end) {
  let remaining = 192;
  const bar = (project.numerator * 4) / project.denominator;
  return project.tracks
    .filter((t) => t.id !== selectedId && t.notes.length)
    .map((t) => {
      const relevant = t.notes
        .filter(
          (n) =>
            n.start_beat + n.duration_beats > Math.max(0, start - 2 * bar) &&
            n.start_beat < end,
        )
        .sort(
          (a, b) =>
            Math.abs(a.start_beat - start) - Math.abs(b.start_beat - start),
        );
      const notes = relevant.slice(0, Math.min(64, remaining));
      remaining -= notes.length;
      return { id: t.id, name: t.name, role: t.role, notes };
    })
    .filter((v) => v.notes.length);
}
export function assessCandidates(candidates, input) {
  const prior = input.notes.at(-1),
    range = {
      melody: [55, 88],
      counter: [48, 84],
      accompaniment: [45, 79],
      bass: [28, 55],
      drums: [35, 81],
    }[input.role || "melody"];
  const assessments = candidates.map((n, index) => {
    const reasons = [];
    let cost = 0;
    const jump = Math.abs(n.pitch - prior.pitch);
    if (jump > 7) {
      cost += (jump - 7) * 0.12;
      reasons.push("较大跳进");
    } else reasons.push("衔接较近");
    if (n.pitch < range[0] || n.pitch > range[1]) {
      cost += 0.7;
      reasons.push("超出常见声部音域");
    }
    const heard = (input.voices || [])
      .filter((v) => v.role !== "drums")
      .flatMap((v) =>
        v.notes
          .filter(
            (o) =>
              o.start_beat < n.start_beat + n.duration_beats &&
              o.start_beat + o.duration_beats > n.start_beat,
          )
          .map((o) => ({ note: o, role: v.role })),
      );
    const clashes = heard.filter((o) =>
      [1, 11].includes(Math.abs(o.note.pitch - n.pitch) % 12),
    );
    if (clashes.length) {
      cost += clashes.length * (input.style === "jazz" ? 0.12 : 0.6);
      reasons.push("与同期声部有半音碰撞");
    } else if (heard.length) reasons.push("同期声部未见半音碰撞");
    if (
      input.role === "bass" &&
      heard.some((o) => o.role === "melody" && n.pitch >= o.note.pitch)
    ) {
      cost += 1;
      reasons.push("贝斯高于旋律");
    }
    return {
      note: n,
      source_index: index,
      heuristic_cost: cost,
      reasons,
      method: "规则重排，不是模型概率",
    };
  });
  // Do not invent or modify model notes. Only reorder the model's original candidates.
  return assessments.sort(
    (a, b) =>
      a.heuristic_cost - b.heuristic_cost || a.source_index - b.source_index,
  );
}
export function balancedMix(project) {
  const p = structuredClone(project);
  for (const t of p.tracks) {
    t.volume = {
      melody: 0.78,
      counter: 0.5,
      accompaniment: 0.38,
      bass: 0.5,
      drums: 0.4,
    }[t.role];
    t.pan =
      t.role === "counter"
        ? 0.25
        : t.role === "accompaniment"
          ? t.instrument === "strings"
            ? 0.25
            : -0.2
          : 0;
  }
  return p;
}
