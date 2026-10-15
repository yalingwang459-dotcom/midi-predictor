// Deterministic test responses only. Never used by the application's generation path.
export function ensembleFixture(input) {
  const bar = (input.project.numerator * 4) / input.project.denominator;
  const note = (pitch, start_beat, duration_beats, velocity = 70) => ({
    pitch,
    start_beat,
    duration_beats,
    velocity,
  });
  return {
    summary: "测试模拟：主题、变化、结尾，多声部完整",
    operations: input.requirements.map((r, i) => {
      const notes = [];
      for (let start = r.start_beat; start < r.end_beat; start += bar) {
        if (r.role === "accompaniment")
          notes.push(
            ...[48, 52, 55].map((p) => note(p, start, Math.min(bar, 2), 55)),
          );
        else if (r.role === "drums")
          notes.push(
            note(36, start, 0.25, 45),
            note(42, start + bar / 2, 0.25, 40),
          );
        else if (r.role === "bass")
          notes.push(
            note(36, start, bar / 2, 60),
            note(43, start + bar / 2, bar / 2, 60),
          );
        else if (r.role === "counter")
          notes.push(
            note(72, start + 0.5, 0.5, 60),
            note(76, start + bar / 2 + 0.5, 0.5, 60),
          );
        else
          notes.push(
            note(64, start, bar / 2, 85),
            note(67, start + bar / 2, bar / 2, 85),
          );
      }
      return {
        action: r.action,
        target_track_id: r.target_track_id,
        name: r.target_track_id
          ? input.project.tracks.find((t) => t.id === r.target_track_id).name
          : `测试${r.role}${i}`,
        instrument: r.instrument,
        role: r.role,
        notes,
      };
    }),
  };
}

export function compactFixture(input, plan = ensembleFixture(input)) {
  return {
    summary: plan.summary,
    parts: plan.operations.map((op, i) => ({
      part_id: `part_${i}`,
      notes: op.notes.map((n) => ({
        p: n.pitch,
        t: n.start_beat - input.requirements[i].start_beat,
        d: n.duration_beats,
        v: n.velocity,
      })),
    })),
  };
}
