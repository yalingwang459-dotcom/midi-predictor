// The LLM emits only pitches/times/dynamics. Trusted part metadata comes from the plan.
export function compactSchema(input) {
  return {
    type: "object",
    additionalProperties: false,
    required: ["summary", "parts"],
    properties: {
      summary: { type: "string" },
      parts: {
        type: "array",
        minItems: input.requirements.length,
        maxItems: input.requirements.length,
        items: {
          anyOf: input.requirements.map((r, i) => ({
            type: "object",
            additionalProperties: false,
            required: ["part_id", "notes"],
            properties: {
              part_id: { type: "string", enum: [`part_${i}`] },
              notes: {
                type: "array",
                minItems: r.role === "accompaniment" ? 2 : 1,
                maxItems: 256,
                items: {
                  type: "object",
                  additionalProperties: false,
                  required: ["p", "t", "d", "v"],
                  properties: {
                    p:
                      r.role === "drums"
                        ? { type: "integer", enum: [36, 38, 42, 46, 49, 51] }
                        : {
                            type: "integer",
                            minimum: r.role === "bass" ? 24 : 0,
                            maximum: r.role === "bass" ? 55 : 127,
                          },
                    t: {
                      type: "number",
                      minimum: 0,
                      maximum: r.end_beat - r.start_beat - 0.25,
                      multipleOf: 0.25,
                    },
                    d: {
                      type: "number",
                      minimum: 0.25,
                      maximum:
                        r.role === "drums" ? 1 : r.end_beat - r.start_beat,
                      multipleOf: 0.25,
                    },
                    v: { type: "integer", minimum: 1, maximum: 127 },
                  },
                },
              },
            },
          })),
        },
      },
    },
  };
}
export function decodeCompactPlan(value, input) {
  if (
    !value ||
    typeof value.summary !== "string" ||
    !Array.isArray(value.parts) ||
    value.parts.length !== input.requirements.length
  )
    throw Error("模型须返回全部 part_id 的音符，不能遗漏声部");
  const seen = new Set();
  const operations = value.parts.map((part) => {
    const index = input.requirements.findIndex(
      (_, i) => part?.part_id === `part_${i}`,
    );
    if (
      index < 0 ||
      seen.has(index) ||
      !Array.isArray(part.notes) ||
      part.notes.length > 256
    )
      throw Error("模型声部ID重复、未知或音符数量无效");
    seen.add(index);
    const spec = input.requirements[index],
      track = input.project.tracks.find((t) => t.id === spec.target_track_id);
    return {
      action: spec.action,
      target_track_id: spec.target_track_id,
      name:
        track?.name ||
        {
          accompaniment: "和声伴奏",
          bass: "低音",
          counter: "副旋律",
          drums: "节奏",
          melody: "主题旋律",
        }[spec.role],
      instrument: spec.instrument,
      role: spec.role,
      notes: part.notes.map((n) => {
        if (
          !n ||
          Object.keys(n).length !== 4 ||
          ![n.p, n.t, n.d, n.v].every(Number.isFinite)
        )
          throw Error("紧凑音符须包含 p、t、d、v 四个数值");
        return {
          pitch: n.p,
          start_beat: spec.start_beat + n.t,
          duration_beats: n.d,
          velocity: n.v,
        };
      }),
    };
  });
  operations.sort(
    (a, b) =>
      input.requirements.findIndex(
        (r) =>
          r.action === a.action &&
          r.target_track_id === a.target_track_id &&
          r.role === a.role,
      ) -
      input.requirements.findIndex(
        (r) =>
          r.action === b.action &&
          r.target_track_id === b.target_track_id &&
          r.role === b.role,
      ),
  );
  return { summary: value.summary, operations };
}
