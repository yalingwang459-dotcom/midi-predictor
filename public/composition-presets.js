// Scene, style and instrumentation are independent model conditions, not canned melodies.
export const SCENES = {
  everyday: {
    name: "日常 / 旅行",
    guide:
      "Light, memorable motif, forward motion, clear edit points and a loop-friendly ending. Keep accompaniment below the lead.",
  },
  study: {
    name: "学习 / 放松 BGM",
    guide:
      "Low distraction, sparse events, smooth voice leading, soft dynamics, no abrupt fills or climaxes. Very sparse quiet percussion; leave room for narration.",
  },
  story: {
    name: "剧情 / 情绪叙事",
    guide:
      "Develop an identifiable motif across an opening, response, variation and ending. Use register and dynamics for tension and release; countervoice answers instead of doubling.",
  },
  game: {
    name: "游戏 / 行动",
    guide:
      "Driving interlocking rhythm, clear bass pulse and memorable lead motif. Vary the second half and make the ending loop back smoothly.",
  },
  memory: {
    name: "纪念 / 情感表达",
    guide:
      "Warm lyrical call-and-response melody, restrained support, a small expressive rise in the second half and a resolved ending. Do not bury the melody.",
  },
};
export const PALETTES = {
  acoustic: {
    name: "原声：钢琴 / 吉他 / 贝斯",
    lead: "piano",
    harmony: "guitar",
    bass: "bass",
    counter: "flute",
    guide:
      "Piano or flute lead, nylon guitar harmony, acoustic bass, restrained percussion.",
  },
  chamber: {
    name: "室内乐：钢琴 / 弦乐 / 长笛",
    lead: "flute",
    harmony: "strings",
    bass: "bass",
    counter: "piano",
    guide:
      "Flute or piano lead, sustained strings harmony, acoustic bass, very soft percussion.",
  },
  electronic: {
    name: "电子：合成器 / 氛围 / 电钢琴",
    lead: "synth",
    harmony: "pad",
    bass: "bass",
    counter: "epiano",
    guide:
      "Synth lead, warm pad harmony, electric-piano countervoice, bass and electronic rhythm.",
  },
};
export const STYLE_GUIDES = {
  lyrical:
    "Lyrical: singable motif, mostly stepwise melody, clear harmonic resolution.",
  pop: "Pop: short memorable hooks, clear backbeat, economical harmony, develop the hook rather than random notes.",
  ambient:
    "Ambient: long evolving harmony, spacious melody and silence, soft attacks, minimal percussion.",
  jazz: "Jazz: syncopation, tasteful chord extensions and chromatic approaches resolving to chord tones, independent bass movement.",
  folk: "Folk: acoustic phrasing, simple singable motifs, alternating picked accompaniment and bass, natural cadence.",
  electronic:
    "Electronic: repeating rhythmic cells with variation, interlocking bass and percussion, spacious pad and contrasting lead.",
  cinematic:
    "Cinematic: motif development, controlled register expansion, harmonic tension and release, clear opening/variation/ending.",
};
export function compositionBrief(
  scene = "everyday",
  style = "lyrical",
  palette = "acoustic",
) {
  if (
    !Object.hasOwn(SCENES, scene) ||
    !Object.hasOwn(PALETTES, palette) ||
    !Object.hasOwn(STYLE_GUIDES, style)
  )
    throw Error("场景、风格或乐器组合无效");
  return {
    scene: SCENES[scene].guide,
    style: STYLE_GUIDES[style],
    instrumentation: PALETTES[palette],
  };
}
