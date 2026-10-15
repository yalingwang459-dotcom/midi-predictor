import { emptyProject, newTrack, validateProject } from "./project.js";
// Authored demonstration for auditioning instruments; not a model result or fallback.
export function ensembleExample() {
  const p = emptyProject();
  p.title = "八小节多声部示例（人工编写，非AI生成）";
  p.tempo = 92;
  p.bars = 8;
  p.tracks = [
    newTrack("主题 · 钢琴", "piano", "melody"),
    newTrack("和声 · 吉他", "guitar", "accompaniment"),
    newTrack("低音 · 贝斯", "bass", "bass"),
    newTrack("回应 · 长笛", "flute", "counter"),
    newTrack("节奏 · 轻鼓", "drums", "drums"),
  ];
  const add = (i, pitch, start_beat, duration_beats, velocity) =>
    p.tracks[i].notes.push({ pitch, start_beat, duration_beats, velocity });
  const phrases = [
    [
      [64, 1],
      [67, 0.5],
      [69, 0.5],
      [67, 1],
      [64, 1],
    ],
    [
      [62, 1],
      [67, 1],
      [71, 1],
      [69, 0.5],
      [67, 0.5],
    ],
    [
      [69, 1.5],
      [72, 0.5],
      [71, 1],
      [69, 1],
    ],
    [
      [67, 1],
      [65, 0.5],
      [64, 0.5],
      [62, 1],
      [60, 1],
    ],
    [
      [65, 0.5],
      [69, 0.5],
      [72, 1],
      [69, 1],
      [65, 1],
    ],
    [
      [67, 1],
      [71, 0.5],
      [74, 0.5],
      [72, 1],
      [71, 1],
    ],
    [
      [67, 1],
      [64, 1],
      [62, 0.5],
      [64, 0.5],
      [67, 1],
    ],
    [
      [65, 0.5],
      [64, 0.5],
      [62, 1],
      [60, 2],
    ],
  ];
  const chords = [
    [48, 52, 55],
    [43, 47, 50],
    [45, 48, 52],
    [41, 45, 48],
    [50, 53, 57],
    [43, 47, 50],
    [40, 43, 47],
    [48, 52, 55],
  ];
  phrases.forEach((phrase, b) => {
    let at = b * 4;
    for (const [pitch, dur] of phrase) {
      add(0, pitch, at, dur, b === 7 ? 78 : 86);
      at += dur;
    }
    const chord = chords[b];
    for (let j = 0; j < 8; j++)
      add(
        1,
        chord[[0, 1, 2, 1, 0, 1, 2, 1][j]] + 12,
        b * 4 + j * 0.5,
        0.45,
        48 + (j % 2) * 5,
      );
    add(2, chord[0] - 12, b * 4, 1.75, 65);
    add(2, chord[0] - 5, b * 4 + 2, 1.75, 59);
    if (b % 2 === 1) {
      add(3, chord[1] + 24, b * 4 + 1.5, 0.5, 49);
      add(3, chord[2] + 24, b * 4 + 2.5, 1, 46);
    }
    for (let j = 0; j < 8; j++)
      add(4, 42, b * 4 + j * 0.5, 0.25, j % 2 ? 28 : 36);
    add(4, 36, b * 4, 0.25, 48);
    add(4, 38, b * 4 + 1, 0.25, 35);
    add(4, 36, b * 4 + 2, 0.25, 44);
    add(4, 38, b * 4 + 3, 0.25, 35);
  });
  const volumes = [0.72, 0.38, 0.5, 0.38, 0.25],
    pans = [0, -0.25, 0, 0.3, 0];
  p.tracks.forEach((t, i) => {
    t.volume = volumes[i];
    t.pan = pans[i];
  });
  return validateProject(p);
}
