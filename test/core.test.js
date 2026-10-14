import { test } from "node:test";
import assert from "node:assert/strict";
import {
  validateNotes,
  example,
  RulePredictor,
  importMidi,
  exportMidi,
} from "../public/core.js";
test("音符范围、时值、力度、同音高重叠校验", () => {
  const n = example()[0];
  for (const edit of [
    { pitch: -1 },
    { pitch: 128 },
    { pitch: 60.5 },
    { start_beat: -1 },
    { duration_beats: 0 },
    { duration_beats: NaN },
    { velocity: 0 },
    { velocity: 128 },
  ])
    assert.throws(() => validateNotes([{ ...n, ...edit }]));
  assert.throws(() => validateNotes([n, { ...n, start_beat: 0.5 }]));
  validateNotes([n, { ...n, start_beat: 0.75 }]);
  validateNotes([n, { ...n, pitch: 64 }]);
});
test("导出重新导入保持音符和节拍元数据", () => {
  const notes = [
    ...example(),
    { pitch: 127, start_beat: 12.125, duration_beats: 0.375, velocity: 127 },
    { pitch: 0, start_beat: 14, duration_beats: 2, velocity: 1 },
  ];
  const decoded = importMidi(
    exportMidi(notes, {
      tempo: 100,
      numerator: 6,
      denominator: 8,
      tonic: 9,
      minor: true,
    }),
  );
  assert.deepEqual(decoded.tracks[0].notes, notes);
  assert.equal(decoded.tempo, 100);
  assert.equal(decoded.numerator, 6);
  assert.equal(decoded.denominator, 8);
  assert.equal(decoded.tonic, 9);
  assert.equal(decoded.minor, true);
});
test("规则预测独立于正式旋律且覆盖指定小节", async () => {
  for (const [numerator, denominator] of [
    [4, 4],
    [3, 4],
    [6, 8],
    [3, 8],
  ]) {
    const notes = example(),
      saved = structuredClone(notes);
    const result = await new RulePredictor().predict({
      notes,
      bars: 2,
      numerator,
      denominator,
      tonic: 0,
      minor: false,
    });
    assert.deepEqual(notes, saved);
    validateNotes([...notes, ...result]);
    const start = result[0].start_beat;
    assert.equal(start % ((numerator * 4) / denominator), 0);
    assert.ok(
      result.every(
        (n) =>
          n.start_beat + n.duration_beats <=
          start + (2 * numerator * 4) / denominator,
      ),
    );
    assert.equal(result.length, Math.ceil((2 * numerator * 4) / denominator));
  }
});
test("拒绝损坏文件和低于导出精度的时值", () => {
  assert.throws(() => importMidi(new Uint8Array([1, 2])));
  const midi = exportMidi(example());
  assert.throws(() => importMidi(midi.slice(0, -4)));
  assert.throws(() =>
    exportMidi([
      { pitch: 60, start_beat: 0, duration_beats: 0.00001, velocity: 90 },
    ]),
  );
});
test("所有调性元数据往返", () => {
  for (let tonic = 0; tonic < 12; tonic++)
    for (const minor of [true, false]) {
      const d = importMidi(exportMidi(example(), { tonic, minor }));
      assert.equal(d.tonic, tonic);
      assert.equal(d.minor, minor);
    }
});
test("多轨 MIDI 导入和 running status", () => {
  const first = exportMidi(example()),
    second = exportMidi([
      { pitch: 72, start_beat: 0, duration_beats: 1, velocity: 100 },
    ]);
  const header = Array.from(first.slice(0, 14));
  header[9] = 1;
  header[11] = 2;
  const joined = new Uint8Array([
    ...header,
    ...first.slice(14),
    ...second.slice(14),
  ]);
  const decoded = importMidi(joined);
  assert.equal(decoded.tracks.length, 2);
  assert.equal(decoded.tracks[1].notes[0].pitch, 72);
  const events = [
    0, 144, 60, 90, 0, 64, 80, 96, 128, 60, 0, 0, 64, 0, 0, 255, 47, 0,
  ];
  const m = new Uint8Array([
    77,
    84,
    104,
    100,
    0,
    0,
    0,
    6,
    0,
    0,
    0,
    1,
    0,
    96,
    77,
    84,
    114,
    107,
    0,
    0,
    0,
    events.length,
    ...events,
  ]);
  const d = importMidi(m);
  assert.equal(d.tracks[0].notes.length, 2);
  assert.equal(d.tracks[0].notes[1].duration_beats, 1);
});
test("任意 PPQ 音符导出量化误差不超过 1/960 拍", () => {
  const n = {
    pitch: 60,
    start_beat: 1 / 7,
    duration_beats: 2 / 7,
    velocity: 88,
  };
  const d = importMidi(exportMidi([n])).tracks[0].notes[0];
  assert.ok(Math.abs(d.start_beat - n.start_beat) <= 1 / 960);
  assert.ok(Math.abs(d.duration_beats - n.duration_beats) <= 1 / 960);
});
