import { readFile, writeFile, mkdir } from "node:fs/promises";
import path from "node:path";
import { importMidi } from "../public/core.js";
import { projectFromMidi } from "../public/project.js";
import { voicesNear } from "../public/music-context.js";
import { nextInput } from "../public/next-note.js";
import { LocalNextEngine } from "../backend/local-next.js";
const mock = process.argv.includes("--mock");
const file = process.argv[2];
if (!file) {
  console.error("用法：npm run eval:local -- 你的旋律.mid [轨道编号，从0开始]");
  process.exit(1);
}
const bytes = await readFile(file),
  project = projectFromMidi(bytes),
  useVoices = !process.argv.includes("--without-voices");
const midi = importMidi(bytes),
  index = Number(process.argv[3] || 0),
  track = midi.tracks[index];
if (!track) throw Error("轨道编号不存在");
const notes = track.notes;
if (notes.length < 5) throw Error("至少需要5个音符");
for (let i = 1; i < notes.length; i++)
  if (
    notes[i].start_beat <
    notes[i - 1].start_beat + notes[i - 1].duration_beats - 1e-8
  )
    throw Error("此评估只接受单声部旋律，请选择无重叠的轨道");
const folder = path.resolve(
  "logs/local-eval-" + new Date().toISOString().replace(/[:.]/g, "-"),
);
await mkdir(folder, { recursive: true });
const engine = new LocalNextEngine({
    logFile: path.join(folder, "requests.jsonl"),
    ...(mock
      ? {
          request: async () => ({
            response: JSON.stringify({
              events: [
                { pitch: 64, gap_ticks: 0, duration_ticks: 480, velocity: 85 },
              ],
            }),
          }),
        }
      : {}),
  }),
  status = mock
    ? { available: true, model_ready: true }
    : await engine.status();
if (!status.available || !status.model_ready)
  throw Error(status.error || "请先下载配置模型");
const rows = [];
for (
  let i = 4;
  i < notes.length && rows.length < 10;
  i += Math.max(1, Math.floor((notes.length - 4) / 10))
) {
  const reference = notes[i],
    input = nextInput({
      notes: notes.slice(Math.max(0, i - 32), i),
      tempo: midi.tempo,
      numerator: midi.numerator,
      denominator: midi.denominator,
      tonic: null,
      chords: "",
      role: project.tracks[index].role,
      voices: useVoices
        ? voicesNear(
            project,
            project.tracks[index].id,
            Math.max(
              ...notes
                .slice(Math.max(0, i - 32), i)
                .map((n) => n.start_beat + n.duration_beats),
            ),
            Math.max(
              ...notes
                .slice(Math.max(0, i - 32), i)
                .map((n) => n.start_beat + n.duration_beats),
            ) +
              (midi.numerator * 4) / midi.denominator,
          )
        : [],
    });
  try {
    const r = await engine.predict(input, { prefetch: false }),
      first = r.candidates[0];
    rows.push({
      position: i,
      reference,
      candidates: r.candidates,
      first_pitch_match: first.pitch === reference.pitch,
      any_pitch_match: r.candidates.some((n) => n.pitch === reference.pitch),
      duration_error_beats: Math.abs(
        first.duration_beats - reference.duration_beats,
      ),
      onset_error_beats: Math.abs(first.start_beat - reference.start_beat),
      latency_ms: r.latency_ms,
    });
    console.log("评估 " + rows.length + "：完成");
  } catch (e) {
    rows.push({ position: i, error: e.message });
    console.log("评估 " + rows.length + "：验证或推理失败");
  }
}
const passed = rows.filter((r) => !r.error),
  mean = (key) =>
    passed.length
      ? passed.reduce((v, r) => v + Number(r[key]), 0) / passed.length
      : null;
const summary = {
  mock,
  model: engine.config.model,
  track: track.name,
  use_other_voices: useVoices,
  samples: rows.length,
  valid: passed.length,
  invalid: rows.length - passed.length,
  first_candidate_pitch_match_rate: mean("first_pitch_match"),
  any_candidate_pitch_match_rate: mean("any_pitch_match"),
  first_duration_mae_beats: mean("duration_error_beats"),
  first_onset_mae_beats: mean("onset_error_beats"),
  note: "候选顺序不是概率排名；参考下一音符不是唯一正确答案。这些匹配率不能代表音乐好听程度。数据由用户提供，本脚本不训练模型。",
};
await writeFile(
  path.join(folder, "report.json"),
  JSON.stringify({ summary, rows }, null, 2),
);
console.log(JSON.stringify(summary, null, 2));
console.log("报告：" + path.join(folder, "report.json"));
if (mock)
  console.log("模拟结果：仅验证评估报告流程，不代表本地模型准确率或音乐质量。");
if (rows.some((r) => r.error)) process.exitCode = 1;
