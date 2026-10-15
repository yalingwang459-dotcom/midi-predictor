export function validateNotes(notes) {
  if (!Array.isArray(notes) || notes.length > 20000)
    throw Error("音符数量无效或超过 20000 个");
  for (const n of notes) {
    if (!n || typeof n !== "object" || Array.isArray(n))
      throw Error("音符必须是对象");
    if (!Number.isInteger(n.pitch) || n.pitch < 0 || n.pitch > 127)
      throw Error("音高必须为 0–127 的整数");
    if (
      !Number.isFinite(n.start_beat) ||
      n.start_beat < 0 ||
      n.start_beat > 100000
    )
      throw Error("起始拍无效");
    if (
      !Number.isFinite(n.duration_beats) ||
      n.duration_beats <= 0 ||
      n.duration_beats > 100000
    )
      throw Error("时值必须大于零");
    if (!Number.isInteger(n.velocity) || n.velocity < 1 || n.velocity > 127)
      throw Error("力度必须为 1–127 的整数");
  }
  const byPitch = new Map();
  for (const n of [...notes].sort((a, b) => a.start_beat - b.start_beat)) {
    const end = byPitch.get(n.pitch);
    if (end !== undefined && n.start_beat < end - 1e-8)
      throw Error("同音高音符发生重叠，请先调整起始位置或时值");
    byPitch.set(n.pitch, n.start_beat + n.duration_beats);
  }
  return notes;
}
export const example = () =>
  [60, 62, 64, 67, 65, 64, 62, 60].map((pitch, i) => ({
    pitch,
    start_beat: i,
    duration_beats: 0.75,
    velocity: 90,
  }));
// 可替换接口：predict({notes, bars, numerator, denominator, tonic, minor}) => Promise<Note[]>
export class RulePredictor {
  async predict({ notes, bars, numerator, denominator, tonic, minor }) {
    validateNotes(notes);
    if (!notes.length) throw Error("请先输入旋律");
    const length = (numerator * 4) / denominator;
    const end = Math.max(...notes.map((n) => n.start_beat + n.duration_beats));
    const start = Math.ceil((end - 1e-8) / length) * length;
    const scale = (minor ? [0, 2, 3, 5, 7, 8, 10] : [0, 2, 4, 5, 7, 9, 11]).map(
      (x) => (x + tonic) % 12,
    );
    const sorted = [...notes].sort((a, b) => a.start_beat - b.start_beat);
    let pitch = sorted.at(-1).pitch;
    const out = [];
    for (let i = 0; i < bars * length; i++) {
      const desired = pitch + [2, -1, 2, -2][i % 4];
      pitch = Array.from({ length: 128 }, (_, p) => p)
        .filter((p) => scale.includes(p % 12))
        .sort((a, b) => Math.abs(a - desired) - Math.abs(b - desired))[0];
      out.push({
        pitch,
        start_beat: start + i,
        duration_beats: Math.min(0.75, bars * length - i),
        velocity: 85,
      });
    }
    return validateNotes(out);
  }
}
const vlq = (n) => {
  let bytes = [n & 127];
  while ((n >>= 7)) bytes.unshift((n & 127) | 128);
  return bytes;
};
const u32 = (n) => [
  (n >>> 24) & 255,
  (n >>> 16) & 255,
  (n >>> 8) & 255,
  n & 255,
];
export function exportMidi(
  notes,
  {
    tempo = 120,
    numerator = 4,
    denominator = 4,
    tonic = 0,
    minor = false,
  } = {},
) {
  validateNotes(notes);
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
  const ppq = 960;
  const micros = Math.round(60000000 / tempo);
  const keysMajor = [0, 7, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5],
    keysMinor = [-3, 4, -1, 6, 1, -4, 3, -2, 5, 0, 7, 2];
  const key = (minor ? keysMinor : keysMajor)[tonic];
  const events = [
    {
      t: 0,
      b: [255, 81, 3, (micros >> 16) & 255, (micros >> 8) & 255, micros & 255],
    },
    { t: 0, b: [255, 88, 4, numerator, Math.log2(denominator), 24, 8] },
    { t: 0, b: [255, 89, 2, key & 255, minor ? 1 : 0] },
  ];
  for (const n of notes) {
    const start = Math.round(n.start_beat * ppq),
      end = Math.round((n.start_beat + n.duration_beats) * ppq);
    if (end <= start) throw Error("音符时值小于 MIDI 精度（1/960 拍）");
    events.push(
      { t: start, b: [144, n.pitch, n.velocity] },
      { t: end, b: [128, n.pitch, 0] },
    );
  }
  events.sort(
    (a, b) => a.t - b.t || (a.b[0] === 128 ? -1 : b.b[0] === 128 ? 1 : 0),
  );
  let last = 0,
    track = [];
  for (const e of events) {
    track.push(...vlq(e.t - last), ...e.b);
    last = e.t;
  }
  track.push(0, 255, 47, 0);
  return new Uint8Array([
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
    ppq >> 8,
    ppq & 255,
    77,
    84,
    114,
    107,
    ...u32(track.length),
    ...track,
  ]);
}
export function importMidi(input) {
  const data = new Uint8Array(input);
  let pos = 0;
  const need = (n) => {
    if (pos + n > data.length) throw Error("MIDI 文件不完整");
  };
  const byte = () => {
    need(1);
    return data[pos++];
  };
  const num = (n) => {
    need(n);
    let v = 0;
    while (n--) v = v * 256 + byte();
    return v;
  };
  const tag = () => String.fromCharCode(byte(), byte(), byte(), byte());
  const variable = () => {
    let n = 0;
    for (let i = 0; i < 4; i++) {
      const b = byte();
      n = n * 128 + (b & 127);
      if (!(b & 128)) return n;
    }
    throw Error("无效 MIDI 变长整数");
  };
  if (tag() !== "MThd") throw Error("请选择标准 MIDI 文件");
  const h = num(4);
  if (h < 6) throw Error("MIDI 头无效");
  const format = num(2),
    count = num(2),
    ppq = num(2);
  if (format > 1) throw Error("暂不支持 MIDI 格式 2");
  if (!ppq || ppq & 32768) throw Error("暂不支持 SMPTE 时间格式");
  need(h - 6);
  pos += h - 6;
  let tempo = 120,
    numerator = 4,
    denominator = 4,
    tonic = 0,
    minor = false;
  const tracks = [];
  for (let t = 0; t < count; t++) {
    if (tag() !== "MTrk") throw Error("MIDI 轨道格式无效");
    const size = num(4);
    need(size);
    const end = pos + size;
    let tick = 0,
      running = 0,
      name = "轨道 " + (t + 1);
    const active = new Map(),
      notes = [];
    const programs = new Map(),
      mixes = new Map();
    while (pos < end) {
      tick += variable();
      let status = byte();
      if (status < 128) {
        if (!running) throw Error("无效 MIDI running status");
        pos--;
        status = running;
      } else if (status < 240) running = status;
      if (status === 255) {
        const type = byte(),
          len = variable();
        need(len);
        const b = data.slice(pos, pos + len);
        pos += len;
        if (type === 3) name = new TextDecoder().decode(b) || name;
        if (type === 81 && len === 3 && tick === 0)
          tempo = 60000000 / (b[0] * 65536 + b[1] * 256 + b[2]);
        if (type === 88 && len >= 2 && tick === 0) {
          numerator = b[0];
          denominator = 2 ** b[1];
        }
        if (type === 89 && len === 2 && tick === 0) {
          minor = !!b[1];
          const sf = b[0] > 127 ? b[0] - 256 : b[0];
          tonic = (((7 * sf + (minor ? 9 : 0)) % 12) + 12) % 12;
        }
        if (type === 47) break;
      } else if (status === 240 || status === 247) {
        running = 0;
        const len = variable();
        need(len);
        pos += len;
      } else {
        const kind = status >> 4,
          channel = status & 15;
        if (kind < 8 || kind > 14) throw Error("不支持的 MIDI 事件");
        const a = byte(),
          b = kind === 12 || kind === 13 ? 0 : byte();
        if (a > 127 || b > 127) throw Error("无效 MIDI 数据字节");
        if (kind === 12) programs.set(channel, a);
        if (kind === 11) {
          const mix = mixes.get(channel) || {};
          if (a === 7) mix.volume = b / 127;
          if (a === 10) mix.pan = b / 63.5 - 1;
          mixes.set(channel, mix);
        }
        const k = channel + ":" + a;
        if (kind === 9 && b) {
          if (active.has(k)) throw Error("导入轨道含同通道同音高重叠");
          active.set(k, {
            pitch: a,
            start_beat: tick / ppq,
            velocity: b,
            channel,
          });
        } else if (kind === 8 || (kind === 9 && !b)) {
          const n = active.get(k);
          if (n) {
            if (tick / ppq > n.start_beat)
              notes.push({ ...n, duration_beats: tick / ppq - n.start_beat });
            active.delete(k);
          }
        }
      }
      if (pos > end) throw Error("MIDI 事件超出轨道长度");
    }
    if (active.size) throw Error("MIDI 含未结束的音符");
    pos = end;
    if (notes.length) {
      const channels = [...new Set(notes.map((n) => n.channel))];
      for (const ch of channels) {
        const program = programs.get(ch) || 0;
        const instrument =
          ch === 9
            ? "drums"
            : program === 24
              ? "guitar"
              : program === 73
                ? "flute"
                : program === 81
                  ? "synth"
                  : program === 89
                    ? "pad"
                    : program >= 4 && program <= 7
                      ? "epiano"
                      : program >= 32 && program <= 39
                        ? "bass"
                        : program >= 48 && program <= 55
                          ? "strings"
                          : "piano";
        tracks.push({
          name: channels.length > 1 ? name + " · 通道 " + (ch + 1) : name,
          instrument,
          ...mixes.get(ch),
          notes: notes
            .filter((n) => n.channel === ch)
            .map(({ channel, ...n }) => n)
            .sort((a, b) => a.start_beat - b.start_beat),
        });
      }
    }
  }
  if (!tracks.length) throw Error("文件中没有可用的音符轨道");
  return { tracks, tempo, numerator, denominator, tonic, minor };
}
