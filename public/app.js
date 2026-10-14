import { BackendPredictor } from "./llm.js";
import { example, validateNotes, importMidi, exportMidi } from "./core.js";
const $ = (id) => document.getElementById(id),
  canvas = $("canvas"),
  ctx = canvas.getContext("2d");
let notes = example(),
  suggestions = [],
  selected = -1,
  tracks = [],
  audio,
  voices = [],
  timers = [],
  drag = null,
  busy = false,
  revision = 0;
const predictors = {
  rule: new BackendPredictor("rule"),
  ai: new BackendPredictor("ai"),
};
const W = 64,
  H = 20,
  L = 64;
let high = 84,
  low = 48;
const names = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
names.forEach((n, i) => $("tonic").add(new Option(n, i)));
function status(s) {
  $("status").textContent = s;
}
function safe(fn) {
  return async (...args) => {
    try {
      await fn(...args);
    } catch (e) {
      status("错误：" + e.message);
    }
  };
}
function config() {
  const tempo = +$("tempo").value,
    numerator = +$("numerator").value,
    denominator = +$("denominator").value,
    bars = +$("bars").value;
  if (
    tempo < 20 ||
    tempo > 300 ||
    !Number.isFinite(tempo) ||
    !Number.isInteger(numerator) ||
    numerator < 1 ||
    numerator > 16 ||
    !Number.isInteger(bars) ||
    bars < 1 ||
    bars > 8
  )
    throw Error("请检查速度、拍号和小节数范围");
  return {
    tempo,
    numerator,
    denominator,
    bars,
    tonic: +$("tonic").value,
    minor: $("mode").value === "minor",
    requirements: $("requirements").value,
  };
}
function stop() {
  voices.forEach((v) => {
    try {
      v.stop();
    } catch {}
  });
  voices = [];
  timers.forEach(clearTimeout);
  timers = [];
  $("play").disabled = false;
}
function invalidate() {
  stop();
  suggestions = [];
  revision++;
}
function draw() {
  const all = [...notes, ...suggestions];
  high = Math.max(84, ...all.map((n) => n.pitch + 2));
  low = Math.min(48, ...all.map((n) => n.pitch - 2));
  const end = Math.max(
    16,
    ...all.map((n) => n.start_beat + n.duration_beats + 2),
  );
  canvas.width = Math.ceil(end) * W + L;
  canvas.height = (high - low + 1) * H + 28;
  ctx.font = "11px system-ui";
  const measure = (+$("numerator").value * 4) / +$("denominator").value;
  for (let p = high; p >= low; p--) {
    const y = 28 + (high - p) * H;
    ctx.fillStyle = [1, 3, 6, 8, 10].includes(p % 12) ? "#14202d" : "#1c2a3b";
    ctx.fillRect(L, y, canvas.width - L, H);
    ctx.fillStyle = "#a7b9d1";
    ctx.fillText(names[p % 12] + (Math.floor(p / 12) - 1), 8, y + 14);
    ctx.strokeStyle = "#29394d";
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(canvas.width, y);
    ctx.stroke();
  }
  for (let b = 0; b <= end; b += 0.25) {
    const x = L + b * W;
    ctx.strokeStyle =
      Math.abs(b / measure - Math.round(b / measure)) < 1e-6
        ? "#657992"
        : Number.isInteger(b)
          ? "#364961"
          : "#233247";
    ctx.beginPath();
    ctx.moveTo(x, 28);
    ctx.lineTo(x, canvas.height);
    ctx.stroke();
    if (Number.isInteger(b)) {
      ctx.fillStyle = "#afbed2";
      ctx.fillText(String(b), x + 3, 18);
    }
  }
  function paint(n, color, sel) {
    const x = L + n.start_beat * W,
      y = 28 + (high - n.pitch) * H;
    ctx.fillStyle = color;
    ctx.fillRect(x + 1, y + 2, Math.max(3, n.duration_beats * W - 2), H - 4);
    ctx.fillStyle = "#dceaff";
    ctx.fillRect(x + n.duration_beats * W - 5, y + 5, 2, H - 10);
    if (sel) {
      ctx.strokeStyle = "white";
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 2, n.duration_beats * W - 2, H - 4);
      ctx.lineWidth = 1;
    }
  }
  notes.forEach((n, i) => paint(n, "#509aff", i === selected));
  suggestions.forEach((n) => paint(n, "#dfab53", false));
  $("accept").disabled = $("cancel").disabled = !suggestions.length;
  $("selection").textContent =
    selected < 0
      ? "未选择音符"
      : `音符 ${names[notes[selected].pitch % 12]} · 起始 ${notes[selected].start_beat} 拍`;
}
function commit(next) {
  validateNotes(next);
  notes = next;
  invalidate();
  draw();
}
function point(e) {
  const r = canvas.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}
canvas.addEventListener(
  "pointerdown",
  safe((e) => {
    if (e.button !== 0) return;
    $("roll").focus();
    const { x, y } = point(e);
    const p = high - Math.floor((y - 28) / H);
    if (x < L || y < 28 || p < low || p > 127) return;
    const beat = (x - L) / W;
    selected = notes.findIndex(
      (n) =>
        n.pitch === p &&
        beat >= n.start_beat &&
        beat <= n.start_beat + n.duration_beats,
    );
    if (selected >= 0) {
      const n = notes[selected];
      $("duration").value = n.duration_beats;
      $("velocity").value = n.velocity;
      if (Math.abs(x - (L + (n.start_beat + n.duration_beats) * W)) < 9) {
        drag = { index: selected, original: n.duration_beats };
        canvas.setPointerCapture(e.pointerId);
      }
      draw();
    } else {
      const n = {
        pitch: p,
        start_beat: Math.floor(beat * 4) / 4,
        duration_beats: +$("duration").value,
        velocity: +$("velocity").value,
      };
      const next = [...notes, n];
      validateNotes(next);
      selected = notes.length;
      commit(next);
    }
  }),
);
canvas.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const n = notes[drag.index],
    { x } = point(e);
  const duration = Math.max(
    0.25,
    Math.round(((x - L) / W - n.start_beat) * 4) / 4,
  );
  try {
    validateNotes(
      notes.map((v, i) =>
        i === drag.index ? { ...v, duration_beats: duration } : v,
      ),
    );
    n.duration_beats = duration;
    $("duration").value = duration;
    invalidate();
    draw();
  } catch (err) {
    status(err.message);
  }
});
canvas.addEventListener("pointerup", () => (drag = null));
canvas.addEventListener("pointercancel", () => (drag = null));
$("update").onclick = safe(() => {
  if (selected < 0) throw Error("请先选择音符");
  commit(
    notes.map((n, i) =>
      i === selected
        ? {
            ...n,
            duration_beats: +$("duration").value,
            velocity: +$("velocity").value,
          }
        : n,
    ),
  );
});
$("delete").onclick = safe(() => {
  if (selected < 0) throw Error("请先选择音符");
  const next = notes.filter((_, i) => i !== selected);
  selected = -1;
  commit(next);
});
$("example").onclick = () => {
  selected = -1;
  commit(example());
  status("已载入内置示例");
};
$("predict").onclick = safe(async () => {
  if (busy) return;
  const input = { notes: notes.map((n) => ({ ...n })), ...config() };
  const mode = $("predictionMode").value,
    predictor = predictors[mode],
    rev = revision;
  busy = true;
  $("predict").disabled = true;
  status(
    mode === "ai"
      ? "真实 AI 正在生成并验证音符（验证失败最多纠错重试两次）…"
      : "正在生成规则演示并记录结果…",
  );
  try {
    const result = await predictor.predict(input);
    validateNotes([...notes, ...result]);
    if (rev !== revision) return;
    stop();
    suggestions = result;
    draw();
    const meta = predictor.metadata;
    status(
      `生成 ${result.length} 个${mode === "ai" ? "真实 AI（" + meta.model + "）" : "规则演示"}音符 · 耗时 ${meta.duration_ms} ms · ${meta.attempt_count} 次生成 · 验证通过。接受前不会加入正式旋律。`,
    );
  } catch (e) {
    if (rev === revision) status("错误：" + e.message + " 原旋律保持不变。");
  } finally {
    busy = false;
    $("predict").disabled = false;
  }
});
function accept() {
  if (!suggestions.length) return;
  validateNotes([...notes, ...suggestions]);
  notes = [...notes, ...suggestions];
  invalidate();
  draw();
  status("建议已加入正式旋律，可以导出。");
}
function cancel() {
  invalidate();
  draw();
  status("已取消建议。");
}
$("accept").onclick = safe(accept);
$("cancel").onclick = cancel;
$("roll").addEventListener(
  "keydown",
  safe((e) => {
    if (e.key === "Tab" && suggestions.length) {
      e.preventDefault();
      accept();
    } else if (e.key === "Escape") {
      e.preventDefault();
      cancel();
    } else if (e.key === "Delete") {
      e.preventDefault();
      $("delete").click();
    }
  }),
);
for (const id of [
  "tempo",
  "numerator",
  "denominator",
  "bars",
  "tonic",
  "mode",
  "requirements",
])
  $(id).addEventListener(
    "change",
    safe(() => {
      config();
      invalidate();
      draw();
    }),
  );
$("file").onchange = safe(async () => {
  const file = $("file").files[0];
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) throw Error("文件不能超过 10 MB");
  const parsed = importMidi(await file.arrayBuffer());
  tracks = parsed.tracks;
  $("track").replaceChildren(
    ...tracks.map(
      (t, i) => new Option(`${t.name}（${t.notes.length} 个音符）`, i),
    ),
  );
  $("tempo").value = Math.round(parsed.tempo);
  $("numerator").value = parsed.numerator;
  $("denominator").value = parsed.denominator;
  $("tonic").value = parsed.tonic;
  $("mode").value = parsed.minor ? "minor" : "major";
  chooseTrack();
});
function chooseTrack() {
  const t = tracks[+$("track").value];
  if (!t) return;
  validateNotes(t.notes);
  selected = -1;
  commit(t.notes.map((n) => ({ ...n })));
  status("已导入 " + t.name + "。仅编辑选中的轨道；导出为单轨 MIDI。");
}
$("track").onchange = safe(chooseTrack);
$("export").onclick = safe(() => {
  if (!notes.length) throw Error("请先添加音符");
  const bytes = exportMidi(notes, config());
  const url = URL.createObjectURL(new Blob([bytes], { type: "audio/midi" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "旋律.mid";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  status("已导出正式旋律（不包含未接受建议）。");
});
$("play").onclick = safe(async () => {
  stop();
  const cfg = config(),
    all = $("preview").value === "yes" ? [...notes, ...suggestions] : notes;
  validateNotes(all);
  if (!all.length) throw Error("没有可播放的音符");
  audio ??= new AudioContext();
  await audio.resume();
  const origin = Math.min(...all.map((n) => n.start_beat)),
    now = audio.currentTime + 0.08;
  for (const n of all) {
    const at = now + ((n.start_beat - origin) * 60) / cfg.tempo,
      dur = (n.duration_beats * 60) / cfg.tempo;
    const osc = audio.createOscillator(),
      gain = audio.createGain();
    osc.type = "triangle";
    osc.frequency.value = 440 * 2 ** ((n.pitch - 69) / 12);
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime((n.velocity / 127) * 0.16, at + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.001, at + dur);
    osc.connect(gain).connect(audio.destination);
    osc.start(at);
    osc.stop(at + dur + 0.02);
    osc.onended = () => {
      osc.disconnect();
      gain.disconnect();
      voices = voices.filter((v) => v !== osc);
    };
    voices.push(osc);
  }
  const end = Math.max(...all.map((n) => n.start_beat + n.duration_beats));
  $("play").disabled = true;
  timers.push(
    setTimeout(
      () => {
        $("play").disabled = false;
        status("播放结束");
      },
      ((end - origin) * 60000) / cfg.tempo + 120,
    ),
  );
  status(
    "正在播放" +
      ($("preview").value === "yes" ? "（包含建议预览）" : "正式旋律"),
  );
});
$("stop").onclick = () => {
  stop();
  status("已停止播放");
};
draw();

let aiConfig = null;
function modeInfo() {
  const ai = $("predictionMode").value === "ai";
  $("predict").textContent = ai ? "真实 AI 续写" : "规则演示续写";
  $("aiInfo").textContent = ai
    ? `真实 AI：${aiConfig?.model || "模型由后端配置"}。${aiConfig?.ai_configured ? "后端密钥已配置（不代表 API 权限已验证）" : "后端尚未配置 API 密钥"}。旋律及音乐要求将发送给 OpenAI；本地研究日志会记录这些内容。`
    : "规则演示不是 AI，不调用模型；输入与结果记录在本地研究日志中。";
}
$("predictionMode").addEventListener("change", () => {
  invalidate();
  draw();
  modeInfo();
  status("已切换续写模式，原旋律已保留。");
});
fetch("/api/config")
  .then((r) => {
    if (!r.ok) throw Error();
    return r.json();
  })
  .then((c) => {
    aiConfig = c;
    modeInfo();
  })
  .catch(() => {
    modeInfo();
  });
modeInfo();
