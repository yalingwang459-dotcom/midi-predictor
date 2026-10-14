import { example, validateNotes } from "./core.js";
import {
  emptyProject,
  newTrack,
  validateProject,
  exportProjectMidi,
  projectFromMidi,
  instruments,
  agentInput,
  validatePlan,
  applyPlan,
} from "./project.js";
import { AudioEngine } from "./audio-engine.js";
const $ = (id) => document.getElementById(id),
  roll = $("canvas"),
  timeline = $("timeline");
const keyNames = [
  "C",
  "C♯",
  "D",
  "E♭",
  "E",
  "F",
  "F♯",
  "G",
  "A♭",
  "A",
  "B♭",
  "B",
];
keyNames.forEach((n, i) => $("tonic").add(new Option(n, i)));
let project = emptyProject(),
  selectedId = project.tracks[0].id,
  selectedNote = -1,
  pending = null,
  previewProject = null,
  revision = 0,
  busy = false,
  fromBeat = 0,
  playBeat = 0,
  playing = false,
  drag = null,
  config = null;
const history = [],
  future = [],
  storageKey = "midi-studio-project-v1";
try {
  const saved = localStorage.getItem(storageKey);
  if (saved) {
    project = validateProject(JSON.parse(saved));
    selectedId = project.tracks[0].id;
  }
} catch {
  status("本地保存的工程无法读取，已打开空白工程；可手动打开工程文件。");
}
const engine = new AudioEngine((beat, active) => {
  playBeat = beat;
  playing = active;
  $("clock").textContent =
    `${Math.floor(beat / ((project.numerator * 4) / project.denominator)) + 1}:${Math.floor(beat % ((project.numerator * 4) / project.denominator)) + 1} · ${beat.toFixed(2)} 拍`;
  $("play").disabled = active;
  draw();
});
const W = 42,
  H = 17,
  L = 55,
  T = 92;
let high = 84,
  low = 48;
function status(text) {
  $("status").textContent = text;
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
function message(text) {
  const p = document.createElement("p");
  p.textContent = text;
  $("agentMessages").append(p);
  while ($("agentMessages").children.length > 8)
    $("agentMessages").firstElementChild.remove();
  $("agentMessages").scrollTop = $("agentMessages").scrollHeight;
}
function current() {
  return project.tracks.find((t) => t.id === selectedId);
}
function view() {
  return pending && $("preview").checked ? previewProject : project;
}
function editable() {
  if (pending) throw Error("请先接受或取消 Agent 建议，再编辑工程");
  const t = current();
  if (!t) throw Error("请先选择正式轨道");
  return t;
}
function clearPending() {
  pending = null;
  previewProject = null;
  $("proposal").hidden = true;
  if (!current()) selectedId = project.tracks[0].id;
  selectedNote = -1;
}
function invalidate() {
  revision++;
  engine.stop();
  clearPending();
}
function persist() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(project));
  } catch {
    status("工程已修改，但浏览器自动保存失败；请点击保存工程下载备份。");
  }
}
function change(next) {
  validateProject(next);
  history.push(structuredClone(project));
  if (history.length > 60) history.shift();
  future.length = 0;
  invalidate();
  project = next;
  if (!current()) selectedId = project.tracks[0].id;
  persist();
  render();
}
function edit(fn) {
  editable();
  const next = structuredClone(project);
  fn(
    next,
    next.tracks.find((t) => t.id === selectedId),
  );
  change(next);
}
function mixChange(trackId, key, value) {
  editable();
  const next = structuredClone(project);
  next.tracks.find((t) => t.id === trackId)[key] = value;
  validateProject(next);
  history.push(structuredClone(project));
  if (history.length > 60) history.shift();
  future.length = 0;
  project = next;
  revision++;
  engine.setMix(project);
  persist();
  render();
}
function syncControls() {
  for (const id of ["tempo", "numerator", "denominator", "tonic", "chords"])
    $(id).value = project[id];
  $("mode").value = project.minor ? "minor" : "major";
  $("undo").disabled = !history.length;
  $("redo").disabled = !future.length;
  $("acceptTop").disabled = !pending;
  $("cancelTop").disabled = !pending;
}
function render() {
  syncControls();
  renderTracks();
  draw();
}
function selectTrack(id) {
  selectedId = id;
  selectedNote = -1;
  renderTracks();
  draw();
}
function renderTracks() {
  $("trackList").replaceChildren();
  for (const t of view().tracks) {
    const row = document.createElement("div");
    row.className = "track" + (t.id === selectedId ? " active" : "");
    row.dataset.id = t.id;
    row.addEventListener("click", () => selectTrack(t.id));
    const name = document.createElement("input");
    name.className = "name";
    name.value = t.name;
    name.setAttribute("aria-label", t.name + "轨道名称");
    name.disabled = !!pending;
    name.onchange = safe(() =>
      edit((p, track) => {
        track.name = name.value;
      }),
    );
    const number = document.createElement("span");
    number.textContent = " " + t.notes.length + " 音符";
    number.style.fontSize = "10px";
    row.append(name, number);
    const mix = document.createElement("div");
    mix.className = "mix";
    const tone = document.createElement("select");
    tone.setAttribute("aria-label", t.name + "音色");
    for (const [id, i] of Object.entries(instruments))
      tone.add(new Option(i.name, id));
    tone.value = t.instrument;
    tone.disabled = !!pending;
    tone.onchange = safe(() => {
      selectedId = t.id;
      edit((p, track) => {
        track.instrument = tone.value;
        if (tone.value === "drums") track.role = "drums";
        else if (tone.value === "bass") track.role = "bass";
      });
    });
    mix.append(tone);
    for (const [key, label] of [
      ["mute", "M"],
      ["solo", "S"],
    ]) {
      const button = document.createElement("button");
      button.textContent = label;
      button.setAttribute(
        "aria-label",
        t.name + (key === "mute" ? "静音" : "独奏"),
      );
      button.className = t[key] ? "on" : "";
      button.disabled = !!pending;
      button.onclick = safe((e) => {
        e.stopPropagation();
        selectedId = t.id;
        mixChange(t.id, key, !t[key]);
      });
      mix.append(button);
    }
    row.append(mix);
    const levels = document.createElement("div");
    levels.className = "mix";
    for (const [key, min, max, cls] of [
      ["volume", 0, 1, ""],
      ["pan", -1, 1, "pan"],
    ]) {
      const label = document.createElement("span");
      label.textContent = key === "volume" ? "音量" : "声像";
      label.style.fontSize = "10px";
      const input = document.createElement("input");
      input.type = "range";
      input.min = min;
      input.max = max;
      input.step = 0.05;
      input.value = t[key];
      input.className = cls;
      input.setAttribute(
        "aria-label",
        t.name + (key === "volume" ? "音量" : "声像"),
      );
      input.disabled = !!pending;
      input.onchange = safe((e) => {
        e.stopPropagation();
        selectedId = t.id;
        mixChange(t.id, key, +input.value);
      });
      levels.append(label, input);
    }
    row.append(levels);
    $("trackList").append(row);
  }
}
function endBeat() {
  const p = view();
  return Math.min(
    4096,
    Math.max(
      (p.bars * p.numerator * 4) / p.denominator,
      16,
      ...p.tracks.flatMap((t) =>
        t.notes.map((n) => n.start_beat + n.duration_beats + 1),
      ),
    ),
  );
}
function gridLines(ctx, width, height, header = 28) {
  const unit = (project.numerator * 4) / project.denominator;
  for (let beat = 0; beat <= endBeat(); beat += 0.5) {
    const x = L + beat * W;
    ctx.strokeStyle =
      Math.abs(beat / unit - Math.round(beat / unit)) < 1e-6
        ? "#506584"
        : "#23344b";
    ctx.beginPath();
    ctx.moveTo(x, header);
    ctx.lineTo(x, height);
    ctx.stroke();
    if (Number.isInteger(beat)) {
      ctx.fillStyle = "#95a9c4";
      ctx.fillText(
        Math.abs(beat / unit - Math.round(beat / unit)) < 1e-6
          ? `${Math.round(beat / unit) + 1}小节`
          : String(beat),
        x + 3,
        18,
      );
    }
  }
}
function draw() {
  const p = view(),
    track = p.tracks.find((t) => t.id === selectedId) || p.tracks[0],
    all = p.tracks.flatMap((t) => t.notes);
  const ctx = roll.getContext("2d");
  high = Math.min(127, Math.max(84, ...track.notes.map((n) => n.pitch + 2)));
  low = Math.max(0, Math.min(48, ...track.notes.map((n) => n.pitch - 2)));
  roll.width = L + Math.ceil(endBeat()) * W;
  roll.height = 28 + (high - low + 1) * H;
  ctx.font = "10px system-ui";
  for (let pitch = high; pitch >= low; pitch--) {
    const y = 28 + (high - pitch) * H;
    ctx.fillStyle = [1, 3, 6, 8, 10].includes(pitch % 12)
      ? "#111d2d"
      : "#1a293d";
    ctx.fillRect(L, y, roll.width - L, H);
    ctx.fillStyle = "#9eb1cf";
    ctx.fillText(
      keyNames[pitch % 12] + (Math.floor(pitch / 12) - 1),
      4,
      y + 12,
    );
    ctx.strokeStyle = "#24364b";
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(roll.width, y);
    ctx.stroke();
  }
  gridLines(ctx, roll.width, roll.height);
  const original = project.tracks.find((t) => t.id === track.id);
  const pendingOp = pending?.plan.operations.find(
    (o) => o.target_track_id === track.id,
  );
  track.notes.forEach((n, i) => {
    const isSuggestion =
      !!pending &&
      $("preview").checked &&
      (!original ||
        pendingOp?.action === "replace" ||
        i >= original.notes.length);
    const x = L + n.start_beat * W,
      y = 28 + (high - n.pitch) * H;
    ctx.fillStyle = isSuggestion ? "#efbd65" : "#65a9ff";
    ctx.fillRect(x + 1, y + 2, Math.max(3, n.duration_beats * W - 2), H - 4);
    ctx.fillStyle = "#e3efff";
    ctx.fillRect(x + n.duration_beats * W - 4, y + 4, 2, H - 8);
    if (!isSuggestion && i === selectedNote) {
      ctx.strokeStyle = "white";
      ctx.strokeRect(x, y + 1, n.duration_beats * W, H - 2);
    }
  });
  $("editorTitle").textContent = "钢琴卷帘窗 · " + track.name;
  $("selection").textContent =
    selectedNote >= 0 && current()?.notes[selectedNote]
      ? `音符 ${keyNames[current().notes[selectedNote].pitch % 12]} · ${current().notes[selectedNote].start_beat} 拍`
      : "未选中音符";
  const c = timeline.getContext("2d");
  timeline.width = roll.width;
  timeline.height = 28 + p.tracks.length * T;
  c.font = "10px system-ui";
  c.fillStyle = "#111c2c";
  c.fillRect(0, 0, timeline.width, timeline.height);
  gridLines(c, timeline.width, timeline.height);
  p.tracks.forEach((t, i) => {
    const y = 28 + i * T;
    c.strokeStyle = "#2d3c51";
    c.beginPath();
    c.moveTo(0, y);
    c.lineTo(timeline.width, y);
    c.stroke();
    const old = project.tracks.find((o) => o.id === t.id),
      op = pending?.plan.operations.find((o) => o.target_track_id === t.id);
    t.notes.forEach((n, j) => {
      c.fillStyle =
        pending &&
        $("preview").checked &&
        (!old || op?.action === "replace" || j >= old.notes.length)
          ? "#efbd65"
          : "#65a9ff";
      c.fillRect(
        L + n.start_beat * W,
        y + 10 + ((127 - n.pitch) / 127) * 58,
        Math.max(3, n.duration_beats * W - 1),
        5,
      );
    });
  });
  const beat = playing ? playBeat : fromBeat;
  for (const context of [ctx, c]) {
    context.strokeStyle = "#fb758a";
    context.lineWidth = 2;
    context.beginPath();
    context.moveTo(L + beat * W, 25);
    context.lineTo(L + beat * W, context.canvas.height);
    context.stroke();
    context.lineWidth = 1;
  }
}
function noteInputs(n) {
  $("pitch").value = n.pitch;
  $("startBeat").value = n.start_beat;
  $("duration").value = n.duration_beats;
  $("velocity").value = n.velocity;
}
function position(e, canvas) {
  const r = canvas.getBoundingClientRect();
  return { x: e.clientX - r.left, y: e.clientY - r.top };
}
roll.addEventListener(
  "pointerdown",
  safe((e) => {
    if (e.button !== 0) return;
    $("roll").focus();
    const { x, y } = position(e, roll);
    if (y < 28) {
      fromBeat = Math.max(0, Math.floor((x - L) / W));
      engine.stop();
      draw();
      return;
    }
    const t = editable(),
      pitch = high - Math.floor((y - 28) / H),
      beat = (x - L) / W;
    if (x < L || pitch < 0 || pitch > 127) return;
    selectedNote = t.notes.findIndex(
      (n) =>
        n.pitch === pitch &&
        beat >= n.start_beat &&
        beat < n.start_beat + n.duration_beats,
    );
    if (selectedNote >= 0) {
      const n = t.notes[selectedNote];
      noteInputs(n);
      drag = {
        resize: Math.abs(x - (L + (n.start_beat + n.duration_beats) * W)) < 8,
        index: selectedNote,
        original: structuredClone(n),
        snapshot: structuredClone(project),
        x,
        y,
        changed: false,
      };
      roll.setPointerCapture(e.pointerId);
      draw();
    } else {
      const n = {
        pitch,
        start_beat: Math.max(
          0,
          Math.floor(beat / +$("grid").value) * +$("grid").value,
        ),
        duration_beats: +$("duration").value,
        velocity: +$("velocity").value,
      };
      edit((p, track) => track.notes.push(n));
      selectedNote = current().notes.length - 1;
      noteInputs(n);
      draw();
    }
  }),
);
roll.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const { x, y } = position(e, roll),
    step = +$("grid").value;
  const n = { ...drag.original };
  if (drag.resize)
    n.duration_beats = Math.max(
      step,
      Math.round(((x - L) / W - n.start_beat) / step) * step,
    );
  else {
    n.start_beat = Math.max(
      0,
      Math.round((drag.original.start_beat + (x - drag.x) / W) / step) * step,
    );
    n.pitch = Math.max(
      0,
      Math.min(127, drag.original.pitch - Math.round((y - drag.y) / H)),
    );
  }
  try {
    const t = current();
    validateNotes(t.notes.map((v, i) => (i === drag.index ? n : v)));
    t.notes[drag.index] = n;
    drag.changed = JSON.stringify(n) !== JSON.stringify(drag.original);
    noteInputs(n);
    draw();
  } catch (e) {
    status(e.message);
  }
});
function endDrag() {
  if (drag?.changed) {
    history.push(drag.snapshot);
    future.length = 0;
    revision++;
    engine.stop();
    persist();
    render();
  }
  drag = null;
}
roll.addEventListener("pointerup", endDrag);
roll.addEventListener("pointercancel", () => {
  if (drag) {
    project = drag.snapshot;
    drag = null;
    render();
  }
});
timeline.addEventListener("click", (e) => {
  const { x, y } = position(e, timeline);
  if (y < 28) {
    fromBeat = Math.max(0, Math.floor((x - L) / W));
    engine.stop();
    draw();
  } else {
    const t = view().tracks[Math.floor((y - 28) / T)];
    if (t) selectTrack(t.id);
  }
});
$("update").onclick = safe(() => {
  const index = selectedNote;
  if (index < 0) throw Error("请先选择音符");
  edit(
    (p, t) =>
      (t.notes[index] = {
        pitch: +$("pitch").value,
        start_beat: +$("startBeat").value,
        duration_beats: +$("duration").value,
        velocity: +$("velocity").value,
      }),
  );
  selectedNote = index;
  draw();
});
$("delete").onclick = safe(() => {
  const index = selectedNote;
  if (index < 0) throw Error("请先选择音符");
  edit((p, t) => t.notes.splice(index, 1));
});
$("addTrack").onclick = safe(() => {
  const next = structuredClone(project),
    t = newTrack("声部 " + (next.tracks.length + 1));
  next.tracks.push(t);
  change(next);
  selectTrack(t.id);
});
$("duplicate").onclick = safe(() => {
  const t = editable(),
    copy = {
      ...structuredClone(t),
      id: crypto.randomUUID(),
      name: t.name + " 副本",
    };
  const next = structuredClone(project);
  next.tracks.push(copy);
  change(next);
  selectTrack(copy.id);
});
$("deleteTrack").onclick = safe(() => {
  editable();
  if (project.tracks.length === 1)
    throw Error("至少保留一条轨道，可删除其音符或新建工程");
  const next = structuredClone(project);
  next.tracks = next.tracks.filter((t) => t.id !== selectedId);
  change(next);
});
$("quantize").onclick = safe(() =>
  edit((p, t) => {
    const step = +$("grid").value;
    t.notes = t.notes.map((n) => ({
      ...n,
      start_beat: Math.round(n.start_beat / step) * step,
      duration_beats: Math.max(
        step,
        Math.round(n.duration_beats / step) * step,
      ),
    }));
  }),
);
for (const id of [
  "tempo",
  "numerator",
  "denominator",
  "tonic",
  "mode",
  "chords",
])
  $(id).addEventListener(
    "change",
    safe(() => {
      const next = structuredClone(project);
      if (id === "mode") next.minor = $(id).value === "minor";
      else next[id] = id === "chords" ? $(id).value : +$(id).value;
      try {
        change(next);
      } catch (e) {
        syncControls();
        throw e;
      }
    }),
  );
function restore(stack, other) {
  if (!stack.length) return;
  other.push(structuredClone(project));
  invalidate();
  project = stack.pop();
  selectedId = project.tracks[0].id;
  persist();
  render();
}
$("undo").onclick = () => restore(history, future);
$("redo").onclick = () => restore(future, history);
$("newProject").onclick = () => {
  change(emptyProject());
  fromBeat = 0;
  render();
  status("已新建空白工程，可让 Agent 从零创作。");
};
$("example").onclick = () => {
  const p = emptyProject();
  p.title = "练习旋律";
  p.tracks[0].notes = example();
  change(p);
  fromBeat = 0;
  render();
  $("task").value = "accompany";
  status("已载入一条练习旋律。点击“给我配伴奏”，让 Agent 生成其他声部。");
};
function download(data, name, type) {
  const url = URL.createObjectURL(new Blob([data], { type })),
    a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("saveProject").onclick = () => {
  download(
    JSON.stringify(project, null, 2),
    "作品工程.json",
    "application/json",
  );
  status("已保存正式工程（不含未接受建议）；包括全部声部、音色及混音设置。");
};
$("export").onclick = safe(() => {
  if (!project.tracks.some((t) => t.notes.length))
    throw Error("正式工程尚无音符，请先接受建议或手动录入");
  download(exportProjectMidi(project), "多轨作品.mid", "audio/midi");
  status(
    "已导出全部正式声部，不包含未接受建议。静音/独奏是试听设置，不会删掉导出轨道。",
  );
});
$("openProject").onchange = safe(async () => {
  const file = $("openProject").files[0];
  if (!file) return;
  if (file.size > 2000000) throw Error("工程文件超过 2 MB");
  const next = validateProject(JSON.parse(await file.text()));
  change(next);
  fromBeat = 0;
  render();
  status("工程已打开。");
});
$("file").onchange = safe(async () => {
  const file = $("file").files[0];
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) throw Error("MIDI 文件超过 10 MB");
  change(projectFromMidi(await file.arrayBuffer()));
  fromBeat = 0;
  render();
  $("task").value = "accompany";
  status("所有 MIDI 声部已导入，可选择轨道编辑和配伴奏。");
});
$("play").onclick = safe(async () => {
  const p = view();
  if (!p.tracks.some((t) => t.notes.length)) throw Error("没有可播放的音符");
  await engine.play(p, { from: fromBeat, loop: $("loop").checked });
  status(
    pending && $("preview").checked
      ? "正在播放完整工程与 Agent 建议预览"
      : "正在播放全部可听声部",
  );
});
$("stop").onclick = () => {
  engine.stop();
  status("已停止播放。");
};
$("loop").onchange = () => (engine.loop = $("loop").checked);
$("preview").onchange = () => {
  engine.stop();
  if (!view().tracks.some((t) => t.id === selectedId))
    selectedId = project.tracks[0].id;
  renderTracks();
  draw();
};
function cancel() {
  revision++;
  engine.stop();
  clearPending();
  render();
  status("已取消 Agent 建议，正式工程未变。");
}
function accept() {
  if (!pending) return;
  validatePlan(pending.plan, pending.input);
  const next = structuredClone(previewProject);
  change(next);
  message("已执行这些轨道操作。你可以试听、继续修改，或点击撤销。");
  status("Agent 建议已写入工程；可以撤销或导出多轨 MIDI。");
}
$("accept").onclick = safe(accept);
$("acceptTop").onclick = safe(accept);
$("cancel").onclick = cancel;
$("cancelTop").onclick = cancel;
$("roll").addEventListener(
  "keydown",
  safe((e) => {
    if (e.key === "Tab" && pending) {
      e.preventDefault();
      accept();
    } else if (e.key === "Escape") {
      e.preventDefault();
      cancel();
    } else if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      $("delete").click();
    }
  }),
);
document.addEventListener("keydown", (e) => {
  if (e.target.matches("input,textarea,select")) return;
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    (e.shiftKey ? $("redo") : $("undo")).click();
  } else if (e.code === "Space") {
    e.preventDefault();
    (playing ? $("stop") : $("play")).click();
  }
});
for (const button of document.querySelectorAll("[data-prompt]"))
  button.onclick = () => {
    revision++;
    engine.stop();
    clearPending();
    render();
    $("task").value = button.dataset.task;
    $("requirements").value = button.dataset.prompt;
  };
for (const id of ["predictionMode", "task", "bars", "requirements"])
  $(id).addEventListener(id === "requirements" ? "input" : "change", () => {
    revision++;
    engine.stop();
    clearPending();
    render();
    modeInfo();
  });
$("predict").onclick = safe(async () => {
  if (busy) return;
  endDrag();
  if (pending) throw Error("请先接受或取消上次建议");
  const request = {
    project: structuredClone(project),
    selected_track_id: selectedId,
    task: $("task").value,
    bars: +$("bars").value,
    requirements: $("requirements").value,
  };
  const input = agentInput(request),
    rev = revision,
    mode = $("predictionMode").value;
  busy = true;
  $("predict").disabled = true;
  message("你：" + input.requirements);
  status(
    mode === "ai"
      ? "AI Agent 正在规划声部、生成音符并验证…"
      : "正在运行规则流程演示（不是 AI）…",
  );
  try {
    let res;
    try {
      res = await fetch("/api/agent", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...request, mode }),
      });
    } catch {
      throw Error("无法连接后端，请检查程序是否正在运行");
    }
    const data = await res.json();
    if (!res.ok) throw Error(data.error || "Agent 请求失败");
    if (rev !== revision) {
      message("该请求已过期，结果未写入工程。");
      return;
    }
    validatePlan(data.plan, input);
    pending = { plan: data.plan, input, mode, metadata: data };
    previewProject = applyPlan(project, data.plan);
    $("planSummary").textContent = data.plan.summary;
    $("planOperations").replaceChildren(
      ...data.plan.operations.map((op) => {
        const li = document.createElement("li");
        li.textContent = `${{ create: "新建声部", append: "追加音符", replace: "重写轨道" }[op.action]}：${op.name} · ${instruments[op.instrument].name} · ${op.notes.length} 个音符`;
        return li;
      }),
    );
    $("proposal").hidden = false;
    message(
      `${mode === "ai" ? "AI Agent" : "规则演示"}：${data.plan.summary}\n验证通过 · ${data.attempt_count} 次生成 · ${data.duration_ms} ms`,
    );
    render();
    status("建议已生成。可以选择新声部查看音符，播放完整预览，再接受或取消。");
  } catch (e) {
    if (rev === revision) {
      message("生成失败：" + e.message);
      status("错误：" + e.message + " 正式工程已保留。");
    }
  } finally {
    busy = false;
    $("predict").disabled = false;
  }
});
function modeInfo() {
  $("aiInfo").textContent =
    $("predictionMode").value === "ai"
      ? `模型：${config?.model || "由后端配置"}。${config?.ai_configured ? "密钥已配置，尚需 API 权限正常" : "后端未配置密钥，请在 .env 中填写 OPENAI_API_KEY"}。会发送当前多轨工程及创作要求。`
      : "规则流程演示：不调用模型，按和弦与任务生成轨道，不完整理解自然语言。";
}
fetch("/api/config")
  .then((r) => r.json())
  .then((c) => {
    config = c;
    modeInfo();
  })
  .catch(modeInfo);
render();
modeInfo();
