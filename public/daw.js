import { reviewMusic } from "./music-review.js";
import { SCENES } from "./composition-presets.js";
import { ensembleExample } from "./ensemble-example.js";
import { voicesNear, balancedMix, ROLES } from "./music-context.js";
import {
  workflowInput,
  validateWorkflowPlan,
  WORKFLOWS,
} from "./music-workflows.js";
import { nextInput, decodeCandidates } from "./next-note.js";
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
let nextTimer = null,
  nextController = null,
  workflowController = null;
let nextVariation = 0;
let lastMusicReport = null;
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
function updatePerformance() {
  engine.setPerformance($("performanceMode").value === "phrase", $("pianoRoom").checked);
}
$("performanceMode").onchange = updatePerformance;
$("pianoRoom").onchange = updatePerformance;
$("pianoTest").onclick = safe(async () => {
  const track = newTrack("钢琴音色测试", "piano", "melody");
  track.notes = [60, 64, 67, 72, 71, 67, 64, 60].map((pitch, i) => ({
    pitch, start_beat: i * 0.5, duration_beats: i === 7 ? 1.5 : 0.45,
    velocity: [55, 62, 72, 86, 77, 68, 58, 50][i],
  }));
  const audition = { ...emptyProject(), tempo: 80, bars: 2, tracks: [track] };
  updatePerformance();
  await engine.play(audition);
  $("pianoSource").textContent = "已加载：Salamander 立体声钢琴 · " +
    ($("pianoRoom").checked ? "小厅空间" : "干声") + "；测试乐句未写入工程";
  status("钢琴音色测试：固定同一乐句，可关闭空间对比；不是模型生成音乐。");
});
const W = 42,
  H = 17,
  L = 55,
  T = 112;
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
  if (pending?.local) clearPending();
  if (pending) throw Error("请先接受或取消 Agent 建议，再编辑工程");
  const t = current();
  if (!t) throw Error("请先选择正式轨道");
  return t;
}
function clearPending() {
  pending = null;
  previewProject = null;
  $("proposal").hidden = true;
  $("nextCandidates").replaceChildren();
  if (!current()) selectedId = project.tracks[0].id;
  selectedNote = -1;
}
function invalidate() {
  clearTimeout(nextTimer);
  nextController?.abort();
  workflowController?.abort();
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
  scheduleNext();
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
  $("cancelTop").disabled = !pending && !workflowController;
  $("cancelTop").textContent =
    workflowController && !pending ? "取消生成" : "取消建议";
}
function render() {
  syncControls();
  renderTracks();
  draw();
}
function selectTrack(id) {
  if (pending?.local) clearPending();
  selectedId = id;
  selectedNote = -1;
  renderTracks();
  draw();
  revision++;
  scheduleNext();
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
    const role = document.createElement("select");
    role.className = "role";
    role.setAttribute("aria-label", t.name + "声部角色");
    for (const [id, label] of Object.entries(ROLES))
      role.add(new Option(label, id));
    role.value = t.role;
    role.disabled = !!pending;
    role.onchange = safe(() => {
      selectedId = t.id;
      edit((p, track) => {
        track.role = role.value;
      });
    });
    row.append(role);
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
    clearTimeout(nextTimer);
    nextController?.abort();
    revision++;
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
  scheduleNext();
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
$("ensembleExample").onclick = safe(() => {
  change(ensembleExample());
  selectedId = project.tracks[0].id;
  render();
  status(
    "已载入人工编写的八小节五声部示例，可直接播放。它不是模型生成结果，也不会在模型失败时自动填入。",
  );
});
$("example").onclick = () => {
  const p = emptyProject();
  p.title = "练习旋律";
  p.tracks[0].notes = example();
  change(p);
  fromBeat = 0;
  render();
  $("task").value = "accompany";
  status(
    "已载入练习旋律。在左侧选择自动续写、和弦伴奏、贝斯或对旋律，再点击创作按钮。",
  );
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
  clearTimeout(nextTimer);
  nextController?.abort();
  workflowController?.abort();
  revision++;
  engine.stop();
  clearPending();
  render();
  status("已取消 Agent 建议，正式工程未变。");
}
function accept() {
  if (!pending) return;
  const isLocal = !!pending.local,
    isWorkflow = !!pending.workflow;
  if (!pending.local) validatePlan(pending.plan, pending.input);
  const next = structuredClone(previewProject);
  change(next);
  message("已执行这些轨道操作。你可以试听、继续修改，或点击撤销。");
  status("Agent 建议已写入工程；可以撤销或导出多轨 MIDI。");
  if (isLocal && !isWorkflow) {
    status("已接受一个预测音符，可撤销。");
    if ($("autoNext").checked) {
      clearTimeout(nextTimer);
      predictNext().catch((e) => status("本地预测失败：" + e.message));
    }
  }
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
    $("preview").checked = true;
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

function scheduleNext() {
  clearTimeout(nextTimer);
  nextController?.abort();
  if (
    $("creativeTask").value !== "next" ||
    !$("autoNext").checked ||
    !current()?.notes.length ||
    (pending && !pending.local)
  )
    return;
  nextTimer = setTimeout(
    () => predictNext().catch((e) => status("本地预测失败：" + e.message)),
    180,
  );
}
function captureNext() {
  const t = current();
  if (!t?.notes.length) throw Error("请先在选中轨道输入或导入旋律");
  return nextInput({
    notes: t.notes,
    tempo: project.tempo,
    numerator: project.numerator,
    denominator: project.denominator,
    tonic: $("conditionKey").checked ? project.tonic : null,
    minor: project.minor,
    chords: $("conditionChords").checked ? project.chords : "",
    context: [],
    voices: $("useVoices").checked
      ? voicesNear(
          project,
          t.id,
          Math.max(...t.notes.map((n) => n.start_beat + n.duration_beats)),
          Math.max(...t.notes.map((n) => n.start_beat + n.duration_beats)) +
            (project.numerator * 4) / project.denominator,
        )
      : [],
    role: t.role,
    variation: nextVariation,
    style: $("musicStyle").value,
    density: $("musicDensity").value,
  });
}
async function predictNext() {
  if (pending && !pending.local) throw Error("请先接受或取消 Agent 的多轨建议");
  const input = captureNext(),
    trackId = selectedId,
    rev = revision;
  nextController?.abort();
  const controller = new AbortController();
  nextController = controller;
  $("nextNote").disabled = true;
  $("localInfo").textContent = "正在预测一个音符；首次加载模型可能较慢…";
  try {
    const at = performance.now();
    const res = await fetch("/api/local/next", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
      signal: controller.signal,
    });
    const data = await res.json();
    if (!res.ok) throw Error(data.error || "本地请求失败");
    if (controller.signal.aborted || revision !== rev || selectedId !== trackId)
      return;
    if (
      !Array.isArray(data.candidates) ||
      !data.candidates.length ||
      data.candidates.length > 3
    )
      throw Error("本地候选结构无效");
    for (const n of data.candidates) {
      validateNotes([...input.notes, n]);
      if (
        n.start_beat <
        Math.max(...input.notes.map((v) => v.start_beat + v.duration_beats)) -
          1e-8
      )
        throw Error("候选不在原旋律之后");
    }
    $("localInfo").textContent =
      `${data.model} · 端到端 ${(performance.now() - at).toFixed(1)} ms · ${data.cache_hit ? "候选缓存命中" : "本次模型推理"} · 未验证音乐质量，候选不是概率排序`;
    const buttons = data.candidates.map((n, i) => {
      const button = document.createElement("button");
      button.textContent = `候选 ${i + 1}：${keyNames[n.pitch % 12]}${Math.floor(n.pitch / 12) - 1} · ${n.duration_beats.toFixed(2)} 拍`;
      const assessment = data.assessments?.[i];
      if (assessment) {
        const info = document.createElement("small");
        info.textContent = assessment.reasons.join(" · ") + "（规则评估）";
        button.append(info);
      }
      button.onclick = () => chooseNext(n, input, trackId, buttons, i);
      button.ondblclick = safe(() =>
        engine.audition(current(), n, project.tempo),
      );
      return button;
    });
    chooseNext(data.candidates[0], input, trackId, buttons, 0);
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        if (revision === rev && pending?.local)
          $("localInfo").textContent =
            `${data.model} · 建议显示 ${(performance.now() - at).toFixed(1)} ms · ${data.cache_hit ? "缓存命中" : "模型推理"} · 未验证音乐质量；候选不是校准概率`;
      }),
    );
    status(
      "下一音符建议已显示；Tab 接受、Esc 取消，也可以继续输入自己的音符。",
    );
  } catch (e) {
    if (e.name !== "AbortError" && revision === rev) {
      $("localInfo").textContent = e.message;
      throw e;
    }
  } finally {
    if (nextController === controller) {
      $("nextNote").disabled = false;
      nextController = null;
    }
  }
}
function chooseNext(note, input, trackId, buttons, index) {
  if (
    selectedId !== trackId ||
    JSON.stringify(captureNext().notes) !== JSON.stringify(input.notes)
  )
    return;
  const t = current();
  const plan = {
    summary: "本地 LLM 下一音符候选（实验，尚未验证音乐质量）",
    operations: [
      {
        action: "append",
        target_track_id: t.id,
        name: t.name,
        role: t.role,
        instrument: t.instrument,
        notes: [note],
      },
    ],
  };
  pending = { local: true, plan };
  previewProject = applyPlan(project, plan);
  $("preview").checked = true;
  $("proposal").hidden = false;
  $("planSummary").textContent = plan.summary;
  $("planOperations").replaceChildren();
  buttons.forEach((b, i) => b.classList.toggle("primary", i === index));
  $("nextCandidates").replaceChildren(...buttons);
  render();
}
$("nextNote").onclick = safe(predictNext);
$("autoNext").onchange = scheduleNext;
$("conditionChords").onchange = () => {
  revision++;
  clearPending();
  scheduleNext();
};
$("conditionKey").onchange = () => {
  revision++;
  clearPending();
  scheduleNext();
};
$("checkLocal").onclick = safe(async () => {
  const res = await fetch("/api/local/status"),
    s = await res.json();
  $("arrangerInfo").textContent = s.available
    ? `编曲模型：${s.arrangement_model || s.model} · ${s.arrangement_ready ? "已安装（尚不代表音乐质量达标）" : "尚未安装，请点击下载编曲模型"}`
    : "请先打开 Ollama，再检查或下载编曲模型。";
  $("localInfo").textContent = s.available
    ? (s.model_ready ? "本地模型已安装：" : "模型尚未下载：") +
      s.model +
      "。这只确认安装状态，不代表预测质量或速度达标。"
    : s.error;
});

function region() {
  const unit = (project.numerator * 4) / project.denominator;
  const bar = +$("regionBar").value,
    bars = +$("creativeBars").value;
  if (
    !Number.isInteger(bar) ||
    bar < 1 ||
    bar > 64 ||
    !Number.isInteger(bars) ||
    bars < 1 ||
    bars > 8
  )
    throw Error("区域设置无效");
  return { from: (bar - 1) * unit, to: (bar - 1 + bars) * unit };
}
async function generateWorkflow() {
  if ($("creativeTask").value === "next") return predictNext();
  if (pending) throw Error("请先接受或取消当前建议");
  const r = region();
  const request = {
    project: structuredClone(project),
    selected_track_id: selectedId,
    task: $("creativeTask").value,
    bars: +$("creativeBars").value,
    region_start: r.from,
    style: $("musicStyle").value,
    scene: $("musicScene").value,
    palette: $("musicPalette").value,
    want_counter: $("wantCounter").checked,
    seed: crypto.getRandomValues(new Uint32Array(1))[0] % 2147483645,
    density: $("musicDensity").value,
    use_key: $("conditionKey").checked,
    use_chords: $("conditionChords").checked,
    use_voices: $("useVoices").checked,
  };
  const input = workflowInput(request),
    rev = revision;
  if (input.analysis) {
    const a = input.analysis;
    $("musicDetails").hidden = false;
    $("musicBasis").textContent =
      `目标：${SCENES[input.scene].name} / ${$("musicStyle").selectedOptions[0].textContent}（创作条件，未识别风格）。依据 ${a.note_count} 个旋律音符、${a.support_note_count || 0} 个已知和声/低音音符；${a.key.source === "user" ? "指定调性" : a.key.source === "project_starting_point" ? "空白工程的调性起点" : "调性估计"}：${a.key.chosen.name}${a.key.ambiguous ? "（不确定）" : ""}。${a.motifs.repeated.length ? `发现 ${a.motifs.repeated.length} 个重复动机` : a.motifs.seed ? "未发现精确重复，使用末尾片段作为动机种子" : "没有已有主题，由模型建立新动机"}；和声参考：${a.harmony.map((h) => (h.chord?.label || "模型创作") + (h.source === "user" ? "[指定]" : h.ambiguous ? "?" : "")).join(" | ")}。? 表示不确定；推断可供模型调整，不是固定和弦歌曲库。`;
    $("musicReview").replaceChildren();
    lastMusicReport = null;
    $("exportMusicReport").disabled = true;
  } else $("musicDetails").hidden = true;

  workflowController?.abort();
  const controller = new AbortController();
  workflowController = controller;
  $("makeMusic").disabled = true;
  syncControls();
  $("workflowStatus").textContent =
    "正在生成声部，请稍候。原旋律保留，成功后将显示可接受的建议。";
  status("正在根据旋律与声部上下文生成建议；短句与编曲不是实时预测…");
  try {
    const res = await fetch("/api/local/arrange", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
      signal: controller.signal,
    });
    if (res.status === 404)
      throw Error(
        "当前运行的后端没有编曲接口。请停止旧程序，在最新版文件夹重新启动。",
      );
    let data;
    try {
      data = await res.json();
    } catch {
      throw Error("编曲接口未返回有效 JSON，请确认启动的是最新版后端。");
    }
    if (!res.ok) throw Error(data.error || "本地声部生成失败");
    if (revision !== rev || controller.signal.aborted) return;
    validateWorkflowPlan(data.plan, input);
    pending = { local: true, workflow: true, plan: data.plan, input };
    if (input.analysis) {
      const review = reviewMusic(data.plan, input);
      lastMusicReport = {
        version: "music-evidence-v1",
        generated_at: new Date().toISOString(),
        source: "local_llm",
        model: data.model,
        seed: data.seed ?? input.seed,
        input,
        analysis: input.analysis,
        voice_plan: input.voice_plan,
        plan: data.plan,
        review,
        latency_ms: data.latency_ms,
        attempts: data.attempts ?? null,
        style_recognized: false,
      };
      $("exportMusicReport").disabled = false;
      const messages = [
        ...input.analysis.warnings,
        ...review.issues.map((i) => i.message),
      ];
      if (!messages.length)
        messages.push(
          "未触发当前音乐关系警告；这不代表音乐好听或目标风格已达标。",
        );
      $("musicReview").replaceChildren(
        ...messages.map((text) => {
          const li = document.createElement("li");
          li.textContent = text;
          return li;
        }),
      );
    }
    previewProject = applyPlan(project, data.plan);
    $("preview").checked = true;
    const originals = new Set(project.tracks.map((t) => t.id));
    for (const t of previewProject.tracks)
      if (!originals.has(t.id)) {
        t.volume = {
          melody: 0.7,
          counter: 0.5,
          accompaniment: 0.38,
          bass: 0.5,
          drums: 0.35,
        }[t.role];
        t.pan =
          t.role === "counter" ? 0.25 : t.role === "accompaniment" ? -0.2 : 0;
      }
    $("proposal").hidden = false;
    $("planSummary").textContent = data.plan.summary;
    $("planOperations").replaceChildren(
      ...data.plan.operations.map((o) => {
        const li = document.createElement("li");
        li.textContent = `${o.action === "create" ? "新增声部" : "追加音符"}：${o.name} · ${o.notes.length} 个音符`;
        return li;
      }),
    );
    $("localInfo").textContent =
      `${data.model} · ${(data.latency_ms / 1000).toFixed(1)} 秒 · 建议未接受，音乐效果请试听比较`;
    render();
    $("workflowStatus").textContent =
      "生成成功：" +
      data.plan.operations
        .map(
          (o) =>
            `${o.action === "create" ? "新增声部" : "追加音符"}「${o.name}」${o.notes.length}个音符`,
        )
        .join("；") +
      "。请试听，再点击顶部“接受 Agent 建议”。";
    status("原旋律保留。可听原版/建议，或单独试听新声部；接受后才加入工程。");
  } catch (e) {
    if (controller.signal.aborted && workflowController === controller)
      $("workflowStatus").textContent = "已取消生成，原工程保留。";
    if (e.name !== "AbortError" && revision === rev) throw e;
  } finally {
    if (workflowController === controller) {
      workflowController = null;
      $("makeMusic").disabled = false;
      syncControls();
    }
  }
}
$("makeMusic").onclick = safe(async () => {
  try {
    await generateWorkflow();
  } catch (e) {
    $("workflowStatus").textContent =
      "生成失败：" + e.message + "。原工程未修改。";
    throw e;
  }
});
for (const id of [
  "creativeTask",
  "creativeBars",
  "regionBar",
  "musicStyle",
  "musicScene",
  "musicPalette",
  "wantCounter",
  "musicDensity",
  "useVoices",
])
  $(id).onchange = () => {
    syncCreativeControls();
    revision++;
    clearTimeout(nextTimer);
    nextController?.abort();
    workflowController?.abort();
    clearPending();
    render();
    scheduleNext();
  };
$("balanceMix").onclick = safe(() => {
  editable();
  change(balancedMix(project));
  status("已按声部角色平衡音量，未修改任何音符；可撤销。");
});
function auditionProject(include) {
  return include && pending ? previewProject : project;
}
$("hearTrack").onclick = safe(async () => {
  const p = structuredClone(view()),
    t = p.tracks.find((t) => t.id === selectedId);
  if (!t?.notes.length) throw Error("此声部没有音符");
  p.tracks = [{ ...t, mute: false, solo: false }];
  await engine.play(p, { from: 0, loop: false });
  status("只试听选中声部：" + t.name);
});
$("hearRegion").onclick = safe(async () => {
  const p = view(),
    r = region();
  if (
    !p.tracks.some((t) =>
      t.notes.some(
        (n) => n.start_beat < r.to && n.start_beat + n.duration_beats > r.from,
      ),
    )
  )
    throw Error("所选区域没有音符");
  await engine.play(p, { from: r.from, to: r.to, loop: $("loop").checked });
  status("正在试听所选区域。");
});
for (const [id, include] of [
  ["compareOriginal", false],
  ["compareSuggestion", true],
])
  $(id).onclick = safe(async () => {
    const p = auditionProject(include);
    if (!p.tracks.some((t) => t.notes.length)) throw Error("此版本没有音符");
    await engine.play(p, { from: 0, loop: false });
    status(include ? "B：试听建议版本（未接受）" : "A：试听原工程");
  });
$("sampleFile").onchange = safe(async () => {
  const file = $("sampleFile").files[0],
    t = current();
  if (!file || !t) return;
  if (file.size > 10 * 1024 * 1024) throw Error("采样超过10 MB");
  await engine.loadSample(
    t.id,
    await file.arrayBuffer(),
    +$("sampleRoot").value,
  );
  $("sampleInfo").textContent =
    "已为 " +
    t.name +
    " 载入 " +
    file.name +
    "。只在本次会话使用，保存的工程不含自定义采样；可恢复内置音色。";
});
$("clearSample").onclick = () => {
  if (current()) engine.clearSample(current().id);
  $("sampleInfo").textContent = "已恢复内置多采样音色（鼓组使用合成音色）。";
};

$("moreCandidates").onclick = safe(async () => {
  nextVariation = (nextVariation + 1) % 10001;
  revision++;
  clearPending();
  render();
  await predictNext();
});

function syncCreativeControls() {
  const joint = ["ensemble", "compose", "continue_all"].includes(
    $("creativeTask").value,
  );
  $("creativeBars").max = joint ? "8" : "4";
  if (+$("creativeBars").value > +$("creativeBars").max)
    $("creativeBars").value = "2";
  $("wantCounter").closest("label").hidden = !["ensemble", "compose"].includes(
    $("creativeTask").value,
  );

  const next = $("creativeTask").value === "next";
  $("musicScene").closest("label").hidden = next;
  $("musicPalette").closest("label").hidden = next;
  $("makeMusic").hidden = next;
  $("nextNote").hidden = !next;
  $("moreCandidates").hidden = !next;
  $("autoNext").closest("label").hidden = !next;
  document.querySelector(".region-controls").hidden = next;
  $("makeMusic").textContent =
    WORKFLOWS[$("creativeTask").value] + " · 生成建议";
}
syncCreativeControls();

$("sampleRoot").onchange = safe(() => {
  if (current()) engine.setSampleRoot(current().id, +$("sampleRoot").value);
});

$("installArranger").onclick = safe(async () => {
  $("installArranger").disabled = true;
  $("arrangerInfo").textContent =
    "正在下载编曲模型，可能需要数分钟。请保持 Ollama 和终端运行。";
  try {
    const res = await fetch("/api/local/install-arranger", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    const data = await res.json();
    if (!res.ok) throw Error(data.error || "编曲模型下载失败");
    $("arrangerInfo").textContent =
      `编曲模型 ${data.model} 已安装，可以生成完整编配。`;
  } catch (e) {
    $("arrangerInfo").textContent = e.message;
    throw e;
  } finally {
    $("installArranger").disabled = false;
  }
});

$("exportMusicReport").onclick = () => {
  if (!lastMusicReport) return;
  download(
    JSON.stringify(lastMusicReport, null, 2),
    "音乐生成对比报告.json",
    "application/json",
  );
};
