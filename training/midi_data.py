"""Read MIDI beats without discarding original GM instruments. No audio is required."""
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path
import mido


def read_midi(path):
    mid = mido.MidiFile(path)
    if mid.type not in (0, 1) or mid.ticks_per_beat <= 0:
        raise ValueError("仅支持PPQ格式0/1 MIDI")
    tracks, tempos, meters = [], [(0., 120.)], [(0., (4, 4))]
    for source in mid.tracks:
        name = next((m.name for m in source if m.type == "track_name"), "")
        tick, programs, active, groups = 0, defaultdict(int), defaultdict(deque), defaultdict(list)
        for msg in source:
            tick += msg.time
            beat = tick / mid.ticks_per_beat
            if msg.type == "set_tempo":
                tempos.append((beat, mido.tempo2bpm(msg.tempo)))
            elif msg.type == "time_signature":
                meters.append((beat, (msg.numerator, msg.denominator)))
            elif msg.type == "program_change":
                programs[msg.channel] = msg.program
            elif msg.type == "note_on" and msg.velocity > 0:
                active[(msg.channel, msg.note)].append((beat, msg.velocity, programs[msg.channel]))
            elif msg.type in ("note_on", "note_off"):
                key = (msg.channel, msg.note)
                if not active[key]:
                    continue
                start, velocity, program = active[key].popleft()
                if beat > start:
                    groups[(msg.channel, program)].append({"pitch": msg.note, "start_beat": start, "duration_beats": beat - start, "velocity": velocity})
        if any(active.values()):
            raise ValueError("有未结束的音符，拒绝用文件末尾伪造时值")
        for (channel, program), notes in groups.items():
            if notes:
                tracks.append({"name": name, "program": program, "is_drum": channel == 9, "notes": sorted(notes, key=lambda n: (n["start_beat"], n["pitch"]))})
    def compact(values):
        out = {}
        for time, value in values:
            out[round(time, 8)] = value
        return sorted(out.items())
    tempos, meters = compact(tempos), compact(meters)
    return {"tracks": tracks, "tempos": tempos, "meter": meters[0][1], "meters": meters}


def polyphony(track):
    end, overlaps = -1., 0
    for n in track["notes"]:
        overlaps += n["start_beat"] < end - 1e-6
        end = max(end, n["start_beat"] + n["duration_beats"])
    return overlaps / max(1, len(track["notes"]))


def select_band(tracks):
    """Role labels are explicit heuristics, not verified melody annotations."""
    drums = [t for t in tracks if t["is_drum"]]
    bass = [t for t in tracks if not t["is_drum"] and 32 <= t["program"] <= 39 and polyphony(t) <= .15]
    other = [t for t in tracks if not t["is_drum"] and not 32 <= t["program"] <= 39]
    leads = [t for t in other if polyphony(t) <= .15 and len(t["notes"]) >= 4]
    if not (drums and bass and len(other) >= 2 and leads):
        raise ValueError("缺少可用的旋律候选、和声、GM贝斯或鼓轨道")
    lead = max(leads, key=lambda t: sum(n["pitch"] for n in t["notes"]) / len(t["notes"]))
    harmonies = [t for t in other if t is not lead]
    harmony = max(harmonies, key=lambda t: (polyphony(t), len(t["notes"])))
    selected = [("melody", lead), ("accompaniment", harmony), ("bass", max(bass, key=lambda t: len(t["notes"]))), ("drums", max(drums, key=lambda t: len(t["notes"])))]
    counters = [t for t in leads if t is not lead and t is not harmony]
    if counters:
        selected.append(("counter", max(counters, key=lambda t: len(t["notes"]))))
    return [{**tr, "role": role} for role, tr in selected]


def fingerprint(tracks):
    normalized = []
    first = min(n["start_beat"] for t in tracks for n in t["notes"])
    for t in tracks:
        normalized.append((t["program"], t["is_drum"], [(n["pitch"], round(n["start_beat"] - first, 6), round(n["duration_beats"], 6)) for n in t["notes"]]))
    return hashlib.sha256(json.dumps(sorted(normalized), separators=(",", ":")).encode()).hexdigest()


def select_quartet(tracks):
    """Preserve score order: violin I, violin II, viola, cello. No fabricated drums."""
    if len(tracks) != 4 or any(t["is_drum"] for t in tracks):
        raise ValueError("四重奏必须恰有四个非鼓声部；不自动猜测或合并")
    if [t["program"] for t in tracks] != [40, 40, 41, 42]:
        raise ValueError("四重奏GM乐器或顺序不符，需要人工核对，不能用音高猜测声部")
    parts = [{**t, "role": r} for t, r in zip(tracks, ("melody", "counter", "accompaniment", "bass"))]
    return [parts[i] for i in (0, 2, 3, 1)]
