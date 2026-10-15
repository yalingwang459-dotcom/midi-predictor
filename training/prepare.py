"""Prepare author-split, song-deduplicated Slakh MIDI windows. Does not generate training music."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import yaml
from .midi_data import read_midi, select_band, fingerprint
from .tokenizer import TPB, MAX_TICKS, example

ROOT = Path(__file__).parent


def windows(song, song_id, bars=2):
    # Restart the bar grid at each true meter change; never cross that boundary.
    meters = []
    for start, value in song.get("meters", [(0., song["meter"]) ]):
        if not meters or tuple(value) != tuple(meters[-1][1]):
            meters.append((start, value))
    total = max(note["start_beat"] + note["duration_beats"] for t in song["tracks"] for note in t["notes"])
    for i, (start, value) in enumerate(meters):
        end = meters[i+1][0] if i+1 < len(meters) else total
        yield from fixed_meter_windows({**song, "meter": value}, song_id, bars, start, end)


def fixed_meter_windows(song, song_id, bars, start, total):
    n, d = song["meter"]
    beats = bars * n * 4 / d
    length = round(beats * TPB)
    if not 1 <= length <= MAX_TICKS:
        raise ValueError("该拍号的窗口超出音乐词表长度")
    while start + beats <= total + 1e-6:
        end = start + beats
        if any(start < boundary < end for boundary in song.get("window_boundaries_beats", [])):
            start = end
            continue
        # Time is always PPQ beats. Skip windows crossing an actual tempo change.
        if any(start < t < end and abs(bpm - song["tempos"][i-1][1]) > 1e-3 for i,(t,bpm) in enumerate(song["tempos"]) if i > 0):
            start = end
            continue
        tempo = [b for t, b in song["tempos"] if t <= start][-1]
        tracks = []
        for tr in song["tracks"]:
            notes, last_end = [], {}
            for note in tr["notes"]:
                if note["start_beat"] >= end or note["start_beat"] + note["duration_beats"] <= start:
                    continue
                a = max(0, round((note["start_beat"] - start) * TPB))
                b = min(length, round((note["start_beat"] + note["duration_beats"] - start) * TPB))
                a = max(a, last_end.get(note["pitch"], 0))
                if b <= a:
                    continue
                notes.append({"p": note["pitch"], "t": a, "d": b - a, "v": note["velocity"]})
                last_end[note["pitch"]] = b
            tracks.append({"role": tr["role"], "program": tr["program"], "notes": notes})
        if all(len(t["notes"]) >= (4 if t["role"] == "melody" else 2) for t in tracks[:4]):
            yield {"song_id": song_id, "start_beat": start, "length_ticks": length, "tempo": tempo, "meter": [n, d], "tracks": tracks}
        start = end


def prepare(source, output, *, bars=2, max_length=1536, smoke_only=False):
    source, output = Path(source), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("输出目录非空，拒绝覆盖已有语料；请选择新目录")
    redux = json.loads((ROOT / "datasets/slakh-redux.json").read_text())
    selected, skipped, seen_ids, seen_music = [], Counter(), {}, {}
    for meta_path in sorted(source.rglob("metadata.yaml")):
        folder = meta_path.parent
        if not folder.name.startswith("Track"):
            continue
        action = redux.get(folder.name)
        if action is None:
            skipped["unknown_track_id"] += 1
            continue
        if action.get("action") == "omit":
            skipped["author_duplicate_omitted"] += 1
            continue
        split = next((p for p in reversed(folder.parts[:-1]) if p in ("train", "validation", "val", "test")), None)
        split = "validation" if split == "val" else split
        if action.get("action") == "move":
            split = action["destination_split"]
        if split is None:
            raise ValueError(f"{folder.name} 没有官方train/validation/test目录信息，不能随机按窗口划分")
        try:
            if meta_path.stat().st_size > 1_000_000:
                raise ValueError("元数据过大")
            meta = yaml.safe_load(meta_path.read_text())
            song_id = str(meta.get("UUID", "")).strip()
            if not song_id:
                raise ValueError("缺少原作品UUID，无法防止训练/测试泄漏")
            if song_id in seen_ids:
                if seen_ids[song_id] != split:
                    raise ValueError("LEAK:同一原作品跨越多个划分")
                skipped["duplicate_uuid"] += 1
                continue
            stems = []
            for stem_id, item in sorted(meta.get("stems", {}).items()):
                if not item.get("midi_saved", False):
                    continue
                if not stem_id.isalnum():
                    raise ValueError("声部文件名无效")
                data = read_midi(folder / "MIDI" / f"{stem_id}.mid")
                for tr in data["tracks"]:
                    tr["program"] = int(item["program_num"])
                    tr["is_drum"] = bool(item["is_drum"])
                    stems.append(tr)
            # The source MIDI supplies the tempo/meter map; stems can have simplified metadata.
            timing = read_midi(folder / "all_src.mid") if (folder / "all_src.mid").exists() else read_midi(folder / "MIDI" / (next(k for k,v in meta["stems"].items() if v.get("midi_saved")) + ".mid"))
            band = select_band(stems)
            digest = fingerprint(band)
            if digest in seen_music:
                if seen_music[digest] != split:
                    raise ValueError("LEAK:相同音乐内容跨越多个划分")
                skipped["duplicate_content"] += 1
                continue
            examples, record_count = [], 0
            for record in windows({**timing, "tracks": band}, song_id, bars):
                record_count += 1
                for task, drop in (("ARRANGE", False), ("CONTINUE", False), ("CONTINUE", True)):
                    item = example(record, task, drop)
                    if len(item["tokens"]) <= max_length:
                        examples.append(item)
                    else:
                        skipped["too_long_no_truncation"] += 1
            if not examples:
                skipped["no_usable_windows"] += 1
                continue
            seen_ids[song_id], seen_music[digest] = split, split
            selected.append((split, song_id, digest, examples, record_count))
        except Exception as e:
            if str(e).startswith("LEAK:"):
                raise
            skipped[str(e)] += 1
    counts = Counter(split for split, *_ in selected)
    if not all(counts[s] for s in ("train", "validation", "test")):
        raise ValueError(f"语料不足：三个按作品划分的集合均需有可用作品，当前{dict(counts)}；未写入训练数据")
    output.mkdir(parents=True, exist_ok=True)
    files, sample_counts = {}, {}
    for split in ("train", "validation", "test"):
        target = output / f"{split}.jsonl"
        with target.open("w") as f:
            for part, _, _, examples, _ in selected:
                if part == split:
                    for item in examples:
                        f.write(json.dumps(item, separators=(",", ":")) + "\n")
        files[target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
        sample_counts[split] = sum(len(e) for p, _, _, e, _ in selected if p == split)
    manifest = {"version": 1, "dataset": "slakh2100-redux", "license": "CC-BY-4.0", "smoke_only": smoke_only, "ticks_per_beat": TPB, "max_length": max_length, "window_bars": bars, "style_labels": [], "role_labels": "heuristic GM bass/drums, polyphony and register; not verified melody annotations", "song_counts": dict(counts), "sample_counts": sample_counts, "songs": [{"split": s, "song_id": i, "content_sha256": h, "windows": n} for s, i, h, _, n in selected], "files": files, "skipped": dict(skipped)}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bars", type=int, default=2, choices=(1, 2, 4))
    p.add_argument("--max-length", type=int, default=1536)
    a = p.parse_args()
    print(json.dumps(prepare(a.source, a.out, bars=a.bars, max_length=a.max_length), ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
