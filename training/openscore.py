"""Pinned CC0 MusicXML download, MIDI conversion, and work-grouped preparation.

No audio download. music21 parses notation; a voice-aware PPQ writer merges ties.
No pretrained music weights, synthetic score replacement, or implicit training.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter

from .midi_data import read_midi, select_quartet, fingerprint
from .prepare import windows
from .tokenizer import TPB, example

COMMIT = "9be3df2ace482130fe031b9e8a647cdf112ed243"
REPO = "https://github.com/OpenScore/StringQuartets"
RAW = f"https://raw.githubusercontent.com/OpenScore/StringQuartets/{COMMIT}/"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def remote(path, max_bytes):
    with urlopen(RAW + quote(path, safe="/"), timeout=60) as response:
        data = response.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"文件超过下载上限：{path}")
    return data


def fetch(out, limit=12, budget_mb=20):
    """Download one movement from each of a deterministic selection of works."""
    if limit < 10 or budget_mb <= 0:
        raise ValueError("至少选择10首不同作品，下载上限必须大于0")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    license_text = remote("LICENSE.txt", 100_000)
    if b"CC0 1.0 Universal" not in license_text:
        raise ValueError("上游许可未匹配CC0，停止下载")
    metadata = remote("data/scores.tsv", 2_000_000)
    rows = list(csv.DictReader(io.StringIO(metadata.decode()), delimiter="\t"))
    groups = {}
    for row in sorted(rows, key=lambda r: int(r["id"])):
        groups.setdefault(row["path"], row)
    chosen = sorted(groups.values(), key=lambda r: digest(r["path"].encode()))[:limit]
    if len(chosen) < limit:
        raise ValueError("上游作品数量不足")
    old = {}
    if (out / "sources.json").exists():
        previous = json.loads((out / "sources.json").read_text())
        if previous["commit"] != COMMIT:
            raise ValueError("本地语料版本不同，请另选目录")
        old = {x["id"]: x for x in previous["scores"]}
    scores, used = [], 0
    (out / "LICENSE.txt").write_bytes(license_text)
    (out / "scores.tsv").write_bytes(metadata)
    for row in chosen:
        ident = row["id"]
        source_path = f"scores/{row['path']}/sq{ident}.mxl"
        dest = out / f"sq{ident}.mxl"
        if dest.exists() and ident in old:
            data = dest.read_bytes()
            if digest(data) != old[ident]["sha256"]:
                raise ValueError(f"本地乐谱已改变：{dest.name}")
        else:
            remaining = int(budget_mb * 1_000_000) - used
            if remaining <= 0:
                raise ValueError("已达到下载上限；未开始训练")
            data = remote(source_path, min(25_000_000, remaining))
        used += len(data)
        if used > budget_mb * 1_000_000:
            raise ValueError("所选乐谱超过下载上限；未开始训练")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            container = ET.fromstring(archive.read("META-INF/container.xml"))
            entry = next(e.attrib["full-path"] for e in container.iter() if e.tag.rsplit("}", 1)[-1] == "rootfile")
            if archive.getinfo(entry).file_size > 100_000_000:
                raise ValueError("解压后乐谱过大")
            root = ET.fromstring(archive.read(entry))
        if len(root.findall("part")) != 4:
            raise ValueError(f"{ident}不符合四声部源谱要求")
        dest.write_bytes(data)
        scores.append({"id": ident, "work_id": row["path"], "source": source_path,
                       "file": dest.name, "sha256": digest(data), "bytes": len(data),
                       "musescore_version": row["musescore_version"], "link": row["link"]})
        info = {"dataset": "openscore-string-quartets", "repository": REPO,
                "commit": COMMIT, "license": "CC0-1.0", "scores": scores,
                "metadata_sha256": digest(metadata), "download_bytes": used,
                "complete": len(scores) == limit, "requested": limit}
        (out / "sources.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
        print(f"已下载 {len(scores)}/{limit}：sq{ident}，共{used / 1e6:.1f} MB", flush=True)
    return info


def convert(source):
    from music21 import converter
    from .score_midi import score_to_midi
    source = Path(source)
    info = json.loads((source / "sources.json").read_text())
    if info["commit"] != COMMIT or not info.get("complete"):
        raise ValueError("源谱下载未完成或版本不符，不能转换")
    completed, failures = [], {}
    for row in info["scores"]:
        score = source / row["file"]
        if digest(score.read_bytes()) != row["sha256"]:
            raise ValueError("源谱校验失败")
        dest = source / (score.stem + ".mid")
        temporary = source / (score.stem + ".export.mid")
        temporary.unlink(missing_ok=True)
        try:
            # music21's cache is disabled: only this verified pinned source is read.
            parsed = converter.parse(str(score.resolve()), forceSource=True)
            if len(parsed.parts) != 4:
                raise ValueError("MusicXML解析后的声部数不为4")
            print(f"正在转换：{score.name}", flush=True)
            conversion = score_to_midi(parsed, temporary)
            select_quartet(read_midi(temporary)["tracks"])
            temporary.replace(dest)
            completed.append({**row, "midi": dest.name, "midi_sha256": digest(dest.read_bytes()), "conversion": conversion})
            print(f"四声部MIDI已验证：{dest.name}", flush=True)
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            failures[row["id"]] = str(exc)
            print(f"明确跳过 {row['id']}：{exc}", flush=True)
    converted = {**info, "converter": "music21 9.7.1 semantic parsing/dynamics; notated-order local windows; voice-aware tie MIDI writer",
                 "scores": completed, "conversion_failures": failures}
    (source / "converted.json").write_text(json.dumps(converted, ensure_ascii=False, indent=2))
    if len({r["work_id"] for r in completed}) < 10:
        raise ValueError("转换后不足10首独立四重奏，未开始训练；详见converted.json")
    return converted


def work_splits(work_ids):
    groups = sorted(set(work_ids), key=lambda s: digest(s.encode()))
    if len(groups) < 10:
        raise ValueError("至少需要10首可用的独立作品，不能按音符或窗口随机划分")
    held = max(1, round(len(groups) * .1))
    return {g: "validation" if i < held else "test" if i < 2 * held else "train"
            for i, g in enumerate(groups)}


def prepare(source, out, bars=2, max_length=1536):
    source, out = Path(source), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("输出目录非空，拒绝覆盖")
    converted = json.loads((source / "converted.json").read_text())
    if converted["commit"] != COMMIT or converted["license"] != "CC0-1.0" or not converted.get("complete"):
        raise ValueError("语料版本、许可或完成状态不符")
    selected, skipped, seen = [], Counter(), {}
    for row in converted["scores"]:
        path = source / row["midi"]
        if digest(path.read_bytes()) != row["midi_sha256"]:
            raise ValueError("MIDI已改变，请重新转换并核验")
        try:
            song = read_midi(path)
            song["window_boundaries_beats"] = row.get("conversion", {}).get("window_boundaries_beats", [])
            band = select_quartet(song["tracks"])
            music_hash = fingerprint(band)
            if music_hash in seen:
                skipped["exact_duplicate_removed_before_split"] += 1
                continue
            items, count = [], 0
            for record in windows({**song, "tracks": band}, row["work_id"], bars):
                count += 1
                for task, drop in (("ARRANGE", False), ("CONTINUE", False), ("CONTINUE", True)):
                    try:
                        item = example(record, task, drop)
                    except ValueError:
                        skipped["empty_condition_or_target"] += 1
                        continue
                    if len(item["tokens"]) <= max_length:
                        items.append(item)
                    else:
                        skipped["too_long_no_truncation"] += 1
            if not items:
                skipped["no_usable_windows"] += 1
                continue
            seen[music_hash] = row["work_id"]
            selected.append((row, music_hash, items, count))
        except ValueError as exc:
            skipped[str(exc)] += 1
    splits = work_splits([r["work_id"] for r, *_ in selected])
    out.mkdir(parents=True, exist_ok=True)
    hashes, sample_counts = {}, {}
    for split in ("train", "validation", "test"):
        path = out / (split + ".jsonl")
        items = [e for r, _, examples, _ in selected if splits[r["work_id"]] == split for e in examples]
        path.write_text("".join(json.dumps(e, separators=(",", ":")) + "\n" for e in items))
        hashes[path.name] = digest(path.read_bytes())
        sample_counts[split] = len(items)
    manifest = {"version": 1, "dataset": "openscore-string-quartets", "license": "CC0-1.0",
                "repository": REPO, "commit": COMMIT, "smoke_only": False,
                "ticks_per_beat": TPB, "max_length": max_length, "window_bars": bars,
                "style_labels": ["Western classical string quartet"],
                "role_labels": "source staff order, violin I/violin II/viola/cello; roles are task mappings, not verified lead/solo annotations",
                "song_counts": dict(Counter(splits.values())), "sample_counts": sample_counts,
                "files": hashes, "skipped": dict(skipped),
                "songs": [{"song_id": r["work_id"], "score_id": r["id"], "split": splits[r["work_id"]],
                           "content_sha256": h, "windows": n} for r, h, _, n in selected]}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch_p = sub.add_parser("fetch")
    fetch_p.add_argument("--out", required=True)
    fetch_p.add_argument("--limit", type=int, default=12)
    fetch_p.add_argument("--budget-mb", type=int, default=20)
    convert_p = sub.add_parser("convert")
    convert_p.add_argument("--source", required=True)
    prep_p = sub.add_parser("prepare")
    prep_p.add_argument("--source", required=True)
    prep_p.add_argument("--out", required=True)
    prep_p.add_argument("--bars", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            result = fetch(args.out, args.limit, args.budget_mb)
        elif args.command == "convert":
            result = convert(args.source)
        else:
            result = prepare(args.source, args.out, args.bars)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"停止：{exc}\n")


if __name__ == "__main__":
    main()
