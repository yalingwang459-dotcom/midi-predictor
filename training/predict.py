"""Audition a trained checkpoint on a held-out example. No untrained fallback."""
import argparse
import json
import time
from pathlib import Path
import mido
import torch
from .model import MusicTransformer, ModelConfig, device_for
from .tokenizer import TOKENS, tid, decode_event, grammar
from .train import load_data


def load_checkpoint(path, device="auto"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint["metadata"]
    if checkpoint["vocabulary"] != TOKENS or checkpoint.get("format_version") != 1:
        raise ValueError("检查点音乐词表或格式不符")
    if checkpoint.get("step", 0) <= 0 or meta.get("smoke_only") or not meta.get("ready_for_evaluation"):
        raise ValueError("不是可评估的音乐语料检查点；拒绝随机初始化或合成流程测试权重")
    device = device_for(device)
    model = MusicTransformer(ModelConfig(**checkpoint["config"])).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint, device


def record_header(tokens):
    names = [TOKENS[t] for t in tokens]
    length = int(names[2].split("_")[1])
    bpm = int(names[3].split("_")[1])
    meter = [int(x) for x in names[4].split("_")[1:]]
    tracks, i = [], 5
    while names[i] != "END_META":
        track, program, role = names[i:i+3]
        if int(track.split("_")[1]) != len(tracks):
            raise ValueError("轨道索引不连续")
        tracks.append({"program": int(program.split("_")[1]), "role": role[5:]})
        i += 3
    return {"length": length, "bpm": bpm, "meter": meter, "tracks": tracks, "condition_start": i+2}


@torch.no_grad()
def predict(model, row, device, *, seed=42, temperature=.8, max_events=256, allowed_tracks=None):
    if temperature <= 0 or max_events < 1:
        raise ValueError("temperature和max_events必须为正数")
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    torch.manual_seed(seed)
    prefix = row["tokens"][:row["target_start"]]
    header = record_header(prefix)
    eligible_tracks = [i for i,t in enumerate(header["tracks"]) if row["task"] == "CONTINUE" or t["role"] != "melody"]
    if allowed_tracks is None:
        allowed_tracks = eligible_tracks
    elif not allowed_tracks or any(type(i) is not int or i not in eligible_tracks for i in allowed_tracks):
        raise ValueError("生成轨道不在条件元数据允许范围内")
    minimum = header["length"] // 2 if row["task"] == "CONTINUE" else 0
    if len(prefix) + 6 > model.cfg.context:
        raise ValueError("上下文不足以生成一个完整事件")
    logits, cache = model(torch.tensor([prefix], device=device), use_cache=True)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_ms = (time.perf_counter()-started)*1000
    first_note_ms = None
    current, notes = [], []
    budget = min(max_events * 5 + 1, model.cfg.context-len(prefix))
    for _ in range(budget):
        allowed = grammar(len(current), min_pos=minimum, length=header["length"],
                          track_ids=allowed_tracks, notes_so_far=len(notes),
                          current=[int(TOKENS[current[0]][4:])] if current else None)
        indices = torch.tensor(allowed, device=device)
        scores = logits[0, -1, indices] / temperature
        if not torch.isfinite(scores).all():
            raise ValueError("非有限模型输出")
        # Grammar only enforces token type, time bounds and existing track IDs.
        chosen = int(indices[torch.multinomial(torch.softmax(scores, dim=-1), 1)])
        if chosen == tid("EOS"):
            header["timing"] = {"prefill_ms":prefill_ms,"first_note_ms":first_note_ms,
                                "total_ms":(time.perf_counter()-started)*1000,
                                "scope":"loaded model only; excludes Python startup, disk loading, HTTP and UI",
                                "realtime_product_verified":False}
            return header, notes
        current.append(chosen)
        if len(current) == 5:
            event = decode_event(current)
            notes.append(event)
            if first_note_ms is None:
                first_note_ms = (time.perf_counter()-started)*1000
            minimum = event[0]
            current = []
        logits, cache = model(torch.tensor([[chosen]], device=device), past=cache, use_cache=True)
    raise ValueError("模型未在事件/上下文上限内结束；此次不导出截断音乐，请继续训练或缩短条件")


def write_midi(path, header, events):
    mid = mido.MidiFile(type=1, ticks_per_beat=960)
    conductor = mido.MidiTrack([
        mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(header["bpm"])),
        mido.MetaMessage("time_signature", numerator=header["meter"][0], denominator=header["meter"][1])])
    mid.tracks.append(conductor)
    for i, tr in enumerate(header["tracks"]):
        channel = 9 if tr["role"] == "drums" else i
        track = mido.MidiTrack([mido.MetaMessage("track_name", name=tr["role"]),
                                mido.Message("program_change", channel=channel, program=min(127,tr["program"]))])
        changes = []
        for pos, ident, pitch, duration, velocity in events:
            if ident == i:
                changes += [(pos*40, 1, mido.Message("note_on", channel=channel, note=pitch, velocity=velocity)),
                            ((pos+duration)*40, 0, mido.Message("note_off", channel=channel, note=pitch))]
        last = 0
        for time, _, message in sorted(changes, key=lambda x:(x[0],x[1])):
            track.append(message.copy(time=time-last))
            last = time
        mid.tracks.append(track)
    mid.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    manifest, rows, data_hash = load_data(args.data)
    model, checkpoint, device = load_checkpoint(args.checkpoint, args.device)
    if checkpoint["data_hash"] != data_hash:
        parser.error("检查点和评估语料不匹配")
    if not 0 <= args.index < len(rows["test"]):
        parser.error("测试样本索引超出范围")
    row = rows["test"][args.index]
    header, generated = predict(model, row, device, seed=args.seed)
    condition = row["tokens"][header["condition_start"]:row["target_start"]-1]
    reference = row["tokens"][row["target_start"]:-1]
    def decode(seq):
        return [decode_event(seq[i:i+5]) for i in range(0,len(seq),5)]
    output = Path(args.out)
    if output.exists() and any(output.iterdir()):
        parser.error("试听输出目录非空，拒绝覆盖")
    output.mkdir(parents=True,exist_ok=True)
    write_midi(output/"model.mid",header,decode(condition)+generated)
    write_midi(output/"reference.mid",header,decode(condition)+decode(reference))
    report = {"song_id":row["song_id"],"task":row["task"],"seed":args.seed,
              "trained_steps":checkpoint["step"],"predicted_notes":len(generated),
              "dataset":manifest["dataset"],"music_quality_verified":False,
              "timing":header["timing"],
              "note":"两个文件共享输入条件；参考曲只用于评估，不作为生成失败时的替代"}
    required = {i for i,t in enumerate(header["tracks"]) if row["task"] == "CONTINUE" or t["role"] != "melody"}
    missing = sorted(required - {n[1] for n in generated})
    report["missing_target_tracks"] = [header["tracks"][i]["role"] for i in missing]
    report["complete_multitrack"] = not missing
    if missing:
        report["warning"] = "模型遗漏目标声部；此MIDI仅供诊断，不能作为完整编配结果"
    (output/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
