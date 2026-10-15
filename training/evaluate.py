"""Export held-out diagnostic clips and report missing parts; no aesthetic score."""
import argparse
import json
from pathlib import Path
from .predict import load_checkpoint, predict, write_midi
from .tokenizer import decode_event
from .train import load_data


def evaluate_clips(checkpoint_path, data_dir, out, count=6, device="auto"):
    if count < 1:
        raise ValueError("试听样本数量必须为正数")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("试听目录非空，拒绝覆盖")
    manifest, rows, data_hash = load_data(data_dir)
    model, checkpoint, device = load_checkpoint(checkpoint_path, device)
    if checkpoint["data_hash"] != data_hash:
        raise ValueError("检查点与语料不一致")
    out.mkdir(parents=True, exist_ok=True)
    selected = rows["test"][:count]
    cases = []
    def decode(seq):
        return [decode_event(seq[i:i+5]) for i in range(0, len(seq), 5)]
    for index, row in enumerate(selected):
        case = {"index": index, "task": row["task"], "song_id": row["song_id"], "seed": 42+index}
        try:
            header, generated = predict(model, row, device, seed=42+index)
            required = {i for i,t in enumerate(header["tracks"]) if row["task"] == "CONTINUE" or t["role"] != "melody"}
            missing = sorted(required - {n[1] for n in generated})
            condition = decode(row["tokens"][header["condition_start"]:row["target_start"]-1])
            reference = decode(row["tokens"][row["target_start"]:-1])
            write_midi(out / f"{index:02d}-model.mid", header, condition+generated)
            write_midi(out / f"{index:02d}-reference.mid", header, condition+reference)
            case.update({"ended": True, "complete_multitrack": not missing,
                         "timing":header["timing"],
                         "missing_target_tracks": [header["tracks"][i]["role"] for i in missing],
                         "generated_note_counts": {tr["role"]:sum(n[1]==i for n in generated) for i,tr in enumerate(header["tracks"])}})
        except ValueError as exc:
            case.update({"ended": False, "complete_multitrack": False, "error": str(exc)})
        cases.append(case)
        print(f"试听检查 {index+1}/{len(selected)}：结束={case['ended']}，声部完整={case['complete_multitrack']}", flush=True)
    report = {"dataset": manifest["dataset"], "data_hash": data_hash,
              "trained_steps": checkpoint["step"], "independent_test_works": manifest["song_counts"]["test"],
              "cases": cases, "completed_multitrack_cases": sum(c["complete_multitrack"] for c in cases),
              "music_quality_verified": False,
              "note": "仅检查模型结束和声部覆盖；不能把完整声部、低损失当成音乐性达标。参考目标不输入模型，失败不回退参考音乐。"}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    print(json.dumps(evaluate_clips(args.checkpoint, args.data, args.out, args.count, args.device), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
