"""Mac double-click entry point. Existing DAW/Ollama generators are not replaced."""
import json
from pathlib import Path
from .openscore import fetch, convert, prepare, COMMIT, digest
from .train import train, load_data
from .model import ModelConfig, device_for
from .evaluate import evaluate_clips


def audition(run, prepared, status):
    if not status.get("ready_for_evaluation"):
        print("验证损失尚未优于初始模型，本次不导出试听，请继续训练或检查语料。", flush=True)
        return
    output = run / f"audition-{status['step']}"
    report_path = output / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
    else:
        report = evaluate_clips(run / "best.pt", prepared, output)
    print(f"未见样本声部覆盖：{report['completed_multitrack_cases']}/{len(report['cases'])}；这不是音乐性评分。", flush=True)
    print("试听文件与逐项报告：" + str(output), flush=True)


def main():
    root = Path(__file__).resolve().parent
    source = root / "data/openscore-starter"
    prepared = root / "data/openscore-prepared"
    run = root / "runs/openscore-starter"
    print("实验性音乐语料训练：CC0四重奏，12首作品；不会改动网页或原工程。", flush=True)
    print(f"计算设备：{device_for()}；首次安装还会下载Python依赖。", flush=True)
    fetch(source, 12, 20)
    converted = source / "converted.json"
    reusable = False
    if converted.exists():
        old = json.loads(converted.read_text())
        reusable = old.get("commit") == COMMIT and old.get("complete") and len(old["scores"]) >= 10
        if reusable:
            reusable = all((source / r["midi"]).exists() and
                           digest((source / r["midi"]).read_bytes()) == r["midi_sha256"]
                           for r in old["scores"])
    if not reusable:
        print("正在将真实乐谱转换为四轨MIDI，可能需要数分钟。", flush=True)
        convert(source)
    if not (prepared / "manifest.json").exists():
        prepare(source, prepared)
    manifest, _, data_hash = load_data(prepared)
    print(f"按整首作品划分：{manifest['song_counts']}；样本数：{manifest['sample_counts']}", flush=True)
    if (run / "status.json").exists():
        status = json.loads((run / "status.json").read_text())
        if status.get("data_hash") != data_hash:
            raise ValueError("已有训练运行与当前语料不同，请另选输出目录，不覆盖旧权重")
        if status.get("phase") == "completed":
            print("这次训练已经完成，无需重新训练。结果保存在：" + str(run), flush=True)
            print("损失下降仅表示可以继续评估，不代表音乐已经好听，也未接入网页。", flush=True)
            audition(run, prepared, status)
            return
    cfg = ModelConfig(dim=192, layers=4, heads=4, context=manifest["max_length"])
    status = train(prepared, run, cfg=cfg, epochs=3, batch_size=1, resume=(run / "last.pt").exists())
    print("训练结束。权重与验证结果保存在：" + str(run), flush=True)
    print("请先评估未见作品的续写和多声部试听；当前网页仍使用原来的Ollama生成器。", flush=True)
    audition(run, prepared, status)


if __name__ == "__main__":
    main()
