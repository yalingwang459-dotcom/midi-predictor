"""Train actual next-token weights on song-separated symbolic music examples."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .model import MusicTransformer, ModelConfig, device_for
from .tokenizer import TOKENS


def load_data(folder):
    folder = Path(folder)
    raw = (folder / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    data = {}
    groups = {}
    for name in ("train", "validation", "test"):
        path = folder / f"{name}.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][path.name]:
            raise ValueError("语料校验和改变，请重新准备，不能继续旧划分")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            raise ValueError("训练、验证、测试集合都必须非空")
        for row in rows:
            if row["song_id"] in groups and groups[row["song_id"]] != name:
                raise ValueError("同一作品跨训练/验证/测试集合，存在泄漏")
            groups[row["song_id"]] = name
            if not 1 <= row["target_start"] < len(row["tokens"]):
                raise ValueError("监督目标范围无效")
            if any(not isinstance(t, int) or not 0 <= t < len(TOKENS) for t in row["tokens"]):
                raise ValueError("音乐词表不匹配")
        data[name] = rows
    return manifest, data, hashlib.sha256(raw).hexdigest()


def collate(rows):
    length = max(len(r["tokens"]) - 1 for r in rows)
    x = torch.zeros((len(rows), length), dtype=torch.long)
    y = torch.full((len(rows), length), -100, dtype=torch.long)
    for i, row in enumerate(rows):
        tokens = torch.tensor(row["tokens"], dtype=torch.long)
        x[i, :len(tokens)-1] = tokens[:-1]
        y[i, :len(tokens)-1] = tokens[1:]
        y[i, :row["target_start"]-1] = -100
    return x, y

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, count, correct = 0., 0, 0
    field_names = ("position", "track", "pitch", "duration", "velocity", "end")
    prefixes = ("POS_", "TRACK_", "PITCH_", "DUR_", "VEL_")
    field_map = torch.tensor([next((i for i,p in enumerate(prefixes) if name.startswith(p)),5) for name in TOKENS], device=device)
    field_loss, field_count, field_correct = [torch.zeros(6,device=device) for _ in range(3)]
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        mask = y != -100
        losses = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none")
        matches = ((logits.argmax(-1) == y) & mask)
        kinds = field_map[y.clamp_min(0)].flatten()
        field_loss.scatter_add_(0,kinds,losses)
        field_count.scatter_add_(0,kinds,mask.flatten().float())
        field_correct.scatter_add_(0,kinds,matches.flatten().float())
        total += float(losses.sum())
        count += int(mask.sum())
        correct += int(matches.sum())
    if not count:
        raise ValueError("验证集没有监督目标token")
    field_loss,field_count,field_correct = [t.cpu().tolist() for t in (field_loss,field_count,field_correct)]
    by_field = {name:{"loss":field_loss[i]/n,"token_accuracy":field_correct[i]/n,"tokens":int(n)} for i,(name,n) in enumerate(zip(field_names,field_count)) if n}
    return {"loss": total / count, "token_accuracy": correct / count, "tokens": count, "perplexity": math.exp(min(20, total / count)), "by_event_field":by_field,"music_quality_verified": False}


def atomic_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(tmp, path)


def train(data_dir, out, *, cfg=None, epochs=3, batch_size=1, lr=3e-4, device="auto", seed=42, max_steps=None, resume=False):
    if epochs < 1 or batch_size < 1 or max_steps is not None and max_steps < 1:
        raise ValueError("epochs、batch_size、max_steps必须大于0")
    torch.manual_seed(seed)
    random.seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest, rows, data_hash = load_data(data_dir)
    cfg = cfg or ModelConfig(context=manifest["max_length"])
    if max(len(r["tokens"]) for split in rows.values() for r in split) > cfg.context:
        raise ValueError("语料窗口长于模型上下文，拒绝裁断目标")
    device = device_for(device)
    model = MusicTransformer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    loaders = {k: DataLoader(v, batch_size=batch_size, shuffle=k == "train", collate_fn=collate, num_workers=0) for k,v in rows.items()}
    started, step, start_epoch, best, baseline = time.monotonic(), 0, 0, math.inf, None
    if resume and (out / "last.pt").exists():
        old = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        if old["data_hash"] != data_hash or old["config"] != asdict(cfg):
            raise ValueError("恢复训练的语料或模型配置不同")
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        for state in optimizer.state.values():
            for key, val in state.items():
                if torch.is_tensor(val):
                    state[key] = val.to(device)
        step, start_epoch, best, baseline = old["step"], old["epoch"], old["best_validation_loss"], old["baseline_validation_loss"]
    elif (out / "last.pt").exists():
        raise ValueError("运行目录已有检查点，请用--resume或另选输出目录")
    if baseline is None:
        baseline = evaluate(model, loaders["validation"], device)["loss"]
    status = {"version":1,"dataset":manifest["dataset"],"dataset_license":manifest["license"],"smoke_only":manifest.get("smoke_only",False),"model_type":"causal-midi-event-transformer","parameters":sum(p.numel() for p in model.parameters()),"device":str(device),"baseline_validation_loss":baseline,"step":step,"phase":"training","trained":step>0,"ready_for_evaluation":False,"pid":os.getpid(),"style_labels":manifest.get("style_labels",[]),"song_counts":manifest["song_counts"],"data_hash":data_hash,"music_quality_verified":False}
    def write_status():
        status["elapsed_seconds"] = time.monotonic()-started
        status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_json(out / "status.json", status)
    def save(epoch, val):
        nonlocal best
        improved = val["loss"] < best
        best = min(best, val["loss"])
        metadata = {**status,"step":step,"trained":step>0,"epoch":epoch,"validation":val,"best_validation_loss":best,"baseline_validation_loss":baseline,"ready_for_evaluation":not status["smoke_only"] and step>0 and val["loss"]<baseline}
        obj = {"format_version":1,"config":asdict(cfg),"model":model.state_dict(),"optimizer":optimizer.state_dict(),"vocabulary":TOKENS,"metadata":metadata,"data_hash":data_hash,"step":step,"epoch":epoch,"best_validation_loss":best,"baseline_validation_loss":baseline}
        temp = out / "last.pt.tmp"
        torch.save(obj, temp)
        os.replace(temp, out / "last.pt")
        if improved:
            temp = out / "best.pt.tmp"
            torch.save(obj, temp)
            os.replace(temp, out / "best.pt")
        status.update({"validation":val,"best_validation_loss":best,"step":step,"trained":step>0,"ready_for_evaluation":metadata["ready_for_evaluation"]})
        write_status()
    print(json.dumps(status, ensure_ascii=False), flush=True)
    write_status()
    current_epoch = start_epoch
    try:
        for epoch in range(start_epoch, epochs):
            current_epoch = epoch
            model.train()
            epoch_complete = True
            for x,y in loaders["train"]:
                if max_steps is not None and step >= max_steps:
                    epoch_complete = False
                    break
                x,y = x.to(device),y.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits,_ = model(x)
                loss = F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
                if not torch.isfinite(loss):
                    raise ValueError("训练损失非有限数，已停止")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                step += 1
                if step == 1 or step % 10 == 0:
                    status.update({"step":step,"train_loss":float(loss.detach()),"trained":True})
                    write_status()
                    print(f"step={step} loss={float(loss.detach()):.4f} device={device}",flush=True)
            val = evaluate(model,loaders["validation"],device)
            save(epoch+1 if epoch_complete else epoch,val)
            print(f"epoch={epoch+1} validation_loss={val['loss']:.4f} initial={baseline:.4f}",flush=True)
            if max_steps is not None and step >= max_steps:
                break
        # The held-out test set is evaluated only after the training run, never used for choosing weights.
        best_checkpoint = torch.load(out / "best.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(best_checkpoint["model"])
        status.update({"phase":"completed","test":evaluate(model,loaders["test"],device),"ready_for_evaluation":best_checkpoint["metadata"]["ready_for_evaluation"],"music_quality_verified":False})
        write_status()
        return status
    except KeyboardInterrupt:
        status["phase"]="interrupted"
        val=evaluate(model,loaders["validation"],device)
        save(current_epoch,val)
        raise
    except Exception as exc:
        status.update({"phase":"failed","ready_for_evaluation":False,"error":str(exc)})
        write_status()
        raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True);p.add_argument("--out",required=True)
    p.add_argument("--epochs",type=int,default=3);p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--device",default="auto");p.add_argument("--max-steps",type=int)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--preset",choices=("starter", "standard"),default="starter")
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or a.max_steps is not None and a.max_steps<1:
        p.error("epochs、batch-size、max-steps必须大于0")
    manifest = json.loads((Path(a.data) / "manifest.json").read_text())
    cfg = ModelConfig(dim=192, layers=4, heads=4, context=manifest["max_length"]) if a.preset == "starter" else ModelConfig(context=manifest["max_length"])
    train(a.data,a.out,cfg=cfg,epochs=a.epochs,batch_size=a.batch_size,device=a.device,max_steps=a.max_steps,resume=a.resume)

if __name__=="__main__":
    main()
