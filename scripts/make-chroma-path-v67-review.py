#!/usr/bin/env python3
"""Fixed old/new32-suggestion A/B; preserve retrieved notes, common render gain."""
import sys,json,gzip,hashlib,base64,html,wave,subprocess,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,torch
from safetensors.torch import load_file,save_file
from training.source_path_model import SourcePathModel,encode_events,realize_path
from training.chroma_path_model import ChromaPathModel
from training.listening_audio import render_notes,RATE
ROOT=Path(__file__).resolve().parents[1]
@torch.inference_mode()
def main():
 torch.set_num_threads(1);folder=ROOT/'training/runs/chroma-path-v67';out=folder/'listening';out.mkdir(exist_ok=False);old_memory=json.loads(gzip.decompress((ROOT/'training/weights/research/long-path-v64-memory.json.gz').read_bytes()));new_memory=old_memory;models={};sources={};dbs={}
 for arm,memory,path in [('v64',old_memory,ROOT/'training/weights/research/long-path-v64.safetensors'),('v67',new_memory,folder/'relative_chroma.safetensors'),('v61',json.loads(gzip.decompress((ROOT/'training/weights/research/source-path-v61-memory.json.gz').read_bytes())),ROOT/'training/weights/research/source-path-v61.safetensors')]:
  m=ChromaPathModel() if arm=='v67' else SourcePathModel();m.load_state_dict(load_file(str(path)));m.eval();models[arm]=m;sources[arm]=memory;dbs[arm]=torch.cat([m.embed([encode_events(r['future'],r['context'][-1][2],r['context'][-1]) for r in memory[i:i+128]],'future') for i in range(0,len(memory),128)])
 rng=random.Random(67043);clips=[];audios=[]
 for group,(title,pitches) in enumerate([('单音F5',[77]),('上行C4–D4–E4',[60,62,64]),('交替C4–D4–C4',[60,62,60])],1):
  arms=['v64' if group!=2 else 'v61','v67'];rng.shuffle(arms)
  for label,arm in zip(('A','B'),arms):
   context=[(i*24,0,p,24,80) for i,p in enumerate(pitches)];events=[];paths=[];m=models[arm];memory=sources[arm]
   while len(events)<32:
    query=context[-(32 if arm=='v61' else 64):];q=m.embed([encode_events(query,query[-1][2])],'context');scores=(q@dbs[arm].T)[0]
    for k in torch.argsort(scores,descending=True).tolist():
     src=memory[k];path=realize_path(context,src['context'],src['future'])
     if path is not None:break
    else:raise ValueError('No valid source path')
    paths.append(dict(work=src['work'],memory_index=k));events.extend(path);context.extend(path)
   events=events[:32];full=[(i*24,0,p,24,80) for i,p in enumerate(pitches)]+events;audios.append(render_notes(full,ROOT/'public/soundfonts/GeneralUser-GS.sf2',100));clips.append(dict(group=group,title=title,label=label,arm=arm,events=events,paths=paths))
 gain=.88/max(float(abs(a).max()) for a in audios);dest=ROOT/'training/review';blocks=[];qa=[]
 for item,a in zip(clips,audios):
  stem=f"chroma-path-v67-{item['group']}-{item['label']}";wav=out/(stem+'.wav');mp3=dest/(stem+'.mp3')
  with wave.open(str(wav),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(RATE);w.writeframes((a*gain*32767).astype('<i2').tobytes())
  subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(wav),'-codec:a','libmp3lame','-b:a','48k','-map_metadata','-1',str(mp3)],check=True);raw=subprocess.check_output(['ffmpeg','-hide_banner','-loglevel','error','-i',str(mp3),'-f','f32le','-ac','1','-ar',str(RATE),'-']);d=np.frombuffer(raw,dtype='<f4');assert np.isfinite(d).all() and (d*d).mean()>1e-9 and abs(d).max()<.99;qa.append(dict(file=str(mp3.relative_to(ROOT)),sha256=hashlib.sha256(mp3.read_bytes()).hexdigest(),seconds=len(d)/RATE,peak=float(abs(d).max())));blocks.append('<section><h2>'+html.escape(item['title']+' · '+item['label'])+'</h2><audio controls preload="none" src="data:audio/mpeg;base64,'+base64.b64encode(mp3.read_bytes()).decode()+'"></audio></section>')
 page='<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>音高走向A/B试听</title><style>body{max-width:800px;margin:35px auto;padding:20px;font:18px system-ui;background:#111b28;color:#edf1f7}p{line-height:1.7}audio{width:100%}section{padding:12px;border-bottom:1px solid #456}</style><h1>音高走向 · A/B试听</h1><p>每组开头相同，之后连续接受32次单音建议。A/B顺序固定随机，包含该开头此前偏好的参照版与新训练候选版；使用同一钢琴、100BPM和共同增益，无人工改音。两种方法均检索真实乐曲片段并整体移调衔接。第二组参照为此前更受偏好的v61，第一、三组参照为v64，因此参照不是统一模型。新候选学习相对音级分布，尚未通过听感验收；检索匹配指标未超过同训练量对照。先听走向、节奏和衔接，再看版本。不需要更新Studio；仅个人研究。</p>'+''.join(blocks)+'<details><summary>试听后查看版本</summary><pre>'+html.escape(json.dumps([{k:r[k] for k in ('group','label','arm')} for r in clips],ensure_ascii=False,indent=2))+'</pre></details><details><summary>音源许可</summary><pre>'+html.escape((ROOT/'public/soundfonts/GENERALUSER-LICENSE.txt').read_text())+'</pre></details><script>document.querySelectorAll("audio").forEach(a=>a.addEventListener("play",()=>document.querySelectorAll("audio").forEach(b=>{if(a!==b)b.pause()})))</script>'
 (dest/'chroma-path-v67-review.html').write_text(page);report=dict(clips=clips,audio_qa=qa,shared_gain=gain,matching_notes=32,order_seed=67043,music_quality_verified=False,installed=False,notes='Per-prompt listener-preferred references versus one new candidate, using all three fixed prompts; no best-output selection. Group2 reference is v61; groups1/3 reference v64. Source licensing not commercially cleared.');(ROOT/'training/reports/chroma-path-v67-listening.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
 # Preserve candidate plus essential retrieval memory without changing application defaults.
 archive=ROOT/'training/weights/research';p=archive/'chroma-path-v67.safetensors';p.write_bytes((folder/'relative_chroma.safetensors').read_bytes());mem=archive/'chroma-path-v67-memory.json.gz';mem.write_bytes(gzip.compress(json.dumps(new_memory,separators=(',',':')).encode(),mtime=0));meta=dict(status='RESEARCH_LISTENING_ONLY_NOT_DEPLOYED',model='source-path-relative-chroma-v67',base='source-path-dual-gru-long32-v64',new_updates=768,memory_entries=len(new_memory),source_horizon=32,files={x.name:dict(bytes=x.stat().st_size,sha256=hashlib.sha256(x.read_bytes()).hexdigest()) for x in (p,mem)},music_quality_verified=False,minimum_mac_verified=False,rights='Personal noncommercial source retrieval; licensing not commercially cleared. See ../MOTIF-SOURCE-NOTES.md.');(archive/'chroma-path-v67.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(dict(page='training/review/chroma-path-v67-review.html',audio=qa),indent=2))
if __name__=='__main__':main()
