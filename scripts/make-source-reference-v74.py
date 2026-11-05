#!/usr/bin/env python3
"""Calibrated listening: actual score future vs direct sampled future, no training."""
import sys,json,hashlib,base64,html,wave,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from safetensors.torch import load_file
from training.causal_event_model import CausalEventModel
from training.stable_event_proposal import propose
from training.motif_plan import next_phase
from training.listening_audio import render_notes,RATE
ROOT=Path(__file__).resolve().parents[1]
def key(row):return hashlib.sha256(json.dumps([row['composition_id'],row['source_first_key']],separators=(',',':')).encode()).hexdigest()
@torch.inference_mode()
def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/source-reference-v74';out.mkdir(exist_ok=False);data=ROOT/'training/data/contiguous-melodies-v70';meta=json.loads((data/'manifest.json').read_text());p=data/'validation.jsonl';assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['splits']['validation']['sha256'];pools={}
 with p.open() as f:
  for line in f:
   r=json.loads(line)
   if len(r['note_context'])+1>=24:pools.setdefault(r['style'],[]).append(r)
 selected=[min(pools[style],key=key) for style in ('pop_song','traditional_tune','classical')];design=dict(seed=0,selection='lowest SHA256(workID,source_first_key) per style, >=24notes; selected before inference, no musicality filtering',cases=[dict(work=r['composition_id'],style=r['style'],source_first_key=r['source_first_key']) for r in selected],observed_notes=8,generated_notes=16);(out/'frozen-design.json').write_text(json.dumps(design,indent=2)+'\n');weights=ROOT/'training/weights/research/direct-contiguous-v71-epoch2.safetensors';weight_sha=hashlib.sha256(weights.read_bytes()).hexdigest();assert weight_sha=='d961b03bbfe60d4a9412cd90469a11bba816b7fb6596b568b655842798dca841';m=CausalEventModel(160);m.load_state_dict(load_file(str(weights)));m.eval();clips=[];pcms=[]
 for group,r in enumerate(selected,1):
  source=r['note_context']+[r['note_target']];prompt=[tuple(n) for n in source[:8]];timing=[list(t) for t in r['observed_timing'][:8]];notes=list(prompt);events=[]
  # Only prefix notes/timing enter propose. Actual future is used solely below for reference rendering.
  for _ in range(16):
   n,e=propose(m,notes,timing,0);gap=n[0]-notes[-1][0]-notes[-1][3];timing.append(next_phase(notes[-1],timing[-1],gap));notes.append(n);events.append(n)
  for label,future in [('原谱后续',[tuple(n) for n in source[8:24]]),('模型预测',events)]:
   clip=dict(group=group,style=r['style'],source_work=r['composition_id'],label=label,prompt=prompt,future=future);clips.append(clip);pcms.append(render_notes(prompt+future,ROOT/'public/soundfonts/GeneralUser-GS.sf2',100))
 gain=.88/max(float(abs(a).max()) for a in pcms);dest=ROOT/'training/review';blocks=[];qa=[];style_names={'pop_song':'流行旋律','traditional_tune':'传统旋律','classical':'古典旋律'}
 for clip,a in zip(clips,pcms):
  suffix='score' if clip['label']=='原谱后续' else 'model';stem=f"source-v74-{clip['group']}-{suffix}";wav=out/(stem+'.wav');mp3=dest/(stem+'.mp3')
  with wave.open(str(wav),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(RATE);w.writeframes((a*gain*32767).astype('<i2').tobytes())
  subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(wav),'-codec:a','libmp3lame','-b:a','48k','-map_metadata','-1',str(mp3)],check=True);raw=subprocess.check_output(['ffmpeg','-hide_banner','-loglevel','error','-i',str(mp3),'-f','f32le','-ac','1','-ar',str(RATE),'-']);decoded=np.frombuffer(raw,dtype='<f4');assert np.isfinite(decoded).all() and (decoded**2).mean()>1e-9 and abs(decoded).max()<.99;qa.append(dict(file=str(mp3.relative_to(ROOT)),sha256=hashlib.sha256(mp3.read_bytes()).hexdigest(),seconds=len(decoded)/RATE,peak=float(abs(decoded).max())));blocks.append('<section><h2>'+html.escape(style_names[clip['style']]+' · '+clip['label'])+'</h2><audio controls preload="none" src="data:audio/mpeg;base64,'+base64.b64encode(mp3.read_bytes()).decode()+'"></audio></section>')
 page='<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>原谱参照与模型续写</title><style>body{font:18px system-ui;max-width:800px;margin:35px auto;padding:20px}p{line-height:1.7}audio{width:100%}section{padding:12px;border-bottom:1px solid #aaa}</style><h1>原谱参照与模型续写</h1><p>每组先播放相同8个真实前文音符，再播放16个原谱后续或模型新预测。模型仅看到前文；没有把后续原谱传给模型，也没有检索/复制后续片段。续写不要求与原曲一模一样，主要听是否自然、是否呼应前文。</p><p>权重与上一轮相同，本轮改变的是解码：直接按模型原有概率取样，固定输入保持建议稳定。没有再训练，没有重复惩罚/禁音规则/人工改音，也不代表音乐性已经改善。每类预先按曲目哈希固定一例，固定种子0，没有挑最好听的一次。相同钢琴、100BPM和共同增益；各自音符力度保留。它是质量校准试听，不是升级安装包，不改变Studio。</p>'+''.join(blocks)+'<details><summary>源材料与范围</summary><pre>'+html.escape(json.dumps(design,ensure_ascii=False,indent=2))+'</pre><p>验证曲目未用于训练，但这不是未触碰最终测试集。原谱是一个实际后续，并非唯一正确答案，也不预设原谱一定好听。个人非商业研究，混合源材料未获商用认证。</p></details><details><summary>音源许可</summary><pre>'+html.escape((ROOT/'public/soundfonts/GENERALUSER-LICENSE.txt').read_text())+'</pre></details><script>document.querySelectorAll("audio").forEach(a=>a.addEventListener("play",()=>document.querySelectorAll("audio").forEach(b=>{if(a!==b)b.pause()})))</script>'
 (dest/'source-reference-v74.html').write_text(page);report=dict(design=design,clips=clips,audio_qa=qa,shared_gain=gain,weight_sha256=weight_sha,optimizer_updates=0,future_source_reference_used_as_model_input=False,future_source_annotations_used=False,installed=False,music_quality_verified=False,scope='Explicit source reference vs actual direct model continuations, not retrieval, not a new trained model or a blind preference comparison. Same prefix8notes, fixed16suggestions, one predeclared seed, no cherry-picked outputs.');(ROOT/'training/reports/source-reference-v74-listening.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(dict(audio=qa),indent=2))
if __name__=='__main__':main()
