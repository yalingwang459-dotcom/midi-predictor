#!/usr/bin/env python3
"""Actual single-note closed-loop outputs; one shared SF2/gain, no note editing."""
import base64,hashlib,html,importlib.util,json,subprocess,sys,wave
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np,torch
from training.capacity_note_model import CapacityNoteModel
from training.motif_plan import MotifPlanModel
from training.listening_audio import render_notes,RATE
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('trainer',Path(__file__).with_name('train-motif-plan.py'));trainer=importlib.util.module_from_spec(s);s.loader.exec_module(trainer)

def main():
 torch.set_num_threads(1);out=ROOT/'training/runs/motif-preview-v57';out.mkdir(exist_ok=False);old=CapacityNoteModel(160);old.load_state_dict(torch.load(ROOT/'training/runs/motif-plan-v55/control.pt',weights_only=True)['model']);old.eval();new=MotifPlanModel();new.load_state_dict(torch.load(ROOT/'training/runs/motif-plan-v55/planned.pt',weights_only=True)['model']);new.eval();new.duration_strategy='posterior';new.duration_seed=0;prompts=[('单个F5',[77]),('上行三音C4–D4–E4',[60,62,64]),('交替开头C4–D4–C4',[60,62,60])];items=[];pcm=[]
 for i,(name,pitches) in enumerate(prompts,1):
  notes=[(j*24,0,p,24,80) for j,p in enumerate(pitches)];timing=[[14,j*24%96] for j in range(len(notes))]
  for label,m,planned in [('旧逐音对照',old,False),('新动机预测',new,True)]:
   r=trainer.rollout(m,notes,timing,planned);events=notes+r['events'];audio=render_notes(events,ROOT/'public/soundfonts/GeneralUser-GS.sf2',100);pcm.append(audio);items.append(dict(group=i,title=name,label=label,events=events,result=r))
 gain=.88/max(float(np.max(np.abs(a))) for a in pcm);dest=ROOT/'training/review';dest.mkdir(exist_ok=True);blocks=[];qa=[]
 for n,(item,audio) in enumerate(zip(items,pcm),1):
  wav=out/f'{n}.wav';mp3=dest/f'motif-v57-{n}.mp3'
  with wave.open(str(wav),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(RATE);w.writeframes((audio*gain*32767).astype('<i2').tobytes())
  subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(wav),'-codec:a','libmp3lame','-b:a','48k','-map_metadata','-1',str(mp3)],check=True)
  raw=subprocess.check_output(['ffmpeg','-hide_banner','-loglevel','error','-i',str(mp3),'-f','f32le','-ac','1','-ar',str(RATE),'-']);decoded=np.frombuffer(raw,dtype='<f4');assert np.isfinite(decoded).all() and float(np.mean(decoded*decoded))>1e-9 and float(np.max(np.abs(decoded)))<.99
  blocks.append('<section><h3>'+html.escape(item['title']+' · '+item['label'])+'</h3><audio controls preload="none" src="data:audio/mpeg;base64,'+base64.b64encode(mp3.read_bytes()).decode()+'"></audio></section>');qa.append(dict(file=str(mp3.relative_to(ROOT)),sha256=hashlib.sha256(mp3.read_bytes()).hexdigest(),seconds=len(decoded)/RATE,peak=float(np.max(np.abs(decoded)))))
 page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>单音补全修复试听</title><style>body{max-width:780px;margin:40px auto;padding:20px;background:#101925;color:#e4eaf3;font:18px system-ui}section{padding:12px;border-bottom:1px solid #38506a}audio{width:100%}p{line-height:1.65}</style><h1>单音补全修复试听</h1><p>每组相同开头、同一钢琴音源、100 BPM、共同增益。后续是连续接受24次单音预测的实际结果，没有改音、配和弦或用短休止隐藏重复。新模型采用学到的动机持续长度分布和结束音预测；不代表音乐性已获人评认证。个人研究试听，不需要更新Studio。</p>'+''.join(blocks)+'<script>document.querySelectorAll("audio").forEach(a=>a.addEventListener("play",()=>document.querySelectorAll("audio").forEach(b=>{if(a!==b)b.pause()})))</script><details><summary>音源许可与实验范围</summary><pre style="white-space:pre-wrap">'+html.escape((ROOT/'public/soundfonts/GENERALUSER-LICENSE.txt').read_text())+'</pre><p>开头为人工诊断输入，后续为本地模型生成；源模型混合曲库仅个人非商业研究，未验证商用授权或最低配Mac性能。</p></details></html>'
 (dest/'motif-v57-preview.html').write_text(page);(out/'raw-output.json').write_text(json.dumps(items,indent=2)+'\n');(ROOT/'training/reports/motif-v57-preview-qa.json').write_text(json.dumps(dict(audio=qa,shared_gain=gain,note_editing=False,model_quality_human_verified=False),indent=2)+'\n');print(json.dumps(dict(page='training/review/motif-v57-preview.html',audio_files=6),indent=2))
if __name__=='__main__':main()
