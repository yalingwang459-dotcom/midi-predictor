#!/usr/bin/env python3
"""Controlled pitch x rhythm audition; zero optimization, no default changes."""
import sys,json,hashlib,base64,html,subprocess,wave
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from training.listening_audio import render_notes,RATE
from training.listening_factorial import cross_notes
ROOT=Path(__file__).resolve().parents[1]
def main():
 out=ROOT/'training/runs/mechanical-diagnostic-v66';out.mkdir(exist_ok=False);p=ROOT/'training/reports/long-path-v64-listening.json';r=json.loads(p.read_text());sources={c['arm']:c['events'] for c in r['clips'] if c['group']==2};conditions=[('A','v64','v64'),('B','v64','v61'),('C','v61','v64'),('D','v61','v61')];items=[];pcms=[];prompt=[(i*24,0,p,24,76) for i,p in enumerate((60,62,64))]
 for label,pitch,rhythm in conditions:
  notes=cross_notes(sources[pitch],sources[rhythm]);assert [n[2] for n in notes]==[n[2] for n in sources[pitch]];assert [(n[0],n[3]) for n in notes]==[(n[0],n[3]) for n in sources[rhythm]];assert all(n[4]==76 for n in notes);assert all(b[0]>=a[0]+a[3] for a,b in zip(prompt+notes,(prompt+notes)[1:]));pcms.append(render_notes(prompt+notes,ROOT/'public/soundfonts/GeneralUser-GS.sf2',100));items.append(dict(label=label,pitch_source=pitch,rhythm_source=rhythm,notes=notes))
 gain=.88/max(float(abs(a).max()) for a in pcms);dest=ROOT/'training/review';blocks=[];qa=[]
 for item,a in zip(items,pcms):
  stem='mechanical-v66-'+item['label'];wav=out/(stem+'.wav');mp3=dest/(stem+'.mp3')
  with wave.open(str(wav),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(RATE);w.writeframes((a*gain*32767).astype('<i2').tobytes())
  subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(wav),'-codec:a','libmp3lame','-b:a','48k','-map_metadata','-1',str(mp3)],check=True);raw=subprocess.check_output(['ffmpeg','-hide_banner','-loglevel','error','-i',str(mp3),'-f','f32le','-ac','1','-ar',str(RATE),'-']);decoded=np.frombuffer(raw,dtype='<f4');assert np.isfinite(decoded).all() and (decoded*decoded).mean()>1e-9 and abs(decoded).max()<.99;qa.append(dict(file=str(mp3.relative_to(ROOT)),sha256=hashlib.sha256(mp3.read_bytes()).hexdigest(),seconds=len(decoded)/RATE,peak=float(abs(decoded).max())));blocks.append('<section><h2>'+item['label']+'</h2><audio controls preload="none" src="data:audio/mpeg;base64,'+base64.b64encode(mp3.read_bytes()).decode()+'"></audio></section>')
 page='<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>机械感来源诊断</title><style>body{font:18px system-ui;max-width:800px;margin:35px auto;padding:20px}p{line-height:1.7}audio{width:100%}section{padding:10px;border-bottom:1px solid #aaa}</style><h1>机械感来源诊断</h1><p>这次没有训练新模型。四段将之前第二组的音高与节奏交叉组合，所有音力度统一76，开头C4D4E4、钢琴、100BPM及增益相同。属于诊断性人工拼接，不代表模型已学会这些变化；交叉组合可能破坏原有重音与音高配合，因此只能提供有限线索。</p><p>A/B音高相同，节奏不同；C/D也是如此。A/C节奏相同、音高不同；B/D也是如此。只需先听一对，不需要安装或更新Studio。</p>'+''.join(blocks)+'<details><summary>来源与控制变量</summary><pre>'+html.escape(json.dumps([{k:i[k] for k in ('label','pitch_source','rhythm_source')} for i in items],indent=2))+'</pre></details><details><summary>音源许可</summary><pre>'+html.escape((ROOT/'public/soundfonts/GENERALUSER-LICENSE.txt').read_text())+'</pre></details><script>document.querySelectorAll("audio").forEach(a=>a.addEventListener("play",()=>document.querySelectorAll("audio").forEach(b=>{if(a!==b)b.pause()})))</script>'
 (dest/'mechanical-v66-diagnostic.html').write_text(page);report=dict(kind='CONTROLLED_DIAGNOSTIC_NOT_MODEL_PREDICTION',optimizer_updates=0,source_report_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),conditions=items,velocity=76,bpm=100,shared_gain=gain,audio_qa=qa,installed=False,music_quality_verified=False,scope='Pitch/rhythm crossing can break intended phrase accent relationships. Fixed diagnostic, not proof of independent causal quality or a trained improvement. Personal research sources only.');(ROOT/'training/reports/mechanical-v66-diagnostic.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(optimizer_updates=0,audio=qa),indent=2))
if __name__=='__main__':main()
