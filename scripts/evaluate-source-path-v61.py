#!/usr/bin/env python3
"""Held-out paired-context check and fixed diagnostic audio for research retrieval."""
import sys,json,hashlib,base64,html,wave,subprocess,statistics,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from training.source_path_model import SourcePathModel,encode_events,realize_path
from training.listening_audio import render_notes,RATE
ROOT=Path(__file__).resolve().parents[1]
@torch.inference_mode()
def main():
 torch.set_num_threads(1);folder=ROOT/'training/runs/source-path-v61';frozen=json.loads((folder/'frozen-inputs.json').read_text());memory=frozen['memory'];model=SourcePathModel();model.load_state_dict(torch.load(folder/'model.pt',weights_only=True)['model']);model.eval();rows={}
 # All eligible held-out compositions, deterministic first window; never used as retrieval memory.
 with (ROOT/'training/data/native-history-personal-v51/validation.jsonl').open() as f:
  for line in f:
   r=json.loads(line);ns=r['note_context']+[r['note_target']]
   if len(ns)>=16 and r['composition_id'] not in rows:rows[r['composition_id']]=dict(context=ns[:-8],future=ns[-8:],style=r['style'])
 items=list(rows.values());c=model.embed([encode_events(r['context'][-32:],r['context'][-1][2]) for r in items],'context');f=model.embed([encode_events(r['future'],r['context'][-1][2],r['context'][-1]) for r in items],'future');scores=c@f.T;diag=scores.diag();ranks=(scores>=diag[:,None]).sum(-1);shuffled=torch.roll(c,1,0)@f.T;labels=torch.arange(len(items));pair=dict(works=len(items),chance_top1=1/len(items),true_top1=float((scores.argmax(-1)==labels).float().mean()),shuffled_top1=float((shuffled.argmax(-1)==labels).float().mean()),mean_reciprocal_rank=float((1/ranks.float()).mean()),median_rank=float(ranks.float().median()),candidate_scope='Validation futures only for paired matching evaluation; never inserted into train-only generation memory.')
 db=torch.cat([model.embed([encode_events(r['future'],r['context'][-1][2],r['context'][-1]) for r in memory[i:i+128]],'future') for i in range(0,len(memory),128)])
 prompts=[('单音 F5',[77]),('上行 C4–D4–E4',[60,62,64]),('交替 C4–D4–C4',[60,62,60])];clips=[];pcms=[];latencies=[]
 for title,pitches in prompts:
  context=[(i*24,0,p,24,80) for i,p in enumerate(pitches)];events=[];paths=[]
  while len(events)<24:
   start=time.perf_counter();q=model.embed([encode_events(context[-32:],context[-1][2])],'context');order=torch.argsort((q@db.T)[0],descending=True)
   for k in order.tolist():
    source=memory[k];path=realize_path(context,source['context'],source['future'])
    if path is not None:break
   else:raise ValueError('No source path')
   latencies.append((time.perf_counter()-start)*1000);events.extend(path);context.extend(path);paths.append(dict(work=source['work'],memory_index=k))
  clips.append(dict(title=title,prompt=pitches,events=events,paths=paths));pcms.append(render_notes(context,ROOT/'public/soundfonts/GeneralUser-GS.sf2',100))
 dest=ROOT/'training/review';out=folder/'audio';out.mkdir(exist_ok=False);gain=.88/max(float(np.abs(a).max()) for a in pcms);blocks=[];qa=[]
 for i,(item,a) in enumerate(zip(clips,pcms),1):
  wav=out/f'{i}.wav';mp3=dest/f'source-path-v61-{i}.mp3'
  with wave.open(str(wav),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(RATE);w.writeframes((a*gain*32767).astype('<i2').tobytes())
  subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(wav),'-codec:a','libmp3lame','-b:a','48k','-map_metadata','-1',str(mp3)],check=True)
  raw=subprocess.check_output(['ffmpeg','-hide_banner','-loglevel','error','-i',str(mp3),'-f','f32le','-ac','1','-ar',str(RATE),'-']);decoded=np.frombuffer(raw,dtype='<f4');assert np.isfinite(decoded).all() and float((decoded**2).mean())>1e-9 and abs(decoded).max()<.99
  qa.append(dict(file=str(mp3.relative_to(ROOT)),sha256=hashlib.sha256(mp3.read_bytes()).hexdigest(),seconds=len(decoded)/RATE,peak=float(abs(decoded).max())))
  blocks.append('<h2>'+html.escape(item['title'])+'</h2><audio controls src="data:audio/mpeg;base64,'+base64.b64encode(mp3.read_bytes()).decode()+'"></audio>')
 page='<!doctype html><meta charset="utf-8"><title>检索式单音预测研究试听</title><style>body{font:18px system-ui;max-width:800px;margin:40px auto;padding:20px}audio{width:100%}p{line-height:1.7}</style><h1>检索式预测 · 研究试听</h1><p>三个固定开头，每段后续为连续接受24次建议的结果。同一钢琴音源、100BPM、共同增益，无人工改音。新方法检索真实乐曲片段并整体移调衔接，保留源片段音程和节奏；不冒充自由创作模型。尚未通过音乐性试听验收，不更新Studio。个人非商业研究。</p>'+''.join(blocks)+'<details><summary>音源许可</summary><pre>'+html.escape((ROOT/'public/soundfonts/GENERALUSER-LICENSE.txt').read_text())+'</pre></details>'
 (dest/'source-path-v61-preview.html').write_text(page);report=dict(paired_validation=pair,clips=clips,audio_qa=qa,shared_gain=gain,path_query_linux_ms=dict(median=statistics.median(latencies),maximum=max(latencies)),music_quality_verified=False,minimum_mac_verified=False,installed=False,comparison='No matched old/new blind listening yet. These are fixed post-pilot diagnostic prompts, not the original frozen49-case evaluation.');(ROOT/'training/reports/source-path-v61-validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');print(json.dumps(dict(paired_validation=pair,audio_qa=qa,latencies=report['path_query_linux_ms']),indent=2))
if __name__=='__main__':main()
