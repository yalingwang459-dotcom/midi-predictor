#!/usr/bin/env python3
"""Independent preference collection: fixed rhythm/velocity,compare pitches only."""
import base64,hashlib,html,importlib.util,json,random,subprocess,sys,wave
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from training.train import load_data
from training.interval_note_model import unpack
from training.temporal_note_model import features
from training.capacity_note_model import CapacityNoteModel
from training.listening_audio import RATE,render_notes
spec=importlib.util.spec_from_file_location('review',Path(__file__).with_name('make-listening-validation.py'));review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
ROOT=Path(__file__).resolve().parent.parent

def main():
 torch.set_num_threads(1);_,splits,dh=load_data(ROOT/'training/data/source-integrity-personal-v29');old=json.loads((ROOT/'training/reports/listening-validation-v40-key.json').read_text());excluded={c['composition'] for c in old['cases']};used=set(excluded);selected=[]
 for split,phase in [('train','fit'),('validation','gate')]:
  rows=splits[split]
  for style in ('classical','pop_song','traditional_tune'):
   candidates=[]
   for index,r in enumerate(rows):
    if r['style']!=style or r['context_notes']<32 or r['composition_id'] in used:continue
    notes,_=unpack(r);notes=notes[-32:]
    if not 192<=notes[-1][0]+notes[-1][3]-notes[0][0]<=576:continue
    candidates.append((index,r,notes,r['observed_timing'][-32:]))
   if not candidates:raise ValueError('Missing independent source context')
   chosen=min(candidates,key=lambda e:review.key(e[1]));selected.append((split,phase,*chosen));used.add(chosen[1]['composition_id'])
 assert len(selected)==6 and len({e[3]['composition_id'] for e in selected})==6
 out=ROOT/'training/runs/pitch-preference-v43';out.mkdir(parents=True,exist_ok=True)
 if (out/'private-manifest.json').exists():raise ValueError('Preserve published review and labels')
 cp=ROOT/'training/runs/capacity-note-personal-v39/seed-42/width160.pt';state=torch.load(cp,weights_only=True);assert state['data_hash']==dh
 model=CapacityNoteModel(160);model.load_state_dict(state['model'],strict=True);model.eval();soundfont=ROOT/'public/soundfonts/GeneralUser-GS.sf2';private=[];public=[];renders=[];rng=random.Random(204300)
 for number,(split,phase,index,row,notes,timing) in enumerate(selected,1):
  prefix=notes[:8];pt=timing[:8];source=[list(n) for n in notes[8:]];st=timing[8:];history=list(prefix);beats=list(pt);generated=[]
  with torch.inference_mode():
   for template,beat in zip(source,st):
    # Target timing is attached AFTER pitch prediction; no future timing or pitch in input.
    x=torch.tensor([features(history,beats,64)]);z=model(x)[0];pitch=history[-1][2]+int(z.argmax())-127;n=list(template);n[2]=pitch
    generated.append(n);history.append(n);beats.append(beat)
  assert [[n[i] for i in (0,1,3,4)] for n in generated]==[[n[i] for i in (0,1,3,4)] for n in source]
  candidates=[('source',source),('pitch_only_model',generated)];rng.shuffle(candidates);ident=f'v43-{number}';clips=[];meta=[]
  for letter,(origin,cont) in zip('AB',candidates):
   events=[list(n) for n in prefix]+cont;pcm=render_notes(events,soundfont);assert np.isfinite(pcm).all() and np.mean(pcm*pcm)>1e-9
   renders.append((ident,letter,pcm));clips.append(dict(letter=letter));meta.append(dict(letter=letter,origin=origin,events=events,scores=review.score(model,prefix,pt,cont,st)))
  public.append(dict(id=ident,number=number,prefix_seconds=(prefix[-1][0]+prefix[-1][3]-prefix[0][0])*60/100/24,clips=clips))
  private.append(dict(id=ident,source_split=split,phase=phase,source_row=index,work=row['song_id'],composition=row['composition_id'],style=row['style'],source_target_start=row['source_target_start'],prefix=prefix,candidates=meta))
 peak=max(float(np.max(np.abs(pcm))) for _,_,pcm in renders);gain=.88/peak
 for ident,letter,pcm in renders:
  wav=out/f'{ident}-{letter}.wav';mp3=wav.with_suffix('.mp3')
  with wave.open(str(wav),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(RATE);w.writeframes((pcm*gain*32767).astype('<i2').tobytes())
  subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(wav),'-codec:a','libmp3lame','-b:a','64k','-map_metadata','-1',str(mp3)],check=True)
  for c in public:
   if c['id']==ident:
    for a in c['clips']:
     if a['letter']==letter:a['audio']=base64.b64encode(mp3.read_bytes()).decode()
 page=review.html_page(public).replace('midi-listening-v40','midi-listening-v43').replace("['A','B','C']","['A','B']").replace('5 组，每组 A/B/C。','6 组，每组 A/B。')
 page=page.replace('相同钢琴、100 BPM、相同总增益；保留音符节奏与力度。每段为连续接受 24 次单音补全的对照，不代表产品改成整段生成。','相同钢琴、100 BPM。每组两条的前文、节奏、音长和力度完全相同，只比较音高走向。这是固定节奏的控制实验，不代表预测模型已经改善。')
 page=page.replace('请根据前后衔接、节奏和重复是否有作用判断，不需要按某套乐理打分。','请主要判断旋律走向、音高关系和重复是否有作用；每组节奏相同。')
 page=page.replace('下一音补全：先确认什么算接得自然','音高走向对照：相同节奏，哪条接得自然')
 page=page.replace('原作片段、模型输出和人工对照都可能有不合适之处','原作片段和音高预测都可能有不合适之处')
 credits=(ROOT/'training/review/README.md').read_text().replace('Listening research only — v40','Pitch preference research — v43');credits=credits[:credits.index('Source work IDs represented')]+"Source work IDs represented (no candidate letters):\n"+'\n'.join('- '+c['work']+' — '+c['composition'] for c in private)+'\n\nFixed-rhythm counterfactual pitch study: matching onsets,durations,velocities;source rhythm is a presentation control,not a generated result. No v40composition reused.\n'
 # Reuse full collection attribution; list current works and source transformation.
 credits+='\nHentschel,Neuwirth & Rohrmeier(2021), https://doi.org/10.5334/tismir.63 ; DCMLab/mozart_piano_sonatas CC BY-NC-SA4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/ . Wang et al.(2020),POP909,ISMIR. music21 O\u2019Neill ABC source encoder credits remain applicable.\n'
 appendix='<details><summary>来源与个人研究范围（建议评价后查看）</summary><pre style="white-space:pre-wrap">'+html.escape(credits)+'</pre></details>'
 appendix+='<details><summary>GeneralUser 音源许可全文</summary><pre style="white-space:pre-wrap">'+html.escape((ROOT/'public/soundfonts/GENERALUSER-LICENSE.txt').read_text())+'</pre></details>'
 page=page.replace('</html>',appendix+'</html>');dest=ROOT/'training/review/listening-v43.html';dest.write_text(page)
 manifest=dict(schema='midi-listening-v43',letters='AB',data_hash=dh,checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),excluded_v40_compositions=sorted(excluded),cases=private,scope='6composition-disjoint contexts; first3TRAIN fit,last3validation gate,frozen before labels. Fixed source rhythm/velocity controlled study,not full model continuation. No source automatically accepted. Gate labels never used to fit,tune or choose epochs. v40labels remain locked out of fitting; no human labels or training yet.')
 (out/'private-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 key={k:v for k,v in manifest.items() if k!='cases'};key['cases']=[{**{k:v for k,v in c.items() if k not in ('prefix','candidates')},'candidates':[{k:v for k,v in a.items() if k!='events'} for a in c['candidates']]} for c in private]
 (ROOT/'training/reports/pitch-preference-v43-key.json').write_text(json.dumps(key,ensure_ascii=False,indent=2)+'\n')
 (ROOT/'training/review/SOURCES-V43.md').write_text(credits)
 print(json.dumps(dict(page=str(dest),bytes=dest.stat().st_size,groups=6,clips=12,fit_groups=3,gate_groups=3,compositions=6),indent=2))
if __name__=='__main__':main()
