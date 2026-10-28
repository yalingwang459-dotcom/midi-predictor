#!/usr/bin/env python3
"""Build a blinded TRAIN-only listening set; no automatic musicality labels."""
import base64,hashlib,html,json,random,subprocess,sys,wave
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
from training.train import load_data
from training.interval_note_model import unpack
from training.temporal_note_model import features
from training.capacity_note_model import CapacityNoteModel
from training.trajectory_contrast import build_pairs,trajectory_scores
from training.trajectory_diagnostics import repetition_runs,trajectory_pattern_summary
from training.listening_audio import RATE,render_notes
ROOT=Path(__file__).resolve().parent.parent

def key(row):return hashlib.sha256(f"{row['song_id']}:{row['source_target_start']}".encode()).hexdigest()

def select(rows):
    eligible=[]
    for index,row in enumerate(rows):
        if row['context_notes']<32:continue
        notes,_=unpack(row);notes=notes[-32:]
        if notes[-1][0]+notes[-1][3]-notes[0][0]>576:continue
        xx=features(notes,row['observed_timing'][-32:],64)
        stats=repetition_runs([[n[1],n[3],n[2],n[4]] for n in xx[8:32]])
        eligible.append(dict(index=index,row=row,notes=notes,timing=row['observed_timing'][-32:],stats=stats,x=xx))
    selected=[];used=set()
    for role,condition in [('natural_repeat',lambda e:8<=e['stats']['same_pitch']<24),('natural_alternation',lambda e:8<=e['stats']['alternating_pitch']<24 and e['stats']['same_pitch']<8)]:
        choices=[e for e in eligible if condition(e) and e['row']['composition_id'] not in used]
        if not choices:raise ValueError('Missing source repetition control')
        e=min(choices,key=lambda e:key(e['row']));selected.append((role,e));used.add(e['row']['composition_id'])
    ordinary=[]
    for style in ('classical','pop_song','traditional_tune'):
        choices=[e for e in eligible if e['row']['style']==style and e['row']['composition_id'] not in used]
        if not choices:raise ValueError('Missing repertoire')
        e=min(choices,key=lambda e:key(e['row']));ordinary.append((style,e));used.add(e['row']['composition_id'])
    return ordinary+selected

def labels_to_notes(prefix,labels):
    result=[];previous=prefix[-1]
    for interval,gap,duration,velocity_bin in labels:
        n=[previous[0]+previous[3]+gap,0,previous[2]+interval-127,duration,min(127,velocity_bin*8+4)]
        result.append(n);previous=n
    return result

def score(model,prefix,prefix_timing,continuation,continuation_timing):
    notes=list(prefix);timing=list(prefix_timing);states=[];labels=[]
    for note,beat in zip(continuation,continuation_timing):
        states.append(features(notes,timing,64));last=notes[-1]
        labels.append([note[2]-last[2]+127,note[0]-last[0]-last[3],note[3],min(15,note[4]//8)])
        notes.append(note);timing.append(beat)
    xx=torch.tensor([states]);yy=torch.tensor([labels])
    with torch.inference_mode():
        joint,_=trajectory_scores(model,xx,yy);z=model(xx.flatten(0,1));pitch=z[0].log_softmax(-1).gather(1,yy.flatten(0,1)[:,0:1]).mean()
    return dict(mean_joint_log_probability=float(joint/24),mean_pitch_log_probability=float(pitch),structural_runs=repetition_runs(labels),pattern_summary=trajectory_pattern_summary(labels))

def html_page(cases):
    cards=[]
    for case in cases:
        clips=[]
        for clip in case['clips']:
            clips.append(f'''<article><h3>{clip['letter']}</h3><audio controls preload="none" src="data:audio/mpeg;base64,{clip['audio']}"></audio><div class="rate"><label><input type="radio" name="{case['id']}-{clip['letter']}" value="natural">接得自然</label><label><input type="radio" name="{case['id']}-{clip['letter']}" value="unnatural">接得不自然</label><label><input type="radio" name="{case['id']}-{clip['letter']}" value="unsure" checked>待定</label></div></article>''')
        cards.append(f'''<section data-case="{case['id']}"><h2>第 {case['number']} 组</h2><p>每条开头相同，约 {case['prefix_seconds']:.1f} 秒后进入候选续写。可判并列，也可以全部不自然。</p>{''.join(clips)}<label class="note">可选备注<input name="{case['id']}-note" placeholder="例如：重复有作用 / 后面卡住了 / 接不上前文"></label></section>''')
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MIDI 连续补全试听</title><style>body{max-width:920px;margin:28px auto;padding:0 18px;background:#101923;color:#eff4fa;font:17px/1.6 system-ui}h1{font-size:27px}h2{font-size:23px}h3{margin:0 0 7px}p{color:#c5d3e0}section{margin:26px 0;padding:20px;background:#1b2b3b;border-radius:14px}article{padding:14px;margin:12px 0;background:#24394d;border-radius:10px}audio{width:100%}.rate{display:flex;gap:20px;flex-wrap:wrap}input[type=radio]{width:18px;height:18px}.note{display:block}input:not([type=radio]){display:block;width:95%;font:inherit;padding:8px;margin:6px 0}button{background:#9bd3ff;color:#102033;border:0;border-radius:8px;padding:12px 18px;font:inherit;cursor:pointer}textarea{width:100%;height:130px;background:#172633;color:#eff4fa}footer{color:#aabaca;font-size:14px;margin:25px 0}</style><h1>下一音补全：先确认什么算接得自然</h1><p>5 组，每组 A/B/C。请根据前后衔接、节奏和重复是否有作用判断，不需要按某套乐理打分。相同钢琴、100 BPM、相同总增益；保留音符节奏与力度。每段为连续接受 24 次单音补全的对照，不代表产品改成整段生成。</p><p>候选来源暂不显示。原作片段、模型输出和人工对照都可能有不合适之处；可以并列、全部不自然或保留待定。</p>'''+''.join(cards)+'''<button id="save">保存评价 JSON</button><p id="status"></p><details><summary>无法保存时，复制这里的评价</summary><textarea id="result" readonly></textarea></details><footer>仅供个人研究试听。钢琴音源 GeneralUser GS 2.0.3；音源未修改。试听文件不更新 Studio，不联网提交评价，不运行训练。原始音乐片段的来源许可仍适用，不作为商业授权。评价只保存在当前浏览器或你导出的文件中。</footer><script>
const storageKey='midi-listening-v40-ratings';
function payload(){return {schema:'midi-listening-v40',cases:[...document.querySelectorAll('section[data-case]')].map(s=>({id:s.dataset.case,ratings:Object.fromEntries(['A','B','C'].map(l=>[l,s.querySelector(`input[name="${s.dataset.case}-${l}"]:checked`).value])),note:s.querySelector('input:not([type=radio])').value}))}}
function refresh(){const data=payload();document.querySelector('#result').value=JSON.stringify(data,null,2);try{localStorage.setItem(storageKey,JSON.stringify(data))}catch(e){}}
try{const old=JSON.parse(localStorage.getItem(storageKey));if(old)for(const c of old.cases){for(const [l,v] of Object.entries(c.ratings)){const el=document.querySelector(`input[name="${c.id}-${l}"][value="${v}"]`);if(el)el.checked=true}const n=document.querySelector(`input[name="${c.id}-note"]`);if(n)n.value=c.note||''}}catch(e){}
document.addEventListener('change',refresh);document.addEventListener('input',refresh);
document.querySelector('#save').onclick=()=>{refresh();const data=payload();const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.download='midi-listening-v40-ratings.json';a.click();document.querySelector('#status').textContent='评价已导出。把 JSON 文件发回对话即可；待定项不会自动当成不自然。';setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')for(const a of document.querySelectorAll('audio'))if(a!==e.target)a.pause()},true);refresh();
</script></html>'''

def main():
    torch.set_num_threads(1);_,splits,dh=load_data(ROOT/'training/data/source-integrity-personal-v29')
    out=ROOT/'training/runs/listening-validation-v40';out.mkdir(parents=True,exist_ok=True)
    if (out/'private-manifest.json').exists():raise ValueError('Preserve existing listening set and labels')
    soundfont=ROOT/'public/soundfonts/GeneralUser-GS.sf2';checkpoint=ROOT/'training/runs/capacity-note-personal-v39/seed-42/width160.pt'
    state=torch.load(checkpoint,weights_only=True);assert state['data_hash']==dh
    model=CapacityNoteModel(160);model.load_state_dict(state['model'],strict=True);model.eval()
    selected=select(splits['train']);private=[];public=[];renders=[];rng=random.Random(204040)
    for number,(role,e) in enumerate(selected,1):
        notes=e['notes'];timing=e['timing'];prefix=notes[:8];pt=timing[:8];source=notes[8:];source_timing=timing[8:]
        pair=build_pairs(model,torch.tensor([e['x']]),24)
        assert torch.equal(pair['negative_states'][0,0,:8],torch.tensor(e['x'][:8])) and not pair['negative_states'][0,0,8:].any()
        generated=labels_to_notes(prefix,pair['negative_labels'][0].tolist())
        # Phases already present in each own generated history; derive the final one.
        generated_timing=[];last=prefix[-1];mid,phase=pt[-1]
        bar=((mid-1)//4+1)*96//(2,4,8,16)[(mid-1)%4]
        for n in generated:
            phase=(phase+last[3]+n[0]-last[0]-last[3])%bar;generated_timing.append([mid,phase]);last=n
        synthetic=[list(n) for n in source];p0=prefix[-1][2];p1=p0+2 if p0<=125 else p0-2
        alternating=role in ('traditional_tune','natural_alternation')
        for i,n in enumerate(synthetic):n[2]=p1 if alternating and i%2 else p0
        candidates=[('source',source,source_timing),('model',generated,generated_timing),('constructed_alternation' if alternating else 'constructed_same_pitch',synthetic,source_timing)]
        rng.shuffle(candidates);case_id=f'case-{number}';clips=[];metadata=[]
        for letter,(origin,continuation,ct) in zip('ABC',candidates):
            events=[list(n) for n in prefix]+[list(n) for n in continuation]
            pcm=render_notes(events,soundfont);assert np.isfinite(pcm).all() and float(np.mean(pcm**2))>1e-9
            renders.append((case_id,letter,pcm));clips.append(dict(letter=letter))
            metadata.append(dict(letter=letter,origin=origin,events=events,scores=score(model,prefix,pt,continuation,ct)))
        prefix_seconds=(prefix[-1][0]+prefix[-1][3]-prefix[0][0])*60/100/24
        public.append(dict(id=case_id,number=number,prefix_seconds=prefix_seconds,clips=clips))
        private.append(dict(id=case_id,role=role,train_row=e['index'],work=e['row']['song_id'],composition=e['row']['composition_id'],style=e['row']['style'],source_target_start=e['row']['source_target_start'],source_structure=e['stats'],prefix=prefix,candidates=metadata))
    peak=max(float(np.max(np.abs(pcm))) for _,_,pcm in renders);gain=.88/peak
    for case_id,letter,pcm in renders:
        wav=out/f'{case_id}-{letter}.wav';mp3=wav.with_suffix('.mp3');scaled=pcm*gain
        assert float(np.max(np.abs(scaled)))<=.88001
        with wave.open(str(wav),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(RATE);w.writeframes((scaled*32767).astype('<i2').tobytes())
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(wav),'-codec:a','libmp3lame','-b:a','64k','-map_metadata','-1',str(mp3)],check=True)
        data=base64.b64encode(mp3.read_bytes()).decode()
        for c in public:
            if c['id']==case_id:
                for a in c['clips']:
                    if a['letter']==letter:a['audio']=data
    destination=ROOT/'training/review';destination.mkdir(parents=True,exist_ok=True);page=destination/'listening-v40.html';page.write_text(html_page(public))
    manifest=dict(data_hash=dh,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),soundfont_sha256=hashlib.sha256(soundfont.read_bytes()).hexdigest(),render=dict(bpm=100,sample_rate=RATE,one_global_gain=gain,reverb=False,chorus=False),cases=private,scope='TRAIN-only listening curation; source repetitions/alternations are controls, not automatic positive musicality labels. Model seed fixed42 before case selection. Source-based selection then anonymous candidate permutation; candidate origins not shown in review UI. No preference labels/training/deployment yet; unsure is unknown. Personal noncommercial research only.')
    (out/'private-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    review_key={k:v for k,v in manifest.items() if k!='cases'}
    review_key['cases']=[{**{k:v for k,v in c.items() if k not in ('prefix','candidates')},'candidates':[{k:v for k,v in a.items() if k!='events'} for a in c['candidates']]} for c in private]
    (ROOT/'training/reports/listening-validation-v40-key.json').write_text(json.dumps(review_key,indent=2)+'\n')
    credits='''# Listening research only — v40

This self-contained HTML contains embedded MP3, not a Studio update or installer. Download the HTML and open it locally. The page sends no network requests. Do not open the candidate key before reviewing if you want anonymous A/B/C judgments.

Personal noncommercial research only; no blanket commercial rights granted. Original music/source rights remain applicable. Source excerpts are transcribed single-staff crops, at100BPM through GeneralUserGS, not original recordings.

Source collections: OpenScore/StringQuartets CC0 (revision9be3df2ace482130fe031b9e8a647cdf112ed243); DCMLab/mozart_piano_sonatas, CC BY-NC-SA4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/; revision5337257a5318711e6302cfe85c3f1a6ade3c6271); POP909 (d83e6edba6872a704f5d3b8b32f5cb540088dae6), repository license does not clear underlying songs; music21v9.7.1 O'Neill's corpus, its distributed corpus rights remain applicable. Mozart-derived portions retain the source's CC BY-NC-SA terms. This file is excluded from the explicit desktop-package whitelist.

SoundFont: GeneralUserGS2.0.3, original unchanged, source https://github.com/mrbumpy409/GeneralUser-GS revision684543d5e5efaef08d02be50dcda8d552478fa60; see public/soundfonts/GENERALUSER-LICENSE.txt for full terms. Rendered by system FluidSynth with reverb/chorus disabled.

Source work IDs represented (not candidate letter assignments):
'''+'\n'.join('- '+c['work']+' — '+c['composition'] for c in private)+'\n'
    credits+='\nAttribution: Hentschel, J., Neuwirth, M., & Rohrmeier, M. (2021), The Annotated Mozart Sonatas: Score, harmony, and cadence, https://doi.org/10.5334/tismir.63 ; source https://github.com/DCMLab/mozart_piano_sonatas . POP909: Wang et al. (2020), POP909: A Pop-song Dataset for Music Arrangement Generation, ISMIR, https://github.com/music-x-lab/POP909-Dataset . O’Neill ABC encoding as distributed with music21, John Chambers (1999); musical collection credited to F./J. O’Neill in source headers. Source excerpt adaptations: single-staff crops/24ticks per quarter/100BPM/SF2 piano, not original audio.\n'
    (destination/'README.md').write_text(credits)
    attribution='<details><summary>来源与许可（建议评价后查看）</summary><pre style="white-space:pre-wrap">'+html.escape(credits)+'</pre></details>'
    attribution+='<details><summary>GeneralUser 音源许可全文</summary><pre style="white-space:pre-wrap">'+html.escape((ROOT/'public/soundfonts/GENERALUSER-LICENSE.txt').read_text())+'</pre></details>'
    page.write_text(page.read_text().replace('</html>',attribution+'</html>'))
    (out/'public-review.json').write_text(json.dumps([{k:v for k,v in c.items() if k!='clips'} for c in public],indent=2)+'\n')
    print(json.dumps(dict(page=str(page),bytes=page.stat().st_size,groups=len(public),clips=len(renders),global_peak_after_gain=.88,source_controls=[dict(role=c['role'],source_structure=c['source_structure']) for c in private if c['role'].startswith('natural_')]),indent=2))
if __name__=='__main__':main()
