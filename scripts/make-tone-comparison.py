"""Reproduce actual pretrained generation and level-matched native PCM examples.
Build scripts/render-desktop-comparison.cpp against studio_audio_core first.
No network, training or source-score mutation. All model hashes checked by engine.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--renderer',type=Path,required=True)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(4)
    from training.multitrack_backend import MultitrackEngine
    from training.harmony import parse_chord,tones
    examples=ROOT/'desktop/examples';source=examples/'harmony-source.json'
    project=json.loads(source.read_text());original=copy.deepcopy(project)
    engine=MultitrackEngine(args.weights/'config.json',args.weights/'model.safetensors','cpu')
    report=dict(model=engine.info,seed=42,melody_unchanged=True,musical_quality_verified=False,
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),runs=[])
    for guided in (False,True):
        value=dict(project=project,selected_track_id=project['tracks'][0]['id'],task='accompany',bars=4,
                   start_bar=1,instruments=['guitar','bass','strings','drums'],seed=42,harmony_guidance=guided)
        result=engine.generate(value)
        assert project==original
        output=copy.deepcopy(project)
        for i,track in enumerate(result['tracks']):output['tracks'].append(dict(id=f'generated-{i}',mute=False,solo=False,**track))
        output.update(chords=' | '.join(result['harmony']['chords']),harmony_start_bar=1,harmony_bars=4,harmony_guidance=guided)
        name='guided' if guided else 'unguided'
        (examples/f'harmony-{name}.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
        item=dict(guided=guided,harmony=result['harmony'],time_ms=result['timing']['total_ms'],
                  notes={t['instrument']:len(t['notes']) for t in result['tracks']})
        # A diagnostic of this chosen chord plan, explicitly not aesthetic quality.
        hits=count=0
        for track in result['tracks']:
            if track['instrument']=='drums':continue
            for note in track['notes']:
                beat=note['start_beat']
                if abs(beat-round(beat))<.06 and round(beat)%2==0:
                    count+=1;hits+=note['pitch']%12 in tones(parse_chord(result['harmony']['chords'][min(3,int(beat//4))]))
        item['strong_onsets_in_planned_chord']={'hits':hits,'total':count,'aesthetic_score':False}
        report['runs'].append(item)
        print(name,item['notes'],item['time_ms'],flush=True)
    (examples/'harmony-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    out=examples/'tone-harmony-comparison';out.mkdir(exist_ok=True)
    cases=[('01-旧音源-相同音符.wav','harmony-unguided.json','legacy'),
           ('02-SF2音源-相同音符.wav','harmony-unguided.json',str(ROOT/'public/soundfonts/GeneralUser-GS.sf2')),
           ('03-SF2音源-和声引导.wav','harmony-guided.json',str(ROOT/'public/soundfonts/GeneralUser-GS.sf2'))]
    rendered=[]
    for name,project_file,bank in cases:
        result=subprocess.run([str(args.renderer),str(examples/project_file),bank,str(out/name),'1'],check=True,capture_output=True,text=True)
        rendered.append(dict(file=name,source=project_file,bank=bank.split('/')[-1],**json.loads(result.stdout)))
    target=min(.035,*[.9*x['raw_rms']/x['raw_peak'] for x in rendered])
    for (name,project_file,bank),item in zip(cases,rendered):
        gain=target/item['raw_rms'];item.update(matched_rms=target,gain=gain)
        subprocess.run([str(args.renderer),str(examples/project_file),bank,str(out/name),str(gain)],check=True)
    (out/'render-validation.json').write_text(json.dumps(rendered,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':main()
