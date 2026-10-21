"""Create offline ensemble previews with verified weights and the native renderer.
Usage: python scripts/make-ensemble-preview.py --weights training/runs/midi-model-verified --renderer /path/to/render-desktop-comparison
The reference MP3 is never read. No training, auto-download or native GUI changes.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import wave
import math

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))

def write_midi(song,path):
    import mido
    from training.desktop_service import PROGRAMS
    midi=mido.MidiFile(ticks_per_beat=480)
    header=mido.MidiTrack();midi.tracks.append(header)
    header.append(mido.MetaMessage('set_tempo',tempo=mido.bpm2tempo(song['tempo'])))
    header.append(mido.MetaMessage('time_signature',numerator=4,denominator=4))
    for i,part in enumerate(song['tracks']):
        track=mido.MidiTrack();midi.tracks.append(track)
        channel=9 if part['instrument']=='drums' else i
        track.append(mido.MetaMessage('track_name',name=part['instrument']))
        track.append(mido.Message('program_change',channel=channel,program=0 if channel==9 else PROGRAMS[part['instrument']]))
        events=[]
        for note in part['notes']:
            events.append((round(note['start_beat']*480),1,note))
            events.append((round((note['start_beat']+note['duration_beats'])*480),0,note))
        last=0
        for tick,on,note in sorted(events,key=lambda e:(e[0],e[1],e[2]['pitch'])):
            track.append(mido.Message('note_on' if on else 'note_off',channel=channel,note=note['pitch'],velocity=note['velocity'] if on else 0,time=tick-last));last=tick
        track.append(mido.MetaMessage('end_of_track'))
    midi.save(path)

def render(folder,renderer,seeds):
    reports=[]
    for seed in seeds:
        output=folder/f'candidate-{seed}.wav'
        value=json.loads(subprocess.run([str(renderer),str(folder/f'candidate-{seed}.json'),str(ROOT/'public/soundfonts/GeneralUser-GS.sf2'),str(output),'1'],check=True,capture_output=True,text=True).stdout)
        reports.append(dict(seed=seed,**value))
    target=min(.04,*[.88*r['raw_rms']/r['raw_peak'] for r in reports])
    for item in reports:
        seed=item['seed'];output=folder/f'candidate-{seed}.wav';gain=target/item['raw_rms']
        item.update(matched_rms=target,gain=gain)
        subprocess.run([str(renderer),str(folder/f'candidate-{seed}.json'),str(ROOT/'public/soundfonts/GeneralUser-GS.sf2'),str(output),str(gain)],check=True)
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(output),'-codec:a','libmp3lame','-b:a','192k',str(folder/f'candidate-{seed}.mp3')],check=True)
        with wave.open(str(output),'rb') as f:
            data=f.readframes(f.getnframes());width=f.getsampwidth()
            values=[int.from_bytes(data[i:i+width],'little',signed=True)/(2**(width*8-1)) for i in range(0,len(data),width)]
            item.update(measured_rms=math.sqrt(sum(x*x for x in values)/len(values)),measured_peak=max(abs(x) for x in values))
        assert abs(item['measured_rms']-target)<1e-5 and item['measured_peak']<.98
    (folder/'render-report.json').write_text(json.dumps(reports,indent=2)+'\n')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--weights',type=Path,required=True);parser.add_argument('--renderer',type=Path,required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[47,101]);parser.add_argument('--render-existing',action='store_true')
    args=parser.parse_args();folder=ROOT/'desktop/examples/rnb-preview';folder.mkdir(exist_ok=True)
    if not args.render_existing:
        import torch
        torch.set_num_threads(4)
        from training.ensemble_preview import make_prompt,continue_ensemble
        from training.multitrack_backend import MultitrackEngine
        prompt=make_prompt();(folder/'prompt.json').write_text(json.dumps(prompt,ensure_ascii=False,indent=2)+'\n')
        engine=MultitrackEngine(args.weights/'config.json',args.weights/'model.safetensors','cpu')
        for seed in args.seeds:
            song,report=continue_ensemble(engine,prompt,seed=seed)
            report['section_note_counts']=[{t['instrument']:sum(a<=n['start_beat']<a+16 for n in t['notes']) for t in song['tracks']} for a in [0,16,32,48]]
            (folder/f'candidate-{seed}.json').write_text(json.dumps(song,ensure_ascii=False,indent=2)+'\n')
            (folder/f'candidate-{seed}-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
            print(seed,report['generated_notes'],flush=True)
    for seed in args.seeds:write_midi(json.loads((folder/f'candidate-{seed}.json').read_text()),folder/f'candidate-{seed}.mid')
    render(folder,args.renderer,args.seeds)

if __name__=='__main__':main()
