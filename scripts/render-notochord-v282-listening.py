"""Posthoc task-fixture auditions, BOTH streams, replay saved native events without edits."""
import json,gzip,sys,hashlib,ctypes as C,ctypes.util,wave,subprocess,base64,html
from pathlib import Path
from fractions import Fraction as Q
import numpy as np,mido
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def render(events,font,rate=22050):
 lib=C.CDLL(ctypes.util.find_library('fluidsynth') or 'libfluidsynth.so.3');ptr=C.c_void_p;I=C.c_int
 def bind(name,args,result):f=getattr(lib,name);f.argtypes=args;f.restype=result;return f
 settings=bind('new_fluid_settings',[],ptr)();setnum=bind('fluid_settings_setnum',[ptr,C.c_char_p,C.c_double],I);setint=bind('fluid_settings_setint',[ptr,C.c_char_p,I],I);setnum(settings,b'synth.sample-rate',rate);setnum(settings,b'synth.gain',.4);setint(settings,b'synth.reverb.active',0);setint(settings,b'synth.chorus.active',0);synth=bind('new_fluid_synth',[ptr],ptr)(settings);sfid=bind('fluid_synth_sfload',[ptr,C.c_char_p,I],I)(synth,str(font).encode(),1);assert sfid>=0;assert bind('fluid_synth_program_select',[ptr,I,I,I,I],I)(synth,0,sfid,0,0)==0;on=bind('fluid_synth_noteon',[ptr,I,I,I],I);off=bind('fluid_synth_noteoff',[ptr,I,I],I);write=bind('fluid_synth_write_float',[ptr,I,ptr,I,I,ptr,I,I],I);chunks=[];clock=Q(0);frame=0
 def until(target):
  nonlocal frame
  while frame<target:
   count=min(2048,target-frame);left=np.zeros(count,np.float32);right=np.zeros(count,np.float32);assert write(synth,count,left.ctypes.data,0,1,right.ctypes.data,0,1)==0;chunks.append((left+right)*.5);frame+=count
 try:
  for e in events:
   clock+=Q(str(e['time']));until(round(float(clock)*rate));vel=round(e['vel']);assert 0<=vel<=127
   if vel:assert on(synth,0,e['pitch'],vel)==0
   else:assert off(synth,0,e['pitch'])==0
  until(round(float(clock)*rate)+round(.8*rate))
 finally:bind('delete_fluid_synth',[ptr],None)(synth);bind('delete_fluid_settings',[ptr],None)(settings)
 return np.concatenate(chunks)
def main():
 sys.path.insert(0,str(ROOT));from training.notochord_event_prefix import encode_event_prefix
 proof=json.loads((ROOT/'training/reports/notochord-v282-benchmark-verification.json').read_text());assert proof['complete'];p=json.loads((ROOT/'training/reports/notochord-v282-benchmark-protocol.json').read_text());traces=json.loads(gzip.decompress((ROOT/'training/research-archives/notochord-v282/traces.json.gz').read_bytes()));cases={x['case']:x for x in p['cases']};selected=[t for t in traces if cases[t['case']]['domain']=='synthetic' and cases[t['case']]['name'] in ('same3','step4')];assert len(selected)==4;out=ROOT/'training/research-archives/notochord-v282/listening';out.mkdir(exist_ok=False);temp=Path('/tmp/notochord-v282-listening-wav');temp.mkdir(exist_ok=True);font=ROOT/'public/soundfonts/GeneralUser-GS.sf2';rows=[]
 for t in selected:
  c=cases[t['case']];enc=encode_event_prefix(c['prefix'],len(c['prefix'])-1,80);events=list(enc['events'])
  for pair in t['native_pairs']:events.extend((pair['on'],pair['off']))
  pcm=render(events,font);assert np.isfinite(pcm).all() and float((pcm**2).mean())>1e-10;rows.append((t,c,enc,events,pcm))
 peak=max(float(np.abs(pcm).max()) for t,c,e,ev,pcm in rows);gain=.85/peak;results=[];cards=[]
 for t,c,enc,events,pcm in rows:
  key=f"{c['name']}-sample{t['base_sampling_seed']}";wav=temp/(key+'.wav');mp3=out/(key+'.mp3');mid=out/(key+'.mid');audio=pcm*gain
  with wave.open(str(wav),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(22050);f.writeframes(np.round(audio*32767).astype('<i2').tobytes())
  subprocess.run(['ffmpeg','-v','error','-y','-i',str(wav),'-codec:a','libmp3lame','-b:a','64k',str(mp3)],check=True);subprocess.run(['ffmpeg','-v','error','-i',str(mp3),'-f','null','-'],check=True)
  midi=mido.MidiFile(ticks_per_beat=9600);track=mido.MidiTrack();midi.tracks.append(track);track.append(mido.MetaMessage('set_tempo',tempo=mido.bpm2tempo(80),time=0));track.append(mido.Message('program_change',program=0,time=0));clock=Q(0);lasttick=0
  for e in events:
   clock+=Q(str(e['time']));at=round(float(clock*80/60*9600));assert at>=lasttick;vel=round(e['vel']);track.append(mido.Message('note_on' if vel else 'note_off',channel=0,note=e['pitch'],velocity=vel,time=at-lasttick));lasttick=at
  midi.save(mid);generation_onset=enc['query_clock_seconds']+t['native_pairs'][0]['on']['time'];row=dict(name=c['name'],base_sampling_seed=t['base_sampling_seed'],actual_sampling_seed=t['actual_sampling_seed'],prefix_pitches=[n['pitch'] for n in c['prefix']],generated_notes=len(t['notes']),generation_starts_seconds=generation_onset,seconds=len(audio)/22050,mp3_path=str(mp3.relative_to(ROOT)),mp3_sha256=sha(mp3),midi_path=str(mid.relative_to(ROOT)),midi_sha256=sha(mid),peak=float(np.abs(audio).max()),flags=t['flags']);results.append(row);encoded=base64.b64encode(mp3.read_bytes()).decode();cards.append(f"<section><h2>{html.escape(c['name'])} · 采样序列 {t['base_sampling_seed']}</h2><p>输入音高：{row['prefix_pitches']}；之后24个音原样生成。生成从约{generation_onset:.2f}秒开始。</p><audio controls preload='none' src='data:audio/mpeg;base64,{encoded}'></audio></section>")
 page=out/'listen.html';page.write_text("<!doctype html><meta charset='utf-8'><title>Notochord研究试听</title><style>body{font:18px system-ui;max-width:850px;margin:40px auto;padding:16px}section{margin:30px 0}audio{width:100%}</style><h1>Notochord：原始研究试听</h1><p>同一个预训练模型，两组固定输入，各保留两条采样结果。不是已验收版本。没有挑选或改写音符，也没有安装Studio。</p><p>前3或4个音是输入，随后24个音为原始模型生成。钢琴播放，统一音量缩放，无伴奏、混响或节奏修饰。</p>"+''.join(cards))
 report=dict(complete=True,scope='Posthoc task-fixture illustration: same3 andstep4, BOTHsamplingstreams. Not blind listener evaluation or musicality acceptance; no reroll/model selection.',soundfont_sha256=sha(font),sample_rate=22050,one_global_gain=gain,reverb=False,chorus=False,audio_schedule='Native absolute seconds rounded only to audio frames; no24tick rhythmic quantization.',midi_resolution=9600,midi_event_order_preserved=True,model_events_modified=False,results=results,page=str(page.relative_to(ROOT)),optimizer_updates=0,installed=False,music_quality_verified=False);(ROOT/'training/reports/notochord-v282-listening.json').write_text(json.dumps(report,indent=2)+'\n');print('RENDERED',4,'auditions',page)
if __name__=='__main__':main()
