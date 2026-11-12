#!/usr/bin/env python3
"""Exploratory fixed F5auditions, both seeds, first32predictions; no note edits."""
import ctypes as C,ctypes.util,hashlib,json,subprocess,sys,wave
from pathlib import Path
import numpy as np
from fractions import Fraction
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mido

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 file=ROOT/'training/reports/context-suffix-v140-training.json';r=json.loads(file.read_text());assert r['complete'];assert json.loads((ROOT/'training/reports/context-suffix-v140-verification.json').read_text())['all_checks_passed']
 out=ROOT/'training/research-archives/context-suffix-v140/audition';out.mkdir(exist_ok=False);font=ROOT/'public/soundfonts/GeneralUser-GS.sf2';lib=C.CDLL(ctypes.util.find_library('fluidsynth'));ptr=C.c_void_p;I=C.c_int;S=C.c_char_p
 for name,args,restype in [('new_fluid_settings',[],ptr),('fluid_settings_setnum',[ptr,S,C.c_double],I),('fluid_settings_setint',[ptr,S,I],I),('new_fluid_synth',[ptr],ptr),('fluid_synth_sfload',[ptr,S,I],I),('fluid_synth_program_change',[ptr,I,I],I),('fluid_synth_noteon',[ptr,I,I,I],I),('fluid_synth_noteoff',[ptr,I,I],I),('fluid_synth_write_float',[ptr,I,ptr,I,I,ptr,I,I],I),('delete_fluid_synth',[ptr],None),('delete_fluid_settings',[ptr],None)]:
  f=getattr(lib,name);f.argtypes=args;f.restype=restype
 manifests=[];sr=44100
 for arm in r['results']:
  seed=arm['seed'];point=arm['curve'][-1];assert sha((ROOT/point['weight_path']).read_bytes())==point['weight_sha256'];case=next(c for c in point['cold_cases96'] if c['start_pitch']==77)
  notes=[dict(role='note',pitch=77,written_duration_quarters='1/2',wait_quarters='0')]+case['events'][:32];assert len(notes)==33 and all(e['role']=='note' for e in notes)
  settings=lib.new_fluid_settings();lib.fluid_settings_setnum(settings,b'synth.sample-rate',sr);lib.fluid_settings_setnum(settings,b'synth.gain',2.8);lib.fluid_settings_setint(settings,b'synth.reverb.active',0);lib.fluid_settings_setint(settings,b'synth.chorus.active',0);synth=lib.new_fluid_synth(settings)
  assert lib.fluid_synth_sfload(synth,str(font).encode(),1)>=0;assert lib.fluid_synth_program_change(synth,0,0)==0;chunks=[]
  def render(seconds):
   count=round(seconds*sr)
   if count:
    left=np.zeros(count,np.float32);right=np.zeros(count,np.float32);assert lib.fluid_synth_write_float(synth,count,left.ctypes.data,0,1,right.ctypes.data,0,1)==0;chunks.append(np.stack([left,right],1))
  midi=mido.MidiFile(ticks_per_beat=480);track=mido.MidiTrack();midi.tracks.append(track);track.append(mido.MetaMessage('set_tempo',tempo=mido.bpm2tempo(80),time=0));track.append(mido.Message('program_change',program=0,time=0))
  try:
   for e in notes:
    gap=float(Fraction(e['wait_quarters']));duration=float(Fraction(e['written_duration_quarters']));render(gap*.75);lib.fluid_synth_noteon(synth,0,e['pitch'],80);render(duration*.75);lib.fluid_synth_noteoff(synth,0,e['pitch']);track.append(mido.Message('note_on',note=e['pitch'],velocity=80,time=round(gap*480)));track.append(mido.Message('note_off',note=e['pitch'],velocity=0,time=round(duration*480)))
   render(1.)
  finally:lib.delete_fluid_synth(synth);lib.delete_fluid_settings(settings)
  audio=np.concatenate(chunks);assert np.isfinite(audio).all();peak=float(np.abs(audio).max());rms=float(np.sqrt(np.mean(audio.astype(np.float64)**2)));assert 0<rms and peak<.98
  wav=out/f'F5-seed{seed}.wav';mp3=out/f'F5-seed{seed}.mp3';mid=out/f'F5-seed{seed}.mid';midi.save(mid)
  with wave.open(str(wav),'wb') as f:f.setnchannels(2);f.setsampwidth(2);f.setframerate(sr);f.writeframes(np.round(audio*32767).astype('<i2').tobytes())
  subprocess.run(['ffmpeg','-v','error','-y','-i',str(wav),'-ac','1','-codec:a','libmp3lame','-b:a','64k',str(mp3)],check=True)
  subprocess.run(['ffmpeg','-v','error','-i',str(mp3),'-f','null','-'],check=True)
  manifests.append(dict(seed=seed,start_pitch=77,predicted_attacks=32,includes_initial_user_note=True,notes=notes,weight_sha256=point['weight_sha256'],wav_path=str(wav.relative_to(ROOT)),mp3_path=str(mp3.relative_to(ROOT)),midi_path=str(mid.relative_to(ROOT)),mp3_bytes=mp3.stat().st_size,mp3_sha256=sha(mp3.read_bytes()),wav_peak=peak,wav_rms=rms,seconds=len(audio)/sr));print('RENDERED',seed,mp3.stat().st_size,peak,rms,flush=True)
 (ROOT/'training/reports/context-suffix-v140-audition.json').write_text(json.dumps(dict(scope='Exploratory known F5synthetic diagnostic, BOTHseeds, fixed first32predictions plus initial note. Not fresh blind-work evaluation or installed candidate. Raw pitches/roles/durations/waits unchanged; constant80BPM,velocity80,GMpiano0,sameGeneralUserfont/gain. Reverb/chorus off, no humanization, accompaniment or model selection. Model does not predict velocity. No claim of musicality; full-context failures remain.',font_sha256=sha(font.read_bytes()),synth_gain=2.8,gain_policy='Same fixed playback gain both seeds, no per-clip normalization; first quiet render retained separately.',training_report_sha256=sha(file.read_bytes()),results=manifests,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
