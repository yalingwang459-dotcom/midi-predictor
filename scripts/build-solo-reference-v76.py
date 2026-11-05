#!/usr/bin/env python3
"""Compile original Sarabande expression, audit repeats/ties, render flute reference."""
import sys,json,hashlib,subprocess,shutil,wave,base64,html
from fractions import Fraction
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import lilypond,numpy as np
from training.score_reference import read_monophonic_midi,relative_segment
from training.listening_audio import render_notes,RATE
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def music_block(source):
 start=source.index('sarabande =');opening=source.index('{',start);depth=0
 for i in range(opening,len(source)):
  if source[i]=='{':depth+=1
  elif source[i]=='}':
   depth-=1
   if depth==0:return source[opening:i+1]
 raise ValueError('Unclosed source music')
def wrapper(body,with_pdf=True):
 title='''\\version "2.24.3"
\\header { title = "Sarabande" subtitle = "Partita in A minor for Solo Flute, BWV 1013" composer = "J. S. Bach" copyright = "Public Domain edition: J. Shapiro / Mutopia" tagline = ##f }
sarabande = '''+body+'\n'
 layout='\\score { \\new Staff \\with { midiInstrument = "flute" } \\sarabande \\layout {} }\n' if with_pdf else ''
 return title+layout+'\\score { \\unfoldRepeats { \\new Staff \\with { midiInstrument = "flute" } \\sarabande } \\midi { \\tempo 4 = 60 } }\n'
def main():
 out=ROOT/'training/runs/solo-reference-v76-final';out.mkdir(exist_ok=False);source=ROOT/'training/reference-scores/solo-flute/bach-bwv1013.ly';meta=json.loads(source.with_name('bach-bwv1013-reference.json').read_text());assert sha(source)==meta['provenance']['sha256'];body=music_block(source.read_text());ly=out/'sarabande.ly';ly.write_text(wrapper(body));compiler=lilypond.executable();version=subprocess.check_output([str(compiler),'--version'],text=True).splitlines()[0]
 with (out/'compile.log').open('w') as log:subprocess.run([str(compiler),'-o',str(out/'sarabande'),str(ly)],stdout=log,stderr=subprocess.STDOUT,check=True)
 midi=out/'sarabande.midi';data=read_monophonic_midi(midi);tpq=data['ticks_per_quarter'];notes=data['notes'];assert data['last_note_end_tick']==276*tpq;assert all(v['program']==73 for v in data['programs']);assert {v['microseconds_per_quarter'] for v in data['tempos']}=={1000000};assert data['meters']==[dict(tick=0,numerator=3,denominator=4)];assert data['keys']==[dict(tick=0,key='Am')]
 first=relative_segment(notes,0,48*tpq);first_repeat=relative_segment(notes,48*tpq,96*tpq);second=relative_segment(notes,96*tpq,186*tpq);second_repeat=relative_segment(notes,186*tpq,276*tpq);assert first==first_repeat and second==second_repeat
 # All four notated ties, each checked in both unfolded repeat passes.
 ties=[]
 for onset,pitch,duration in ((27,67,Fraction(5,4)),(75,67,Fraction(5,4)),(33,69,Fraction(3,2)),(81,69,Fraction(3,2)),(165,64,Fraction(3,2)),(255,64,Fraction(3,2)),(171,66,Fraction(3,2)),(261,66,Fraction(3,2))):
  event=next(n for n in notes if n['onset_tick']==onset*tpq and n['pitch']==pitch);assert Fraction(event['duration_tick'],tpq)==duration;ties.append(dict(onset_quarter=onset,pitch=pitch,duration_quarter=str(duration)))
 # Probe compiler ornament support, never use stripped expression as the reference.
 probe=out/'ornament-support-probe.ly';probe.write_text(wrapper(body.replace('\\prall',''),False))
 with (out/'ornament-probe.log').open('w') as log:subprocess.run([str(compiler),'-o',str(out/'ornament-support-probe'),str(probe)],stdout=log,stderr=subprocess.STDOUT,check=True)
 probe_data=read_monophonic_midi(out/'ornament-support-probe.midi');ornaments_audible=data['notes']!=probe_data['notes'];assert not ornaments_audible
 render_events=[]
 for a,p,d,v in first:
  start=Fraction(a*24,tpq);duration=Fraction(d*24,tpq);assert start.denominator==duration.denominator==1;render_events.append((int(start),0,p,int(duration),v))
 pcm=render_notes(render_events,ROOT/'public/soundfonts/GeneralUser-GS.sf2',bpm=60,program=73);gain=.88/float(abs(pcm).max());wav=out/'first-section.wav'
 with wave.open(str(wav),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(RATE);w.writeframes((pcm*gain*32767).astype('<i2').tobytes())
 dest=ROOT/'training/reference-scores/solo-flute';pdf=dest/'bwv1013-sarabande.pdf';fullmidi=dest/'bwv1013-sarabande-unfolded.midi';generated=dest/'bwv1013-sarabande-render.ly';shutil.copyfile(out/'sarabande.pdf',pdf);shutil.copyfile(midi,fullmidi);shutil.copyfile(ly,generated);preview=ROOT/'training/review/bwv1013-sarabande-reference.mp3';subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(wav),'-codec:a','libmp3lame','-b:a','64k','-map_metadata','-1',str(preview)],check=True);raw=subprocess.check_output(['ffmpeg','-hide_banner','-loglevel','error','-i',str(preview),'-f','f32le','-ac','1','-ar',str(RATE),'-']);decoded=np.frombuffer(raw,dtype='<f4');assert np.isfinite(decoded).all() and float((decoded**2).mean())>1e-9 and float(abs(decoded).max())<.99
 report=dict(status='SOURCE_REFERENCE_ONLY_LISTENER_APPROVAL_PENDING',compiler=version,source_sha256=sha(source),original_music_expression_unchanged=music_block(source.read_text())==music_block(ly.read_text()),notated_key='A minor',notated_meter='3/4',notated_instrument='Solo flute',render_program=73,demonstration_bpm=60,tempo_is_editorial_not_source_marking=True,ticks_per_quarter=tpq,note_events=len(notes),full_unfolded_duration_quarters=276,repeat_checks=dict(first_section_quarters=48,second_section_quarters=90,both_sections_repeat_exactly=True),tie_checks=ties,source_prall_symbols=body.count('\\prall'),ornament_support_probe_notes_equal=True,ornaments_realized_in_midi=False,fermata_held_beyond_notation=False,preview=dict(written_bars=16,repeat_passes=1,notes=len(first),seconds=len(decoded)/RATE,peak=float(abs(decoded).max()),label='First written section once; not full performance, no human expressive timing or ornament realization.'),files={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in (pdf,fullmidi,generated,preview)},training_updates=0,listener_music_quality_approved=False,scope='Official notation compilation preserves source expression, ties and unfolded repeats. MIDI does not realize prall embellishments or expressive fermata; retained in PDF, disclosed rather than invented. Entire BWV1013reserved from training. No model output, no learned improvement, no Studio update.')
 report.update(all_four_notated_ties_verified_in_both_repeat_passes=True,midi_positive_rest_gaps=sum(b['onset_tick']>a['onset_tick']+a['duration_tick'] for a,b in zip(notes,notes[1:])),note='Sarabande has no written rests; separate parser fixtures verify rest preservation.')
 (ROOT/'training/reports/solo-reference-v76-audit.json').write_text(json.dumps(report,indent=2)+'\n');(dest/'bwv1013-sarabande-midi-events.json').write_text(json.dumps(data,indent=2)+'\n');page='<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>无伴奏古典器乐参照</title><style>body{font:18px system-ui;max-width:800px;margin:35px auto;padding:20px}p{line-height:1.7}audio{width:100%}</style><h1>巴赫 BWV 1013 · 萨拉班德</h1><p>这次只有真实谱例参照，没有AI续写。原本为无伴奏长笛所作，采用长笛音色。试听是开头16小节的一遍，结束在谱面的第一处反复界线；整谱MIDI保留两段各自的反复。</p><p>示范速度♩=60由本次回放指定，原谱没有标速度。这是合成直放，不是原曲录音：连音按谱合并，装饰音符号保留在PDF，但编译MIDI未演奏出回音装饰，也未作延长记号的自由延长。没有人工改音高、拉长时值或伪称模型学会。</p><audio controls preload="none" src="data:audio/mpeg;base64,'+base64.b64encode(preview.read_bytes()).decode()+'"></audio><p>乐谱版本声明公共领域；编辑J.Shapiro，Mutopia来源。整部作品仅作参照，不进入训练集。谱源与转换检查通过，不等于你已认可音乐性。Studio保持不变。</p></html>';(ROOT/'training/review/bwv1013-sarabande-reference.html').write_text(page);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
