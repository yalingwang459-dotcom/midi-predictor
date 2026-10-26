#!/usr/bin/env python3
"""Source-backed audit; never infer phrase labels or rewrite musical events."""
import argparse,collections,hashlib,json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from training.train import load_data
from training.interval_note_model import unpack
from training.cross_style_data import digest,midi_material,make_rows,pop_index
from training.single_note_training import monophonic_segments
from training.midi_data import read_midi


def distribution(values):
 values=sorted(values)
 return dict(count=len(values),minimum=min(values) if values else None,median=statistics.median(values) if values else None,p90=values[round(.9*(len(values)-1))] if values else None,maximum=max(values) if values else None)


def row_audit(rows):
 groups=collections.defaultdict(list)
 for row in rows:groups[row['domain']].append(row)
 result={}
 for domain,rs in sorted(groups.items()):
  counts=collections.Counter();lengths=[];spans=[];runs=[];gaps=[];contexts=set();source_links=set();timing_steps=collections.Counter()
  for r in rs:
   notes,target=unpack(r);lengths.append(len(notes));spans.append((notes[-1][0]+notes[-1][3]-notes[0][0])/24);gaps.append(target[0]-notes[-1][0]-notes[-1][3]);counts['target_repeats_last']+=target[2]==notes[-1][2];counts['contexts_one_note']+=len(notes)==1
   counts['has_human_phrase_target']+=any(k in r for k in ('phrase_distance','cadence_targets','phrase_end'))
   if len(r['source_context_onsets'])!=len(notes) or len(r['observed_timing'])!=len(notes):counts['invalid_context_alignment']+=1
   all_notes=notes+[target]
   counts['quantized_overlap_rows']+=any(b[0]<a[0]+a[3] for a,b in zip(all_notes,all_notes[1:]))
   counts['invalid_source_target_order']+=r['source_target_start']<=r['source_context_onsets'][-1]
   contexts.add((r['song_id'],tuple(map(tuple,notes)),tuple(map(tuple,r['observed_timing']))));source_links.add((r['song_id'],r['source_target_start'],target[2]))
   run=1
   for a,b in zip(reversed(notes[:-1]),reversed(notes[1:])):
    if a[2]!=b[2] or a[0]+a[3]!=b[0]:break
    run+=1
   runs.append(run)
   for i in range(1,len(notes)):
    mid,phase=r['observed_timing'][i];previous_mid,previous_phase=r['observed_timing'][i-1]
    if mid!=previous_mid:timing_steps['meter_change']+=1;continue
    if not 1<=mid<=64:timing_steps['unknown_meter']+=1;continue
    n=(mid-1)//4+1;d=(2,4,8,16)[(mid-1)%4];bar=n*96//d;delta=(phase-previous_phase-(notes[i][0]-notes[i-1][0]))%bar;error=min(delta,bar-delta);timing_steps[str(error)]+=1
  result[domain]=dict(rows=len(rs),counts=dict(counts),context_notes=distribution(lengths),context_span_quarters=distribution(spans),target_gap_ticks=distribution(gaps),observed_touching_same_pitch_run=distribution(runs),unique_feature_contexts=len(contexts),unique_source_targets=len(source_links),phase_delta_error_ticks=dict(timing_steps))
 return result


def inspect_pop(work,saved_rows,index):
 path=Path(work['source'])
 if digest(path)!=work['source_sha256']:raise ValueError('Source hash mismatch: '+work['song_id'])
 notes,timing,bounds=midi_material(path);uncapped,dropped=make_rows(notes,timing,bounds,work['song_id'],maximum=None,reject_quantized_overlap=False);capped,_=make_rows(notes,timing,bounds,work['song_id'],reject_quantized_overlap=False);song=read_midi(path)
 def signature(r):return (r['source_target_start'],tuple(r['tokens']),tuple(map(tuple,r['observed_timing'])))
 if sorted(map(signature,capped))!=sorted(map(signature,saved_rows)):raise ValueError('Source replay mismatch: '+work['song_id'])
 segments=list(monophonic_segments(notes,bounds));paired=[(a,b) for a,b in zip(notes,notes[1:]) if a['pitch']==b['pitch']];touching=[(a,b) for a,b in paired if abs(a['start_beat']+a['duration_beats']-b['start_beat'])<1e-6]
 declared=index.get(work['song_id'].split(':')[1],{});meters=[dict(at_quarter=t,numerator=n,denominator=d) for t,(n,d) in song['meters']]
 # These are two separate declarations, not an inferred corrected time signature.
 metadata={k:declared.get(k) for k in ('num_beats_per_measure','num_quavers_per_beat')}
 return dict(song_id=work['song_id'],source_sha256=work['source_sha256'],source_notes=len(notes),capped_rows=len(capped),uncapped_rows=len(uncapped),selected_target_fraction=len(capped)/len(uncapped) if uncapped else None,source_replay_exact=True,dropped=dropped,segment_note_lengths=distribution([len(s) for s in segments]),segments=len(segments),consecutive_equal_pitch_pairs=len(paired),touching_equal_pitch_pairs=len(touching),midi_time_signatures=meters,index_meter_fields=metadata,one_quarter_header=any(n==1 and d==4 for _,(n,d) in song['meters']))


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=Path('training/data/expanded-repertoire-personal-v16'));parser.add_argument('--output',type=Path,default=Path('training/reports/melody-data-audit-v29.json'));a=parser.parse_args()
 manifest,rows,hash_=load_data(a.data);by_song=collections.defaultdict(list)
 for r in rows['train']:by_song[r['song_id']].append(r)
 pop=[w for w in manifest['works'] if w['split']=='train' and w['domain']=='pop_song'];index_path=Path(pop[0]['source']).parents[1]/'index.xlsx';index={str(r['song_id']).zfill(3):r for r in pop_index(index_path)}
 source=[]
 for w in pop:
  source.append(inspect_pop(w,by_song[w['song_id']],index))
  if len(source)%20==0:print('verified TRAIN pop works',len(source),flush=True)
 total_uncapped=sum(w['uncapped_rows'] for w in source);total_capped=sum(w['capped_rows'] for w in source)
 report=dict(data_hash=hash_,files=manifest['files'],split_audit={s:row_audit(rs) for s,rs in rows.items()},train_pop_source_audit=source,train_pop_summary=dict(works=len(source),capped_targets=total_capped,uncapped_targets=total_uncapped,selected_fraction=total_capped/total_uncapped,source_replay_exact=all(w['source_replay_exact'] for w in source),one_quarter_header_works=[w['song_id'] for w in source if w['one_quarter_header']]),findings=dict(pop_role='Explicit MELODY track; no highest-pitch extraction',score_ties='score_material calls stripTies; Mozart extractor excludes entire measures containing ties instead of splitting ties into repeated notes',phrase_labels='No human phrase labels retained in current cross-style rows. Navigation/tempo/meter/rest>2q resets are structural boundaries, not verified musical phrases.',source_timing='POP MIDI meter headers and workbook fields are separate declarations; 1/4 headers require alignment review. No header replacement or fabricated downbeats.',coverage='128 evenly spaced targets per work do not remove earlier observed notes from each context, but omit supervision at many intervening positions.',causality='This audit identifies representation/coverage limitations, not proof that any one issue caused model collapse.'),changed_data=False,retrained=False,installed_in_desktop=False,music_quality_verified=False,commercially_cleared=False)
 a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report['train_pop_summary'],indent=2));print(json.dumps(report['split_audit']['train'],indent=2))
if __name__=='__main__':main()
