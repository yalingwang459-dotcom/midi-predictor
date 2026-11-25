"""Fixed pilot source to actual Studio request parity and finite overlap screen."""
import json,gzip,sys,hashlib
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tokens(notes):
 return tuple((b['pitch']-a['pitch'],str(Q(str(a['duration_beats']))),str(Q(str(b['start_beat']))-Q(str(a['start_beat'])))) for a,b in zip(notes,notes[1:]))
def convert(rows):
 meter=rows[0]['meter'];bar=Q(meter[0]*4,meter[1]);first=rows[0]['measure_index'];notes=[]
 for r in rows:
  assert r['meter']==meter
  notes.append(dict(pitch=r['pitch'],start_beat=float((r['measure_index']-first)*bar+Q(r['onset'])),duration_beats=float(Q(r['duration'])),velocity=80))
 for a,b in zip(notes,notes[1:]):assert abs(a['start_beat']+a['duration_beats']-b['start_beat'])<1e-8,'Unexpected gap in contiguous ordinary segment'
 return notes

def main():
 rp=ROOT/'training/reports/studio-source-runtime-v265.json';assert not rp.exists(),'Frozen result'
 src=ROOT/'training/research-archives/studio-crossbar-v264/events.json.gz';data=json.loads(gzip.decompress(src.read_bytes()));prior=ROOT/'training/reports/studio-lieder-v263.json';parent=json.loads(prior.read_text());protected=set(json.loads((ROOT/'training/reports/studio-midi-task-v196.json').read_text())['protected_groups'])
 protocol=dict(source_sha256=sha(src),pilot_metadata_sha256=sha(prior),minimum_notes=17,overlap_screen='Exact relative interval/current duration/onset delta 16-note windows, and whole segment, against all readable historical candidates.json.gz note arrays. No approximate/transposition/rhythm-variation composer alias proof.',training_admitted=False,optimizer_updates=0)
 (ROOT/'training/reports/studio-source-runtime-v265-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
 historical=[];inputs=[];unsupported=[]
 for path in sorted((ROOT/'training/research-archives').glob('*/candidates.json.gz')):
  value=json.loads(gzip.decompress(path.read_bytes()));inputs.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
  if not isinstance(value,list):unsupported.append(dict(path=str(path.relative_to(ROOT)),reason='not list'));continue
  for i,line in enumerate(value):
   if not isinstance(line,dict) or not line.get('notes'):unsupported.append(dict(path=str(path.relative_to(ROOT)),row=i,reason='no notes'));continue
   try:t=tokens(line['notes'])
   except (KeyError,TypeError,ValueError):unsupported.append(dict(path=str(path.relative_to(ROOT)),row=i,reason='different note schema'));continue
   historical.append((str(path.relative_to(ROOT)),line.get('line',i),line.get('split'),t))
 windows={}
 for path,line,split,t in historical:
  for j in range(len(t)-14):windows.setdefault(t[j:j+15],[]).append((path,line,split,j))
 rows=[];parity=causal=target_count=0;collisions=[];within={};internal=[];short=0
 for d in data:
  meta=parent['pilot_results'][d['source']];assert meta['split']=='train_source_candidate_NOT_admitted';assert meta['collection_group'] not in protected
  for si,segment in enumerate(d['segments']):
   if len(segment)<17:short+=1;continue
   notes=convert(segment);meter=segment[0]['meter'];history=midi_note_history(notes,meter)
   for i,r in enumerate(segment):
    bar=Q(meter[0]*4,meter[1]);assert abs(float(Q(history[i]['bar_position_quarters']))-float(Q(r['onset'])%bar))<1e-8
    if i:
     t=Q(str(notes[i]['start_beat']))-Q(str(notes[i-1]['start_beat']));assert t>0;assert abs(float(t)-float(Q(segment[i-1]['duration'])))<1e-8;target_count+=1
    # Both supported context sizes, each prefix independently prepared at runtime.
    for length in (16,32):
     suffix,origin=runtime_window_notes(notes,i,length,meter)
     payload=dict(project=dict(version=1,tempo=80,numerator=meter[0],denominator=meter[1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=suffix)]),selected_track_id='lead')
     assert prepare_history(payload)[3]==midi_note_history(suffix,meter);parity+=1
     mutated=notes[:i+1]+[dict(pitch=1,start_beat=999999,duration_beats=99,velocity=1)]
     assert runtime_window_notes(mutated,i,length,meter)==(suffix,origin);causal+=1
   ident=f"{d['source']}:{si}";t=tokens(notes)
   for j in range(len(t)-14):
    key=t[j:j+15]
    for hit in windows.get(key,[]):collisions.append(dict(candidate=ident,offset=j,historical=hit))
    if key in within and within[key][0]!=d['source']:internal.append(dict(candidate=ident,offset=j,other=within[key]))
    within.setdefault(key,(d['source'],si,j))
   rows.append(dict(source=d['source'],segment=si,collection_group=meta['collection_group'],meter=meter,notes=notes,source_rows=segment))
 dest=ROOT/'training/research-archives/studio-source-runtime-v265';dest.mkdir(exist_ok=True);out=dest/'candidate-segments.json.gz';out.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
 result=dict(protocol=protocol,segments=len(rows),short_segments_excluded=short,targets=target_count,runtime_parity_checks=parity,future_mutation_checks=causal,candidate_sha256=sha(out),historical_files=inputs,historical_note_lines=len(historical),unsupported_historical_rows=unsupported,historical_16note_collisions=collisions,cross_score_16note_collisions=internal,canonical_identity_scope='v263 composer exclusion and whole collection grouping retained. Exact group disjointness only; edition aliases/arrangements/unindexed source families NOT exhaustively checked.',models_loaded=False,optimizer_updates=0,training_admitted=False,installed=False,music_quality_verified=False)
 rp.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print(json.dumps({k:result[k] for k in ('segments','targets','runtime_parity_checks','future_mutation_checks','historical_note_lines')},indent=2));print('collision windows',len(collisions),len(internal),'unsupported rows',len(unsupported))
if __name__=='__main__':main()
