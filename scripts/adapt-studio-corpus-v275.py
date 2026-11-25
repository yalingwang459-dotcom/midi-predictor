"""Frozen v274 corpus runtime/label/content-overlap checks, no model training."""
import importlib.util,json,gzip,sys,hashlib,tarfile
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def module(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
v265=module('v265','scripts/check-studio-source-runtime-v265.py');v266=module('v266','scripts/check-studio-labels-v266.py')
from training.midi_observation import midi_note_history,runtime_window_notes
from training.research_note_backend import prepare_history
from training.studio_task_learning import prepare_line

def main():
 rp=ROOT/'training/reports/studio-expanded-v275.json';assert not rp.exists(),'Frozen result'
 folder=ROOT/'training/research-archives/studio-corpus-v274';r=json.loads((ROOT/'training/reports/studio-corpus-v274.json').read_text());ep=folder/'events.json.gz';assert v265.sha(ep)==r['events_sha256'];data=json.loads(gzip.decompress(ep.read_bytes()));vocab=json.loads((ROOT/'training/reports/studio-pitch-meter-v261-protocol.json').read_text())['vocab'];rows=[];coverage=Counter();support={};parity=0;targets_n=0;missing=Counter()
 proofpath=ROOT/'training/reports/studio-corpus-v274-verification.json';proof=json.loads(proofpath.read_text());assert proof['complete'] and proof['candidate_only_no_reserved_bodies'] and proof['no_source_fetch_failures']
 pp=ROOT/'training/reports/studio-expanded-v275-protocol.json';protocol=dict(source_sha256=v265.sha(ep),source_verification_sha256=v265.sha(proofpath),minimum_notes=17,quarantine_rule='Whole new collection groups quarantined if any target timing label missing from existingv261vocab, any exact16note interval/duration/delta overlap with indexed historical candidate content, or any16note window shared by different NEWcollection groups. Samecollection repeated motifs reported, not counted as independent works. No model response filtering.',training_admitted=False,optimizer_updates=0)
 pp.write_text(json.dumps(protocol,indent=2)+'\n')
 for d in data:
  spec=r['results'][d['source']]
  for si,segment in enumerate(d['segments']):
   if len(segment)<17:continue
   notes=v265.convert(segment);meter=segment[0]['meter'];targets=[]
   for i,(a,b) in enumerate(zip(segment,segment[1:])):
    bar=Q(meter[0]*4,meter[1]);delta=(b['measure_index']-a['measure_index'])*bar+Q(b['onset'])-Q(a['onset']);assert delta==Q(a['duration']);targets.append(dict(pitch=b['pitch'],pitch_interval=b['pitch']-a['pitch'],role='note_attack',duration_quarters=b['duration'],silence_quarters='0',onset_delta_quarters=str(delta)))
   history=midi_note_history(notes,meter);batch=prepare_line(dict(history=history,targets=targets),vocab)['batch']
   for i,target in enumerate(targets):
    assert int(batch['labels'][i,0])==target['pitch_interval']+127
    for col,key,field in [(2,'durations','duration_quarters'),(3,'waits','silence_quarters'),(4,'deltas','onset_delta_quarters')]:
     mask=batch['onset_mask'][i] if col==4 else batch['label_mask'][i,col]
     if not bool(mask):missing[(key,target[field])]+=1
     else:
      idx=int(batch['onset_labels'][i] if col==4 else batch['labels'][i,col]);assert Q(vocab[key][idx])==Q(target[field])
   for i,event in enumerate(history):
    assert abs(float(Q(event['bar_position_quarters']))-float(Q(segment[i]['onset'])%Q(meter[0]*4,meter[1])))<1e-8
    for length in (16,32):
     ns,origin=runtime_window_notes(notes,i,length,meter);payload=dict(project=dict(version=1,tempo=80,numerator=meter[0],denominator=meter[1],tracks=[dict(id='lead',role='melody',instrument='piano',notes=ns)]),selected_track_id='lead');assert prepare_history(payload)[3]==midi_note_history(ns,meter);assert runtime_window_notes(notes[:i+1]+[dict(pitch=1,start_beat=999999,duration_beats=99,velocity=1)],i,length,meter)==(ns,origin);parity+=1
   pitches=[n['pitch'] for n in notes]
   for i in range(3,len(pitches)-1):
    if len(set(pitches[i-3:i+1]))==1:
     kind='repeat_continue' if pitches[i+1]==pitches[i] else 'repeat_exit';coverage[kind]+=1;support.setdefault(kind,set()).add(spec['collection_group'])
   rows.append(dict(source=d['source'],segment=si,group=spec['collection_group'],split='train_candidate_NOT_admitted',meter=meter,notes=notes,targets=targets,source_rows=segment));targets_n+=len(targets)
 pool={}
 for li,line in enumerate(rows):
  tokens=v266.key(line['notes'])
  for j in range(len(tokens)-14):pool.setdefault(tokens[j:j+15],[]).append((li,j))
 collisions=[];screened=0;archive_hashes={}
 for path in sorted((ROOT/'training/research-archives').glob('*/candidates.json.gz')):
  value=json.loads(gzip.decompress(path.read_bytes()));archive_hashes[str(path.relative_to(ROOT))]=v265.sha(path)
  for i,item in enumerate(value if isinstance(value,list) else [value]):
   spans=[]
   if item.get('notes'):spans=[item['notes']]
   else:
    events=item.get('raw_events',item.get('candidate',{}).get('contract',{}).get('raw_events'))
    assert isinstance(events,list),(path,i);spans=v266.raw_spans(events)
   for si,ns in enumerate(spans):
    tokens=v266.key(ns)
    for j in range(len(tokens)-14):
     screened+=1
     for hit in pool.get(tokens[j:j+15],[]):collisions.append(dict(candidate=hit,path=str(path.relative_to(ROOT)),row=i,span=si,offset=j))
 # Cross-check pilot-to-pilot exact windows, without rejecting legitimate repeated motifs silently.
 pilot_collisions=[]
 for key,hits in pool.items():
  sources={rows[li]['source'] for li,j in hits}
  if len(sources)>1:pilot_collisions.append(hits)
 quarantine=defaultdict(set)
 for hit in collisions:quarantine[rows[hit['candidate'][0]]['group']].add('exact16_historical_overlap')
 for hits in pool.values():
  groups={rows[li]['group'] for li,j in hits}
  if len(groups)>1:
   for group in groups:quarantine[group].add('exact16_cross_collection_overlap')
 for row in rows:
  checked=prepare_line(dict(history=midi_note_history(row['notes'],row['meter']),targets=row['targets']),vocab)['batch']
  if not bool(checked['label_mask'].all()) or not bool(checked['onset_mask'].all()):quarantine[row['group']].add('unsupported_timing_label')
 retained=[row for row in rows if row['group'] not in quarantine];retained_coverage=Counter()
 for row in retained:
  ps=[n['pitch'] for n in row['notes']]
  for i in range(3,len(ps)-1):
   if len(set(ps[i-3:i+1]))==1:retained_coverage['repeat_continue' if ps[i+1]==ps[i] else 'repeat_exit']+=1
 dest=ROOT/'training/research-archives/studio-expanded-v275';dest.mkdir(exist_ok=True);cp=dest/'candidate-segments.json.gz';cp.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
 retained_path=dest/'research-eligible-segments.json.gz';retained_path.write_bytes(gzip.compress(json.dumps(retained,separators=(',',':')).encode(),mtime=0))
 result=dict(protocol_sha256=v265.sha(pp),source_verification_sha256=v265.sha(proofpath),quarantined_collections={k:sorted(v) for k,v in quarantine.items()},retained_candidate_sha256=v265.sha(retained_path),retained_segments=len(retained),retained_targets=sum(len(x['targets']) for x in retained),retained_collections=len({x['group'] for x in retained}),retained_coverage=dict(retained_coverage),source_report_sha256=v265.sha(ROOT/'training/reports/studio-corpus-v274.json'),candidate_sha256=v265.sha(cp),segments=len(rows),targets=targets_n,runtime_parity_checks=parity,future_mutation_checks=parity,missing_labels=[dict(head=k[0],value=k[1],count=n) for k,n in sorted(missing.items())],coverage=dict(coverage),supporting_collections={k:sorted(v) for k,v in support.items()},historical_archive_hashes=archive_hashes,historical_windows=screened,exact_historical_collisions=collisions,cross_score_collisions=pilot_collisions,training_admitted=False,optimizer_updates=0,models_loaded=False,installed=False,music_quality_verified=False,limits='Finite exact monophonic window screen, not near-duplicate/canonical alias clearance. Runtime/label tests are not model evaluations. New accompanied vocal data not unaccompanied instrumental gold. Existing source/domain and rights restrictions remain.')
 rp.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('segments','targets','coverage','runtime_parity_checks','missing_labels','historical_windows')},indent=2));print('matches',len(collisions),len(pilot_collisions));print('RETAINED',result['retained_segments'],result['retained_targets'],result['retained_collections'],result['retained_coverage'])
if __name__=='__main__':main()
