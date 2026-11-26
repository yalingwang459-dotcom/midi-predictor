"""Independent all-row source identity, label and causal boundary checks."""
import gzip,hashlib,json
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1];p=ROOT/'training/research-archives/instrument-adaptation-v297/source-rows.json.gz';report=json.loads((ROOT/'training/reports/instrument-adaptation-v297-data.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==report['rows_sha256'];rows=json.loads(gzip.decompress(p.read_bytes()));rolla=json.loads(gzip.decompress((ROOT/'training/research-archives/rolla-v295/segmented-candidates.json.gz').read_bytes()));rieding=json.loads(gzip.decompress((ROOT/'training/research-archives/rieding-v293/candidate-events.json.gz').read_bytes()));a={s['segment']:s for s in rolla};b={s['movement']:s for s in rieding};seen=set()
for r in rows:
 key=r['domain'],r['source_segment'],r['source_target_index'];assert key not in seen;seen.add(key);s=a[r['source_segment']] if r['domain']=='train_Torinesi' else b[r['source_segment']];assert s['group']==r['group'];perf=s.get('source_performance');notes=perf['notes'] if perf else s['notes'];tpb=perf['ticks_per_quarter'] if perf else s['ticks_per_quarter'];i=r['source_context_end'];assert r['source_target_index']==i+1;ns=notes[max(0,i-15):i+2];assert r['target_event_index']==2*(len(ns)-1);ev=r['events'];assert len(ev)==2*len(ns);origin=ns[0]['onset_tick'];at=F(0)
 for n,on,off in zip(ns,ev[::2],ev[1::2]):
  at+=F(str(on['time']));assert abs(at-F(n['onset_tick']-origin,tpb)*F(3,4))<F(1,10**9);assert on['pitch']==off['pitch']==n['pitch'] and on['inst']==off['inst']==1 and on['vel']==n['velocity'] and off['vel']==0;at+=F(str(off['time']));assert abs(at-F(n['onset_tick']+n['duration_tick']-origin,tpb)*F(3,4))<F(1,10**9)
 assert ev[r['target_event_index']]['pitch']==r['target_pitch']==notes[i+1]['pitch'];assert ev[r['target_event_index']-1]['vel']==0;run=1
 for j in range(i-1,-1,-1):
  if notes[j]['pitch']!=notes[i]['pitch']:break
  run+=1
 kind=('repeat_continue' if notes[i+1]['pitch']==notes[i]['pitch'] else 'repeat_exit') if run>=3 else 'background';assert kind==r['kind'] and run==r['preceding_same_run']
assert len(rows)==5068 and sum(r['domain']=='train_Torinesi' for r in rows)==4541
out=dict(complete=True,source_rows_verified=5068,all_native_clocks_source_notes_and_labels_verified=True,causal_target_boundary_verified=True,groups_disjoint=True,scope='Research TRAIN admission only, not independent final/pretraining clearance.',models_loaded=False,optimizer_updates=0)
(ROOT/'training/reports/instrument-adaptation-v297-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
