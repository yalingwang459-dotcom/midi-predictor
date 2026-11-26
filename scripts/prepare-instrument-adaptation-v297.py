"""Finite personal-research TRAIN admission, distinct from independent-test clearance."""
import gzip,hashlib,json
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 rp=ROOT/'training/research-archives/rolla-v295/segmented-candidates.json.gz';rr=ROOT/'training/research-archives/rieding-v293/candidate-events.json.gz';rolla=json.loads(gzip.decompress(rp.read_bytes()));rieding=json.loads(gzip.decompress(rr.read_bytes()));evidence=[ROOT/'training/reports/rolla-v295-verification.json',ROOT/'training/reports/rieding-v293-verification.json',ROOT/'training/reports/instrument-lineage-v296-verification.json'];assert all(json.loads(p.read_text())['complete'] for p in evidence)
 protected=set(json.loads((ROOT/'training/reports/studio-midi-task-v196.json').read_text())['protected_groups']);over=json.loads((ROOT/'training/reports/instrument-lineage-v296.json').read_text());group='RollaA:Torinesi:complete-all-editions';hits=[h for h in over['hits'] if any(w['group']==group for w in h['candidate_windows'])];assert hits and not any(h['historical_group'] in protected for h in hits)
 # This is TRAIN-only admission, not reversal of v296 independent-test quarantine.
 protocol=dict(date='2026-11-26',train_group=group,development_group='RiedingO:Op35:all-movements-editions',admission='Personal-research TRAIN only for original PD-declared Torinesi source sequences; no independent-test claim. Common16note overlap with old TRAIN Haydn patterns recorded, not proof of work identity. Complete6Duetticollection remains outside this experiment. Rieding remains wholly excluded from training.',historical_scope='v296partial known-container audit only; protected missing-schema/alias and Lakh exposure unresolved. No broad rights or final-holdout clearance. Named admitted group differs from protected groups.',instrument='Normalize BOTH new TRAIN and development source events to GMpiano1 at80BPM to match oldvocal features. Original viola/violin pitches,ticks,velocities/attribution preserved in source archives; no pitch/rhythm correction or transposition.',context='At least3observed source notes, up to16context notes plus onegold target. Histories stop at source segment boundary; no concatenation across chords/exclusions. Exact source tick deltas converted to seconds; event target boundary explicit.',sources=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in [rp,rr]+evidence],protected_groups=sorted(protected),training_admitted_personal_only=True,production_admitted=False,models_loaded=False,optimizer_updates=0)
 (ROOT/'training/reports/instrument-adaptation-v297-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');rows=[]
 for domain,data in [('train_Torinesi',[s for s in rolla if s['group']==group]),('development_Rieding',rieding)]:
  for si,s in enumerate(data):
   perf=s.get('source_performance');ns=perf['notes'] if perf else s['notes'];tpb=perf['ticks_per_quarter'] if perf else s['ticks_per_quarter']
   for i in range(2,len(ns)-1):
    selected=ns[max(0,i-15):i+2];origin=selected[0]['onset_tick'];clock=F(0);events=[]
    for n in selected:
     start=F(n['onset_tick']-origin,tpb)*F(3,4);end=F(n['onset_tick']+n['duration_tick']-origin,tpb)*F(3,4);assert start>=clock;events.extend([dict(inst=1,pitch=n['pitch'],vel=n['velocity'],time=float(start-clock)),dict(inst=1,pitch=n['pitch'],vel=0,time=float(end-start))]);clock=end
    run=1
    for j in range(i-1,-1,-1):
     if ns[j]['pitch']!=ns[i]['pitch']:break
     run+=1
    kind=('repeat_continue' if ns[i+1]['pitch']==ns[i]['pitch'] else 'repeat_exit') if run>=3 else 'background';rows.append(dict(row=len(rows),domain=domain,group=s['group'],source_segment=s.get('segment',s.get('movement')),source_context_end=i,source_target_index=i+1,kind=kind,preceding_same_run=run,events=events,target_event_index=len(events)-2,target_pitch=ns[i+1]['pitch']))
 assert sum(r['domain']=='train_Torinesi' for r in rows)==4541 and sum(r['domain']=='development_Rieding' for r in rows)==527
 assert {r['group'] for r in rows if r['domain']=='train_Torinesi'}.isdisjoint({r['group'] for r in rows if r['domain']=='development_Rieding'})
 folder=ROOT/'training/research-archives/instrument-adaptation-v297';folder.mkdir(exist_ok=True);cp=folder/'source-rows.json.gz';cp.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));out=dict(complete=True,rows_sha256=sha(cp),rows=len(rows),counts={domain:{kind:sum(r['domain']==domain and r['kind']==kind for r in rows) for kind in ('background','repeat_continue','repeat_exit')} for domain in ('train_Torinesi','development_Rieding')},training_admitted_personal_only=True,independent_final_holdout=False,models_loaded=False,optimizer_updates=0,installed=False)
 (ROOT/'training/reports/instrument-adaptation-v297-data.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
