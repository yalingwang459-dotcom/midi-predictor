#!/usr/bin/env python3
import gzip,hashlib,json,math,sys
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.source_context_candidate import candidate_contexts

def main():
 report=json.loads((ROOT/'training/reports/source-contexts-v153.json').read_text());path=ROOT/report['archive'];assert hashlib.sha256(path.read_bytes()).hexdigest()==report['archive_sha256'];items=json.loads(gzip.decompress(path.read_bytes()));inputs=targets=features=prefix_checks=0;roles={'note':0,'grace':1,'rest':2,'skip':3,'multirest':4}
 for item in items:
  c=item['candidate'];events=c['contract']['raw_events'];groups=c['contract']['groups'];rows=c['contexts'];assert len(groups)==len(rows)
  event_index=defaultdict(list)
  for e in events:
   if e['kind'] in roles:event_index[(F(e['onset_quarters']),e['kind'],F(e['duration_quarters']))].append(e)
  for index,r in enumerate(rows):
   x=r['input'];target=r['target'];group=groups[index];at=F(group['onset_quarters'])
   if x is None:assert target is None;continue
   inputs+=1;tokens=x['observed'];onsets=x['source_onsets'];timing=x['timing'];assert 1<=len(tokens)<=64;assert len(tokens)==len(onsets)==len(timing)==len(x['features']);assert F(onsets[-1])==at;assert all(F(t)<=at for t in onsets);prev=None
   for token,onset,t,f in zip(tokens,onsets,timing,x['features']):
    pitch=token['pitch'];duration=F(token['written_duration_quarters']);meter=t['meter'];bar=F(meter[0]*4,meter[1]);angle=2*math.pi*float(F(t['phase_quarters'])%bar/bar);relative=255 if pitch is None or prev is None else pitch-prev+127
    expected=[relative,roles[token['role']],math.log1p(float(duration)),math.sin(angle),math.cos(angle),meter[0]/16,meter[1]/16,math.log1p(float(bar)),0 if pitch is None else pitch/127];assert expected==f
    matches=[e for e in event_index[(F(onset),token['role'],duration)] if pitch is None or e['pitch_midi']==pitch];assert any(e['meter']==meter and e['bar_position_quarters']==t['phase_quarters'] for e in matches)
    if pitch is not None:prev=pitch
    features+=1
   if target is not None:
    targets+=1;assert r['source_link_status']=='unique_source_voice_link';n=groups[index+1];assert len(n['pitches'])==1;assert target['pitch']==n['pitches'][0];assert target['relative_pitch']==target['pitch']-tokens[-1]['pitch']+127;assert target['written_duration_quarters']==n['written_durations'][0];assert F(target['wait_quarters'])==F(n['onset_quarters'])-at-F(tokens[-1]['written_duration_quarters'])
  # Recompute inputs with all later source events physically absent.
  selected=sorted({0,len(rows)//3,2*len(rows)//3,len(rows)-1})
  for index in selected:
   at=F(groups[index]['onset_quarters']);prefix=[e for e in events if F(e['onset_quarters'])<=at];trimmed=candidate_contexts(prefix)['contexts'];assert trimmed[index]['input']==rows[index]['input'];prefix_checks+=1
 assert inputs==report['counts']['input_candidates'] and targets==report['counts']['target_candidates']
 out=dict(source_contexts=len(items),inputs_independently_verified=inputs,targets_independently_verified=targets,nine_feature_vectors_checked=features,physical_future_removal_replays=prefix_checks,training_ready=False,models_queried=0,optimizer_updates=0)
 (ROOT/'training/reports/source-contexts-v153-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
