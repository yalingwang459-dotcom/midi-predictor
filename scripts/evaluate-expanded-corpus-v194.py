#!/usr/bin/env python3
"""Matched paired feedback and unchanged-development scoring, no promotion by counts."""
import gzip,hashlib,importlib.util,json,sys
import torch
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.observed_attack_progress import ObservedProgressModel
from training.attack_onset_delta import decode_onset_candidate
from training.past_duration_timeline import append_duration_generated
def flags(p):
 d=[b-a for a,b in zip(p,p[1:])]
 aba=[i for i in range(len(p)-7) if len(set(p[i:i+8]))==2 and all(p[j]==p[j-2] for j in range(i+2,i+8))]
 return dict(same8=any(len(set(p[i:i+8]))==1 for i in range(len(p)-7)),same24=any(len(set(p[i:i+24]))==1 for i in range(len(p)-23)),alternating8=bool(aba),neighbor_cycle8=any(abs(p[i]-p[i+1])<=2 for i in aba),constant_interval8=any(d[i]!=0 and len(set(d[i:i+8]))==1 for i in range(len(d)-7)),same_direction12=any(all(x>0 for x in d[i:i+12]) or all(x<0 for x in d[i:i+12]) for i in range(len(d)-11)))
def weighted(rows):return sum(x['pitch_accuracy']*x['rows'] for x in rows)/sum(x['rows'] for x in rows)
def cold(model,protocol):
 out=[];model.eval()
 with torch.no_grad():
  for pitch in (48,55,60,62,65,67,69,72,74,77,79,84):
   event=dict(pitch=pitch,role='note_attack',onset_quarters='0',meter=[4,4],bar_position_quarters='0',known_duration_quarters='1/2',visible_local_duration_quarters='1/2',visible_outgoing_tie=False)
   cache,z=model.cache_init([event]);notes=[];stop='completed'
   for _ in range(96):
    e=cache['event'];classes=[int(h[0].argmax()) for h in z]
    try:pred=decode_onset_candidate(classes,dict(pitch=e['pitch'],is_grace=False,pending_tie=True,onset_quarters=e['onset_quarters']),protocol['durations'],protocol['waits'],protocol['deltas'])
    except ValueError as error:stop=str(error);break
    if pred['onset_quarters'] is None:stop='unsupported_grace_timing';break
    event=append_duration_generated([e],pred)[-1];event.update(visible_local_duration_quarters=pred['notated_duration_quarters'],visible_outgoing_tie=False);cache,z=model.cache_advance(cache,event);notes.append(pred['pitch'])
   out.append(dict(start_pitch=pitch,pitches=notes,stop=stop,complete96=len(notes)==96,**flags(notes)))
 return out
def main():
 torch.set_num_threads(1);trial=json.loads((ROOT/'training/reports/expanded-corpus-v194.json').read_text());assert trial['complete'];folder=ROOT/'training/research-archives/expanded-corpus-v194';old={x['line'] for x in json.loads((ROOT/'training/reports/causal-phrase-v192-protocol.json').read_text())['source_lines']};raw={};paired=[]
 for result in trial['results']:
  path=folder/f"{result['arm']}-{result['seed']}-rollouts.json.gz";assert hashlib.sha256(path.read_bytes()).hexdigest()==result['rollout_sha256'];raw[(result['arm'],result['seed'])]=json.loads(gzip.decompress(path.read_bytes()))
 for seed in (17,29):
  a=raw[('four_works',seed)];b=raw[('eight_works',seed)];assert a['before']==b['before'];assert [(x['line'],x['index']) for x in a['after']]==[(x['line'],x['index']) for x in b['after']]
  for before,x,y in zip(a['before'],a['after'],b['after']):
   paired.append(dict(seed=seed,line=x['line'],index=x['index'],domain='old_train' if x['line'] in old else 'additional_train',parent=dict(complete48=len(before['pitches'])==48,stop=before['stop'],**flags(before['pitches'])),four_works=dict(complete48=len(x['pitches'])==48,stop=x['stop'],**flags(x['pitches'])),eight_works=dict(complete48=len(y['pitches'])==48,stop=y['stop'],**flags(y['pitches']))))
 summary={}
 for arm in ('four_works','eight_works'):
  selected=[r for r in trial['results'] if r['arm']==arm];domains={}
  for domain in ('old_train','additional_train'):
   cases=[r for r in paired if r['domain']==domain];both=[r for r in cases if r['four_works']['complete48'] and r['eight_works']['complete48']]
   domains[domain]=dict(probes=len(cases),complete48=sum(r[arm]['complete48'] for r in cases),stops=dict(Counter(r[arm]['stop'] for r in cases)),matched_complete=len(both),matched_flags={k:sum(r[arm][k] for r in both) for k in flags([])},all_flags={k:sum(r[arm][k] for r in cases) for k in flags([])},parent_all_flags={k:sum(r['parent'][k] for r in cases) for k in flags([])})
  summary[arm]=dict(domains=domains,development_mean_accuracy={str(k):sum(next(x['accuracy'] for x in r['final_development'] if x['head']==k) for r in selected)/2 for k in (0,2,3,4)},development_coverage={str(k):next(x['covered'] for x in selected[0]['final_development'] if x['head']==k) for k in (0,2,3,4)},mean_source_pitch_accuracy={domain:sum(weighted([x for x in r['final_source'] if (x['line'] in old)==(domain=='old_train')]) for r in selected)/2 for domain in ('old_train','additional_train')})
 protocol=json.loads((ROOT/'training/reports/expanded-corpus-v194-protocol.json').read_text());cold_runs=[]
 for result in trial['results']:
  model=ObservedProgressModel(len(protocol['durations']),len(protocol['waits']),len(protocol['deltas']),False);path=folder/f"{result['arm']}-{result['seed']}-128.pt";assert hashlib.sha256(path.read_bytes()).hexdigest()==result['checkpoint_sha256'];model.load_state_dict(torch.load(path,weights_only=False)['model']);probes=cold(model,protocol);cold_runs.append(dict(arm=result['arm'],seed=result['seed'],probes=probes))
 for arm in ('four_works','eight_works'):
  probes=[p for r in cold_runs if r['arm']==arm for p in r['probes']];summary[arm]['cold_synthetic']=dict(probes=len(probes),complete96=sum(p['complete96'] for p in probes),all_flags={k:sum(p[k] for p in probes) for k in flags([])},stops=dict(Counter(p['stop'] for p in probes)),F5=[dict(seed=r['seed'],**next(p for p in r['probes'] if p['start_pitch']==77)) for r in cold_runs if r['arm']==arm])
 coldfile=folder/'cold-probes.json.gz';coldfile.write_bytes(gzip.compress(json.dumps(cold_runs,separators=(',',':')).encode(),mtime=0))
 report=dict(new_optimizer_updates=trial['new_optimizer_updates'],summary=summary,paired_rollouts=paired,cold_probe_sha256=hashlib.sha256(coldfile.read_bytes()).hexdigest(),promoted=False,installed=False,music_quality_verified=False,scope='8 versus4 historicalTRAIN works; same expanded timing classes/parents/updates. All 88 raw48-note probes are TRAIN-source diagnostics; both-complete pairing separates failures from cures. Grieg119-query prospective-development historically reused, not final blind/style/listening acceptance. Periodicity and scales may be musically legitimate; diagnostic flags not universal bans. No runtime repairs.')
 (ROOT/'training/reports/expanded-corpus-v194-evaluation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({arm:{**value,'cold_synthetic':{k:v for k,v in value['cold_synthetic'].items() if k!='F5'}} for arm,value in summary.items()},indent=2))
if __name__=='__main__':main()
