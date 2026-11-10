#!/usr/bin/env python3
"""Independent endpoint admission, optimizer/schedule checks and cold decoder replay."""
import gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
from fractions import Fraction
import torch
from safetensors.torch import load_file,save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.learned_score_end import LearnedEndModel,terminal_example,end_metrics,rollout
from training.register_written_attack import RegisterWrittenModel,evaluate,rollout as original
from training.fixed_size_batches import full_batches

def sha(b):return hashlib.sha256(b).hexdigest()
def module(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def eligible(events):
 music=[e for e in events if e['kind'] in ('note','rest','skip','multirest')];bars=[e for e in events if e['kind']=='bar'];notes=[e for e in music if e['kind']=='note']
 if not music or not notes or not bars or notes[-1]['is_grace']:return False
 end=max(Fraction(e['onset_quarters'])+(0 if e['is_grace'] else Fraction(e['duration_quarters'])) for e in music)
 return bars[-1]['mark']=='|.' and Fraction(bars[-1]['onset_quarters'])==end

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);train=module('train115','scripts/train-learned-end-v115.py');_,_,rows,old,val,new,views,timings,states,roster,ds,ws,_=train.setup();sf=ROOT/'training/reports/terminal-supervision-v115-sources.json';sources=json.loads(sf.read_text());reportfile=ROOT/'training/reports/learned-end-v115-training.json';r=json.loads(reportfile.read_text());assert r['complete'] and r['new_optimizer_updates']==2048 and r['protocol']['source_manifest_sha256']==sha(sf.read_bytes());source=ROOT/'training/source-candidates/kopprasch-op6/notation-events-quarantined.json';assert sha(source.read_bytes())==sources['source_sha256'];studies=json.loads(source.read_text())['studies'];expected=[str(k) for k,a in studies.items() if a['eligible'] and eligible(a['concert_events'])];assert expected==[a['study'] for a in sources['train']]
 for item in sources['train']:
  original_events=studies[item['study']]['concert_events'];assert terminal_example(original_events,item['row']['canonical_work'],item['row']['source_line'])=={k:v for k,v in item.items() if k!='study'};pos=item['row']['source_previous_event_index'];main=[rows[i] for i in old+new if rows[i]['canonical_work']==item['row']['canonical_work']];assert pos==max(a['source_target_event_index'] for a in main);assert not any(a['source_previous_event_index']==pos for a in main)
 freshfile=ROOT/'training/evaluation-reserved/fresh-melodies-v112/notation-lines.json';assert sha(freshfile.read_bytes())==sources['reserved_notation_sha256'];lines=json.loads(freshfile.read_text())['lines'];assert [k for k,a in lines.items() if eligible(a['resolved_events'])]==[a['row']['source_line'] for a in sources['reserved']];assert {a['row']['canonical_work'] for a in sources['reserved']}.isdisjoint({rows[i]['canonical_work'] for i in old+new});expected_schedules={}
 for seed in [17,29]:
  md=hashlib.sha256();sd=hashlib.sha256();ed=hashlib.sha256()
  for (_,a),(_,b) in zip(full_batches(old,seed,1024,64),full_batches(new,seed+100000,1024,64)):
   md.update(json.dumps(a,separators=(',',':')).encode()+b'\n');sd.update(json.dumps(b,separators=(',',':')).encode()+b'\n')
  for _,ids in full_batches(list(range(24)),seed+115000,512,16):ed.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
  expected_schedules[seed]=md.hexdigest(),sd.hexdigest(),ed.hexdigest()
 dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};replays=[];run=ROOT/'training/research-archives/learned-end-v115';prior=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());models=[]
 for arm in r['results']:
  seed=arm['seed'];path=ROOT/arm['weight_path'];assert sha(path.read_bytes())==arm['weight_sha256'];weights=load_file(str(path));initial=load_file(str(run/f'initial-seed{seed}.safetensors'));assert sha(save(initial))==arm['initial_hash'];parent=next(a for a in prior['results'] if a['seed']==seed and a['variant']=='expanded')['learning_curve'][-1];parent_weights=load_file(str(ROOT/parent['weight_path']));assert all(torch.equal(v,initial[k]) for k,v in parent_weights.items());raw=gzip.decompress((ROOT/arm['resume_archive']).read_bytes());assert sha(raw)==arm['resume_uncompressed_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False,map_location='cpu');assert ck['seed']==seed and ck['variant']==arm['variant'] and ck['updates']==512;assert all(torch.equal(v,weights[k]) for k,v in ck['model'].items());model=LearnedEndModel(len(ds),len(ws));model.load_state_dict(weights);assert sum(p.numel() for p in model.parameters())==29773;names=[n for n,_ in model.named_parameters()];op=ck['optimizer'];ids=op['param_groups'][0]['params']
  for name,index in zip(names,ids):
   if name.startswith('end.') and arm['variant']=='control':assert index not in op['state'];assert torch.equal(weights[name],initial[name])
   else:assert int(op['state'][index]['step'])==512
  assert expected_schedules[seed]==tuple(arm[k] for k in ['main_schedule_sha256','supplement_schedule_sha256','terminal_schedule_sha256']);assert evaluate(model,rows,val,views,dv,wv)==arm['validation'];assert end_metrics(model,[views[i] for i in val])==arm['old_continue'];assert end_metrics(model,[a['view'] for a in sources['train']])==arm['train_terminal'];assert end_metrics(model,[a['view'] for a in sources['reserved']])==arm['reserved_terminal'];core=RegisterWrittenModel(len(ds),len(ws));core.load_state_dict(model.core_state())
  for result in arm['rollouts']:
   assert train.stats(result['cases'])==result['summary']
   for k in [0,10,20]:
    i=roster[k];actual=rollout(model,rows[i],timings[i],states[i],ds,ws,result['end_enabled']);assert all(actual[key]==result['cases'][k][key] for key in actual)
    if not result['end_enabled']:
     native=original(core,rows[i],timings[i],states[i],ds,ws,True);assert native['events']==actual['events'] and native['stopped']==actual['stopped']
    replays.append(dict(seed=seed,variant=arm['variant'],old_roster=k,end_enabled=result['end_enabled'],exact=True))
  models.append(dict(seed=seed,variant=arm['variant'],parameters=29773,optimizer_updates_verified=512))
 for seed in [17,29]:assert len({a['initial_hash'] for a in r['results'] if a['seed']==seed})==1
 fresh=module('fresh113','scripts/evaluate-future-attacks-v113.py');fr,froster,fv,ft,fs=fresh.prepare();rr=json.loads((ROOT/'training/reports/learned-end-v115-regression.json').read_text());assert rr['training_report_sha256']==sha(reportfile.read_bytes())
 for arm in rr['results']:
  trained=next(a for a in r['results'] if a['seed']==arm['seed'] and a['variant']==arm['variant']);model=LearnedEndModel(len(ds),len(ws));model.load_state_dict(load_file(str(ROOT/trained['weight_path'])));assert evaluate(model,fr,list(range(len(fr))),fv,dv,wv)==arm['source_metrics'];assert end_metrics(model,fv)==arm['source_continue']
  for result in arm['rollouts']:
   assert train.stats(result['cases96'])==result['summary96'] and train.stats(result['cases32'])==result['summary32']
   for k in [0,15,29]:
    i=froster[k]['record_index'];actual=rollout(model,fr[i],ft[i],fs[i],ds,ws,result['end_enabled']);assert all(actual[key]==result['cases96'][k][key] for key in actual);short=rollout(model,fr[i],ft[i],fs[i],ds,ws,result['end_enabled'],32);assert all(short[key]==result['cases32'][k][key] for key in short);replays.append(dict(seed=arm['seed'],variant=arm['variant'],reserved_roster=k,end_enabled=result['end_enabled'],exact=True,short_horizon_exact=True))
 out=dict(all_checks_passed=True,train_whole_score_terminals_independently_verified=24,reserved_whole_score_terminals_independently_verified=6,all_schedules_optimizer_counters_weights_and_metrics_verified=True,models=models,replays=replays,replay_count=len(replays),additional_short_replays=24,original_decoder_disabled_replays=12,installed=False);(ROOT/'training/reports/learned-end-v115-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',len(replays),'plus24short and12original decoder matches')
if __name__=='__main__':main()
