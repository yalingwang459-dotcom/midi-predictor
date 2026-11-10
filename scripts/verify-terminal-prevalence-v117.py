#!/usr/bin/env python3
"""Saved-model, empirical-mass, common-schedule and causal-decoder independent checks."""
import gzip,hashlib,importlib.util,io,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file,save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.learned_score_end import LearnedEndModel,end_metrics,rollout
from training.register_written_attack import RegisterWrittenModel,evaluate,rollout as native_rollout
from training.fixed_size_batches import full_batches

def sha(b):return hashlib.sha256(b).hexdigest()
def module(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);train=module('train117','scripts/train-terminal-prevalence-v117.py');_,_,rows,old,val,new,views,timings,states,roster,ds,ws,_=train.setup();ends,neg,pos,prep,pf=train.pool();rf=ROOT/'training/reports/terminal-prevalence-v117-training.json';r=json.loads(rf.read_text());assert r['complete'] and r['new_optimizer_updates']==2048;protocol=r['protocol'];assert protocol['endpoint_preparation_sha256']==sha(pf.read_bytes()) and protocol['endpoint_records_sha256']==prep['uncompressed_sha256'];assert protocol['end_class_mass']=={'balanced':.5,'natural':sum(x['label'] for x in ends)/len(ends)};assert {x['work'] for x in ends}.issubset({rows[i]['canonical_work'] for i in old+new});assert {x['work'] for x in ends}.isdisjoint({rows[i]['canonical_work'] for i in val});sources=json.loads((ROOT/'training/reports/terminal-supervision-v115-sources.json').read_text());reserved=[a['view'] for a in sources['reserved']];expected={}
 for seed in [17,29]:
  md=hashlib.sha256();sd=hashlib.sha256();nd=hashlib.sha256();ed=hashlib.sha256()
  for (_,a),(_,b) in zip(full_batches(old,seed,1024,64),full_batches(new,seed+100000,1024,64)):
   md.update(json.dumps(a,separators=(',',':')).encode()+b'\n');sd.update(json.dumps(b,separators=(',',':')).encode()+b'\n')
  for _,ids in full_batches(neg,seed+117000,512,128):nd.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
  for _,ids in full_batches(pos,seed+217000,512,16):ed.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
  expected[seed]=md.hexdigest(),sd.hexdigest(),nd.hexdigest(),ed.hexdigest()
 dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};replays=[];run=ROOT/'training/research-archives/terminal-prevalence-v117';prior=json.loads((ROOT/'training/reports/horn-expansion-v106-training.json').read_text());models=[]
 for arm in r['results']:
  seed=arm['seed'];path=ROOT/arm['weight_path'];assert sha(path.read_bytes())==arm['weight_sha256'];weights=load_file(str(path));initial=load_file(str(run/f'initial-seed{seed}.safetensors'));assert sha(save(initial))==arm['initial_hash'];parent=next(a for a in prior['results'] if a['seed']==seed and a['variant']=='expanded')['learning_curve'][-1];pw=load_file(str(ROOT/parent['weight_path']));assert all(torch.equal(v,initial[k]) for k,v in pw.items());raw=gzip.decompress((ROOT/arm['resume_archive']).read_bytes());assert sha(raw)==arm['resume_uncompressed_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False,map_location='cpu');assert ck['seed']==seed and ck['variant']==arm['variant'] and ck['updates']==512;assert all(torch.equal(v,weights[k]) for k,v in ck['model'].items());model=LearnedEndModel(len(ds),len(ws));model.load_state_dict(weights);assert sum(p.numel() for p in model.parameters())==29773;assert all(int(s['step'])==512 for s in ck['optimizer']['state'].values());assert len(ck['optimizer']['state'])==len(list(model.parameters()));assert expected[seed]==tuple(arm[k] for k in ['main_schedule_sha256','supplement_schedule_sha256','negative_schedule_sha256','terminal_schedule_sha256']);assert evaluate(model,rows,val,views,dv,wv)==arm['validation'];assert end_metrics(model,[views[i] for i in val])==arm['old_continue'];assert end_metrics(model,[ends[i]['view'] for i in pos])==arm['train_terminal'];assert end_metrics(model,reserved)==arm['reserved_terminal'];assert end_metrics(model,[a['view'] for a in ends if a['near_end']])==arm['train_near_end_continue'];core=RegisterWrittenModel(len(ds),len(ws));core.load_state_dict(model.core_state());assert evaluate(core,rows,val,views,dv,wv)==arm['validation']
  for result in arm['rollouts']:
   assert train.stats(result['cases'])==result['summary']
   for k in [0,10,20]:
    i=roster[k];actual=rollout(model,rows[i],timings[i],states[i],ds,ws,result['end_enabled']);assert all(actual[key]==result['cases'][k][key] for key in actual)
    if not result['end_enabled']:
     native=native_rollout(core,rows[i],timings[i],states[i],ds,ws,True);assert native['events']==actual['events'] and native['stopped']==actual['stopped']
    replays.append(dict(seed=seed,variant=arm['variant'],old_roster=k,end_enabled=result['end_enabled'],exact=True))
  models.append(dict(seed=seed,variant=arm['variant'],parameters=29773,optimizer_updates_verified=512))
 for seed in [17,29]:
  pair=[a for a in r['results'] if a['seed']==seed];assert len({a['initial_hash'] for a in pair})==1;assert all(pair[0][k]==pair[1][k] for k in ['main_schedule_sha256','supplement_schedule_sha256','negative_schedule_sha256','terminal_schedule_sha256'])
 fresh=module('fresh113','scripts/evaluate-future-attacks-v113.py');fr,froster,fv,ft,fs=fresh.prepare();rr=json.loads((ROOT/'training/reports/terminal-prevalence-v117-regression.json').read_text());assert rr['training_report_sha256']==sha(rf.read_bytes());assert {x['work'] for x in ends}.isdisjoint({x['canonical_work'] for x in fr})
 for arm in rr['results']:
  trained=next(a for a in r['results'] if a['seed']==arm['seed'] and a['variant']==arm['variant']);model=LearnedEndModel(len(ds),len(ws));model.load_state_dict(load_file(str(ROOT/trained['weight_path'])));assert evaluate(model,fr,list(range(len(fr))),fv,dv,wv)==arm['source_metrics'];assert end_metrics(model,fv)==arm['source_continue']
  for result in arm['rollouts']:
   assert train.stats(result['cases96'])==result['summary96'] and train.stats(result['cases32'])==result['summary32']
   for k in [0,15,29]:
    i=froster[k]['record_index'];actual=rollout(model,fr[i],ft[i],fs[i],ds,ws,result['end_enabled']);assert all(actual[key]==result['cases96'][k][key] for key in actual);short=rollout(model,fr[i],ft[i],fs[i],ds,ws,result['end_enabled'],32);assert all(short[key]==result['cases32'][k][key] for key in short);replays.append(dict(seed=arm['seed'],variant=arm['variant'],reserved_roster=k,end_enabled=result['end_enabled'],exact=True,short_exact=True))
 out=dict(all_checks_passed=True,corrected_source_pool_and_mass_verified=True,common_note_negative_positive_schedules_and_initialization_verified=True,all_four_model_optimizer_counters_verified=True,models=models,replays=replays,replay_count=len(replays),additional_short_replays=24,original_decoder_disabled_matches=12,installed=False);(ROOT/'training/reports/terminal-prevalence-v117-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',len(replays),'plus24short/12original')
if __name__=='__main__':main()
