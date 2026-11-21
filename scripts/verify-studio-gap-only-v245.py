"""Recover fixed expansion trial and independently replay all source sampling."""
import io,json,sys,tarfile,hashlib,bisect
from pathlib import Path
from collections import Counter,defaultdict
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,load_candidates,make_vocab,prepare_line,source_scores,dev_scores,sketch_rollouts,LENGTHS
from training.solo_flute_trial import admit_solo
from training.repertoire_midi_trial import expand_parent_heads
from training.relative_midi_model import RelativeMidiModel
from training.studio_training_gate import evaluate_gate

def main():
 torch.set_num_threads(1);folder=ROOT/'training/research-archives/studio-gap-only-v245';pp=ROOT/'training/reports/studio-gap-only-v245-protocol.json';p=json.loads(pp.read_text());r=json.loads((ROOT/'training/reports/studio-gap-only-v245.json').read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];ctrlpath=ROOT/'training/reports/studio-solo-flute-v240.json';assert sha(ctrlpath)==p['control_report_sha256'];controls=json.loads(ctrlpath.read_text());assert sha(ROOT/'training/reports/studio-clock-conflict-v242.json')==p['clock_audit_sha256'];assert sha(folder/'recoverable-v245.tar.gz')==r['archive_sha256'];old,dev,_=load_candidates(ROOT);new=admit_solo(ROOT);reserved=[];assert sha(ROOT/'training/reports/studio-solo-flute-v240-admission.json')==p['admission_sha256'];assert sha(ROOT/'training/reports/studio-solo-flute-v239-verification.json')==json.loads((ROOT/'training/reports/studio-solo-flute-v240-admission.json').read_text())['verification_sha256'];assert sha(ROOT/'training/research-archives/studio-solo-flute-v239/candidates.json.gz')==p['data_sha256'];oldv=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text())['vocab'];v=p['vocab'];assert make_vocab(oldv,old+new)==v
 for line in old+new+[dev]:prepare_line(line,v)
 oldgroups=defaultdict(list);newgroups=defaultdict(list)
 for i,l in enumerate(old):oldgroups[l['work']].append(i)
 for i,l in enumerate(new):newgroups[l['work']].append(i)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];verified=[]
 with tarfile.open(folder/'recoverable-v245.tar.gz') as f:
  for seed in p['seeds']:
   data=f.extractfile(f'parent-{seed}.pt').read();assert hashlib.sha256(data).hexdigest()==p['parents'][str(seed)];parent=torch.load(io.BytesIO(data),weights_only=False)['model']
   for arm in p['arms']:
    run=next(x for x in r['runs'] if x['seed']==seed and x['arm']==arm);data=f.extractfile(f'{arm}-{seed}-1024.pt').read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==1024 and ck['protocol_sha256']==sha(pp);assert all(int(s['step'])==1024 for s in ck['optimizer']['state'].values());g=torch.Generator().manual_seed(201000+seed);ng=torch.Generator().manual_seed(240000+seed);exposures=Counter();unique=set();worknames=sorted(newgroups)
    for step in range(1024):
     for work in sorted(oldgroups):
      choices=oldgroups[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];torch.randint(len(old[li]['targets']),(12,),generator=g);torch.randint(len(LENGTHS),(12,),generator=g)
     if arm=='gap_only':
      for slot in range(15):
       work=worknames[int(torch.randint(len(worknames),(1,),generator=ng))];choices=newgroups[work];sizes=[len(new[i]['targets']) for i in choices];position=int(torch.randint(sum(sizes),(1,),generator=ng));offset=0
       for li,size in zip(choices,sizes):
        if position<offset+size:index=position-offset;break
        offset+=size
       torch.randint(len(LENGTHS),(1,),generator=ng);assert new[li]['split']=='train_candidate' and new[li]['work']==work and 0<=index<len(new[li]['targets']);exposures[work]+=1;unique.add((li,index))
    assert torch.equal(g.get_state(),ck['generator']) and torch.equal(ng.get_state(),ck['new_generator']);assert sum(exposures.values())==(15360 if arm=='gap_only' else 0)
    expected_parent=expand_parent_heads(parent,oldv,v);assert all(torch.equal(ck['model'][key],value) for key,value in expected_parent.items() if key.startswith('heads.4.'));assert any(not torch.equal(ck['model'][key],value) for key,value in expected_parent.items() if key.startswith('heads.0.'))
    m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(ck['model']);m.eval();assert source_scores(m,old)==run['final']['source'];assert source_scores(m,new)==run['final']['new_source'];assert dev_scores(m,dev)==run['final']['development'];assert sketch_rollouts(m,cases,v)==run['final']['sketches'];m.load_state_dict(expand_parent_heads(parent,oldv,v));assert sketch_rollouts(m,cases,v)==run['initial']['sketches'];verified.append(dict(seed=seed,arm=arm,optimizer_updates=1024,old_queries=61440 if arm=='old_only' else 46080,new_queries=sum(exposures.values()),new_unique_source_positions=len(unique),new_work_exposures=dict(exposures),source_scores_dev_and_all_raw_rollouts_reproduced=True))
   a=next(x for x in controls['runs'] if x['seed']==seed and x['arm']=='expanded');b=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='gap_only');expected=dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),no_direction_or_constant_interval=all(not(x['same_direction12'] or x['constant_interval8']) for x in b['final']['sketches']),new_source_gain=b['final']['new_source']['pitch_accuracy']-a['final']['new_source']['pitch_accuracy']);assert expected==next(x for x in r['per_seed'] if x['seed']==seed);assert a['initial']['sketches']==b['initial']['sketches']
 accepted=all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant_interval'] for x in r['per_seed']);assert accepted==r['legacy_delta_screen_passed'] and not r['pilot_screen_passed'];assert r['new_optimizer_updates']==2048 and r['reserved_model_queries']==0;out=dict(complete=True,archive_and_parent_hashes_verified=True,optimizer_steps_verified=2048,independent_uniform_work_target_sampling_replay=True,TRAIN_only_timing_vocabulary_verified=True,runs=verified,pilot_screen_passed=accepted,reserved_model_queries=0,music_quality_verified=False,promoted=False,installed=False);(ROOT/'training/reports/studio-gap-only-v245-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
