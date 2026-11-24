"""Independent replay of source draws, strata, optimizer/RNG and final gates."""
import io,json,sys,tarfile,hashlib
from pathlib import Path
from collections import Counter
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import LENGTHS,sha,load_candidates,prepare_line,source_scores,dev_scores,sketch_rollouts
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
from training.repertoire_midi_trial import expand_parent_heads
from training.relative_midi_model import RelativeMidiModel
from training.pitch_meter_split import PitchMeterSplitModel,split_parent
from training.studio_training_gate import evaluate_gate

def kind(p,i):
 if i<3 or i+1>=len(p):return None
 q=p[i-3:i+1];ds=[b-a for a,b in zip(q,q[1:])];n=p[i+1]
 if all(x>0 for x in ds):return 'direction_continue' if n>q[-1] else 'direction_exit'
 if all(x<0 for x in ds):return 'direction_continue' if n<q[-1] else 'direction_exit'
 if all(x==q[0] for x in q):return 'repeat_continue' if n==q[-1] else 'repeat_exit'
 return None

def main():
 torch.set_num_threads(1);folder=ROOT/'training/research-archives/studio-pitch-meter-v261';pp=ROOT/'training/reports/studio-pitch-meter-v261-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-pitch-meter-v261.json';r=json.loads(rp.read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];assert sha(folder/'recoverable-v261.tar.gz')==r['archive_sha256'];assert sha(ROOT/'training/reports/studio-horn-spans-v251-verification.json')==p['horn_verification_sha256'];assert sha(ROOT/'training/research-archives/studio-horn-spans-v251/candidates.json.gz')==p['horn_candidate_sha256'];old,dev,_=load_candidates(ROOT);solo=admit_solo(ROOT);new=solo+admit_horn(ROOT);oldv=json.loads((ROOT/'training/reports/studio-prefix-contrast-v258-protocol.json').read_text())['vocab'];v=p['vocab'];pairp=ROOT/'training/reports/studio-prefix-pairs-v257-protocol.json';assert sha(pairp)==p['prefix_pair_protocol_sha256'];pair_source=json.loads(pairp.read_text());pairs=pair_source['pairs'];pair_contexts=pair_source['contexts'];pools=[];kinds=('direction_exit','direction_continue','repeat_exit','repeat_continue')
 for lines in (old,new):
  pools.append([])
  for l in lines:
   pitches=[n['pitch'] for n in l['notes']];pools[-1].append({k:[i for i in range(len(l['targets'])) if kind(pitches,i)==k] for k in kinds})
 assert pools==p['pools'];horn_pools={k:[[li,i] for li in range(len(solo),len(new)) for i in pools[1][li][k]] for k in kinds};assert horn_pools==p['horn_collection_pools'];oldworks={};newworks={}
 for i,l in enumerate(old):oldworks.setdefault(l['work'],[]).append(i)
 for i,l in enumerate(new):newworks.setdefault(l['work'],[]).append(i)
 for l in old+new+[dev]:prepare_line(l,v)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];verified=[]
 with tarfile.open(folder/'recoverable-v261.tar.gz') as archive:
  for seed in p['seeds']:
   data=archive.extractfile(f'parent-{seed}.pt').read();assert hashlib.sha256(data).hexdigest()==p['parents'][str(seed)];parent=torch.load(io.BytesIO(data),weights_only=False)['model']
   for arm in p['arms']:
    run=next(x for x in r['runs'] if x['seed']==seed and x['arm']==arm);data=archive.extractfile(f'{arm}-{seed}-256.pt').read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==256 and ck['protocol_sha256']==sha(pp);assert all(int(x['step'])==256 for x in ck['optimizer']['state'].values());assert any(not torch.equal(ck['model'][k],val) for k,val in parent.items());g=torch.Generator().manual_seed(261000+seed);ng=torch.Generator().manual_seed(261500+seed);rg=torch.Generator().manual_seed(261900+seed);counts=Counter();positions=0;pg=torch.Generator().manual_seed(262700+seed);pair_counts=Counter()
    for step in range(256):
     rows=[]
     for wi,work in enumerate(sorted(oldworks)):
      choices=oldworks[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];ids=torch.randint(len(old[li]['targets']),(9,),generator=g).tolist();lens=[LENGTHS[k] for k in torch.randint(len(LENGTHS),(9,),generator=g).tolist()]
      rows.extend((0,li,i,length,(step*5+wi)*3+j if j<3 else None) for j,(i,length) in enumerate(zip(ids,lens)))
     for j in range(15):
      names=sorted(newworks);work=names[int(torch.randint(len(names),(1,),generator=ng))];choices=newworks[work];sizes=[len(new[i]['targets']) for i in choices];position=int(torch.randint(sum(sizes),(1,),generator=ng));offset=0
      for li,size in zip(choices,sizes):
       if position<offset+size:i=position-offset;break
       offset+=size
      length=LENGTHS[int(torch.randint(len(LENGTHS),(1,),generator=ng))];rows.append((1,li,i,length,step*5+j if j<5 else None))
     draws=torch.randint(2**31-1,(60,),generator=rg).tolist();assert len(rows)==60
     for j,(pool,li,i,length,slot) in enumerate(rows):
      if pool==1 and li>=len(solo) and slot is not None:
       k=kinds[slot%4];eligible=horn_pools[k]
       if length<4:counts['short_context_kept']+=1
       else:
        li,i=eligible[draws[j]%len(eligible)];counts[k]+=1;assert kind([n['pitch'] for n in new[li]['notes']],i)==k;assert new[li]['group']=='KoppraschG:Op6:complete-collection'
      else:counts['base_uniform']+=1
      line=(old,new)[pool][li];assert line['split']=='train_candidate' and 0<=i<len(line['targets']);assert line['targets'][i]['pitch']==line['notes'][i+1]['pitch'];positions+=1
     pair_ids=torch.randint(len(pairs),(2,),generator=pg).tolist()
     for pair_id in pair_ids:
      pair_counts[str(pair_id)]+=1
      for field in ('exit_context','continue_context'):
       ctx=pair_contexts[pairs[pair_id][field]];li=len(solo)+ctx['source_line_index'];i=ctx['source_position'];line=new[li];assert line['line']==ctx['line'] and i>=15;target=line['targets'][i]['pitch_interval'];assert (target==0)==(field=='continue_context');counts['matched_source_pair']+=1;positions+=1
    assert dict(pair_counts)==run['pair_exposure_counts'];assert torch.equal(pg.get_state(),ck['pair_generator'])
    col_norm=float(ck['model']['rnn.weight_ih_l0'][:,35].norm());assert col_norm==0;meter_norm=float(ck['model']['pitch_rnn.weight_ih_l0'][:,26:31].norm());assert meter_norm==0 if arm=='pitch_blind' else meter_norm>0
    assert dict(counts)==run['sample_counts'];assert positions==16384;assert torch.equal(g.get_state(),ck['generator']) and torch.equal(ng.get_state(),ck['new_generator']) and torch.equal(rg.get_state(),ck['replay_generator']);m=PitchMeterSplitModel(len(v['durations']),len(v['waits']),len(v['deltas']),arm=='pitch_blind');m.load_state_dict(ck['model']);m.eval();assert source_scores(m,old)==run['final']['source'];assert source_scores(m,new)==run['final']['new_source'];assert dev_scores(m,dev)==run['final']['development'];assert sketch_rollouts(m,cases,v)==run['final']['sketches'];m.load_state_dict(split_parent(expand_parent_heads(parent,oldv,v)));assert source_scores(m,old)==run['initial']['source'];assert dev_scores(m,dev)==run['initial']['development'];assert sketch_rollouts(m,cases,v)==run['initial']['sketches'];original=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);original.load_state_dict(parent);original.eval();assert source_scores(original,old)==run['original_parent']['source'];assert dev_scores(original,dev)==run['original_parent']['development'];assert sketch_rollouts(original,cases,v)==run['original_parent']['sketches'];verified.append(dict(seed=seed,arm=arm,optimizer_steps=256,supervised_samples=positions,sample_counts=dict(counts),parameter_count=sum(x.numel() for x in m.parameters()),pitch_meter_weight_norm=meter_norm))
 for seed in p['seeds']:
  a=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='full_meter');b=next(x for x in r['runs'] if x['seed']==seed and x['arm']=='pitch_blind');assert a['initial']==b['initial'];assert dict(seed=seed,matched=evaluate_gate(a,b,p['gates']),parent=evaluate_gate(dict(final=b['initial']),b,p['gates']),original_parent=evaluate_gate(dict(final=b['original_parent']),b,p['gates']),no_direction_or_constant=all(not(x['same_direction12'] or x['constant_interval8']) for x in b['final']['sketches']))==next(x for x in r['per_seed'] if x['seed']==seed)
 expected=all(x['matched']['pilot_effective'] and x['parent']['pilot_effective'] and x['original_parent']['pilot_effective'] and x['no_direction_or_constant'] for x in r['per_seed']);assert r['pilot_screen_passed']==expected;assert r['new_optimizer_updates']==1024 and r['reserved_model_queries']==0;out=dict(complete=True,protocol_sha256=sha(pp),report_sha256=sha(rp),independent_source_pool_and_sampler_replay=True,parent_archive_optimizer_and_rng_verified=True,source_dev_and_all_sketches_reproduced=True,runs=verified,main_replay_repetition_sample_exposures=sum(x['sample_counts'].get('repeat_exit',0)+x['sample_counts'].get('repeat_continue',0) for x in verified),matched_pair_repetition_sample_exposures=sum(x['sample_counts'].get('matched_source_pair',0) for x in verified),actual_repetition_sample_exposures=sum(x['sample_counts'].get('repeat_exit',0)+x['sample_counts'].get('repeat_continue',0)+x['sample_counts'].get('matched_source_pair',0) for x in verified),pilot_screen_passed=expected,music_quality_verified=False,installed=False,promoted=False);(ROOT/'training/reports/studio-pitch-meter-v261-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
