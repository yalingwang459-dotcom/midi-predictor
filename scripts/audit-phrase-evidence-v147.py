#!/usr/bin/env python3
"""Executed TRAIN corpus/target-evidence inventory, no new models or labels."""
import hashlib,importlib.util,json,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.fixed_size_batches import full_batches
from training.register_written_attack import batch

def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 rows,old,horn,val,new,views,_,_,_,_,_,nd,nw,hashes,vocals=mod('source147','scripts/train-prefix-memory-v131.py').setup();train=old+horn+new+vocals;assert len(train)==len(set(train))==22101
 cohorts={'older_selected_lines':old,'horn_study_collection':horn,'complete_line_expansion':new,'complete_purcell_voice':vocals};work_ids=defaultdict(list)
 for i in train:work_ids[rows[i]['canonical_work']].append(i)
 per_work={}
 for work,ids in sorted(work_ids.items()):
  per_work[work]=dict(source_positions=len(ids),split_groups=sorted({rows[i]['split_group'] for i in ids}),source_lines=sorted({rows[i]['source_line'] for i in ids}),raw_domain_fields=dict(Counter(rows[i].get('domain','UNSPECIFIED') for i in ids)),target_field_sets=dict(Counter(','.join(sorted(rows[i]['target'])) for i in ids)),positions_with_explicit_phrase_or_cadence_target=sum(any('phrase' in k.lower() or 'cadence' in k.lower() for k in rows[i]['target']) for i in ids))
 assert {rows[i]['split_group'] for i in train}.isdisjoint({rows[i]['split_group'] for i in val})
 dv={s:i for i,s in enumerate(nd)};wv={s:i for i,s in enumerate(nw)};_,_,y,_=batch(rows,train[:128],views,dv,wv);assert y.shape==(128,4) and all(len(views[i][0])==9 for i in train)
 ref=ROOT/'training/reports/context-suffix-v140-training.json';base=json.loads(ref.read_text());replay_file=ROOT/'training/reports/transition-replay-v144-training.json';replay=json.loads(replay_file.read_text());weighted_file=ROOT/'training/reports/importance-replay-v146-training.json';weighted=json.loads(weighted_file.read_text());assert all(r['complete'] and r['protocol']['source_hashes']==hashes for r in [base,replay,weighted]);pool=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text())['protocol']['pool_indices'];exposures=[]
 for seed in [17,29]:
  count=Counter();digest=hashlib.sha256()
  streams=[full_batches(v,seed+offset,512,size) for v,offset,size in [(old,0,32),(horn,100000,32),(new,200000,32),(pool,300000,16),(vocals,400000,16)]]
  for packed in zip(*streams):
   ids=[i for _,chunk in packed for i in chunk];count.update(rows[i]['canonical_work'] for i in ids);digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
  expected=next(a for a in base['results'] if a['seed']==seed)['curve'][-1];assert digest.hexdigest()==expected['schedule_sha256'];exposures.append(dict(seed=seed,arm='v140_original',n=sum(count.values()),per_work=dict(count),horn_collection_exposures=sum(n for w,n in count.items() if w.startswith('KoppraschG:Op6:')),schedule_sha256=digest.hexdigest()))
  q=next(a for a in replay['results'] if a['seed']==seed)['curve'][-1];p=next(a for a in weighted['results'] if a['seed']==seed)['curve'][-1];assert q['schedule_sha256']==p['schedule_sha256'] and q['input_schedule_sha256']==p['input_schedule_sha256'];count=q['work_exposures'];assert sum(count.values())==65536
  exposures.append(dict(seed=seed,arm='v144_and_v146_same_actual_sources',n=sum(count.values()),per_work=count,horn_collection_exposures=sum(n for w,n in count.items() if w.startswith('KoppraschG:Op6:')),schedule_sha256=q['schedule_sha256'],importance_note='v146same actual source appearances but TRAINloss weights differ; appearances are not weighted target risk or new compositions.'))
 evidence_files=['training/PHRASE-FUTURE-V60.md','training/FUTURE-ATTACK-LEARNING-V113.md','training/TRAJECTORY-CONTRAST-PERSONAL-V32.md','training/TRAJECTORY-REFRESH-PERSONAL-V33.md','training/TRAJECTORY-MARGIN-PERSONAL-V35.md','training/CADENCE-PERSONAL-V8.md','training/PHRASE-DISTANCE-PERSONAL-V9.md','training/BALANCED-PHRASE-PERSONAL-V10.md','training/TYPED-CADENCE-CANDIDATE-V7.md','training/THEME-VARIATION-V79.md']
 out=dict(experiment='v147 executed TRAIN and phrase-supervision evidence audit',source_hashes=hashes,report_hashes={str(f.relative_to(ROOT)):sha(f.read_bytes()) for f in [ref,replay_file,weighted_file]},prior_evidence_hashes={f:sha((ROOT/f).read_bytes()) for f in evidence_files},n_train_positions=len(train),canonical_works=len(work_ids),split_groups=len({rows[i]['split_group'] for i in train}),per_group=dict(Counter(rows[i]['split_group'] for i in train)),cohorts={k:dict(n=len(v),works=len({rows[i]['canonical_work'] for i in v})) for k,v in cohorts.items()},per_work=per_work,actual_exposures=exposures,observed_context_lengths=dict(Counter(len(rows[i]['observed']) for i in train)),actual_target_schema=dict(output_fields=['relative_next_pitch','next_note_or_grace_role','next_written_duration','intervening_wait'],sample_tensor_shape=list(y.shape),observed_features=9,explicit_phrase_or_cadence_target_positions=sum(v['positions_with_explicit_phrase_or_cadence_target'] for v in per_work.values()),current_training_rows_with_target_fields_other_than_role_pitch_duration=sum(set(rows[i]['target'])!={'role','pitch','written_duration_quarters'} for i in train)),legacy_training_admitted_flags=dict(Counter(str(rows[i].get('training_admitted','ABSENT')) for i in train)),scope='Counts actual executed current TRAIN membership and archived source schedules, not legacy parser flags. Work counts are not independent style/composer counts. Structural source-line integrity/monophony is not listener approval or proof a selected accompanied part works alone. Absence of explicit phrase labels does not prove implicit phrase learning impossible. No new source, label, target rule, model query or optimization.',optimizer_updates=0,models_queried=0,installed=False)
 p=ROOT/'training/reports/phrase-evidence-v147.json'
 if '--verify' in sys.argv:assert json.loads(p.read_text())==json.loads(json.dumps(out));print('EXACT SECOND PROCESS RECOMPUTATION',flush=True)
 else:assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n')
 print('TRAIN',out['n_train_positions'],'works',out['canonical_works'],'groups',out['split_groups'],'explicit phrase targets',out['actual_target_schema']['explicit_phrase_or_cadence_target_positions'],flush=True)
 for a in exposures:print(a['arm'],a['seed'],'horn appearances',a['horn_collection_exposures'],'of',a['n'],flush=True)
if __name__=='__main__':main()
