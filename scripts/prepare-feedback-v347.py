"""Audit train-fit parents and source-timed feedback; freeze matched TRAIN draws."""
import collections,gzip,importlib.util,json,random,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('retention',ROOT/'scripts/train-retain-vocal-v342.py');t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
e=t.e;R=e.R;A=ROOT/'training/research-archives/feedback-v347';C=Path('/workspace/pretrained-model-cache/feedback-v347');STEPS=600
from training.pitch_feedback_v347 import generated_history,source_features
from training.relative_note_model_v329 import logits
sha=e.c.t.b.t.role.sha;write=e.c.t.b.t.role.write

def extra_draws(records,seed):
 rng=random.Random(seed+347000);pools={(d,l):[i for i,r in enumerate(records) if r['metadata']['domain']==d and r['metadata']['split']=='train' and r['metadata']['requested_length']==l and len(r['input']['notes'])>3] for d in ('old','new','solo') for l in (4,8,16)}
 return [[rng.choice(pools[d,l]) for d in ('old','new','solo') for l in (4,8,16) for _ in range(2)] for step in range(STEPS)]

def initial(seed,vocab):
 parent=json.loads((R/f'canonical-wide-v338-seed{seed}.json').read_text());path=e.c.A/parent['archive'];assert sha(path)==parent['archive_sha256']
 with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
 return e.make(vocab,state),parent

def audit(model,records,tensors,ids):
 model.eval();torch.set_num_threads(4);h,stats=generated_history(model,tensors,ids);original=source_features(tensors,ids);local=list(range(len(ids)))
 with torch.inference_mode():
  p0=logits(model,original,local)[1].argmax(-1);p1=logits(model,h,local)[1].argmax(-1)
 # Alter every hidden suffix pitch and the future labels. None may reach feedback generation.
 altered={k:v.clone() for k,v in tensors.items()};rows=torch.tensor(ids);length=altered['lengths'][rows]
 for offset in (1,2,3):altered['pitch'][rows,length-offset]=(altered['pitch'][rows,length-offset]+37)%128
 altered['y'][rows]=0
 other,otherstats=generated_history(model,altered,ids)
 assert all(torch.equal(h[k],other[k]) for k in h)
 # Re-encode explicitly with note_arrays, retaining source timing/velocity and edited pitches.
 from training.macro_note_model_v324 import note_arrays
 for j,i in enumerate(ids):
  notes=[dict(x,pitch=int(h['pitch'][j,k])) for k,x in enumerate(records[i]['input']['notes'])];p,interval,numeric,l=note_arrays(notes)
  assert torch.equal(h['pitch'][j],p) and torch.equal(h['interval'][j],interval) and torch.equal(h['numeric'][j],numeric) and int(h['lengths'][j])==l
 target=tensors['y'][ids,0];groups={}
 for domain in ('old','new','solo'):
  selected=[j for j,i in enumerate(ids) if records[i]['metadata']['domain']==domain];groups[domain]=dict(n=len(selected),source_correct=int((p0[selected]==target[selected]).sum()),feedback_correct=int((p1[selected]==target[selected]).sum()))
 return dict(**stats,by_domain=groups,hidden_suffix_pitch_and_future_target_invariance=True,all_features_reencoded_from_notes_exact=True,scope='TRAIN source-aligned recovery diagnostic; source rhythm retained, edited contexts are not authentic source prefixes or unique musical gold.')

def main():
 records,vocab,tensors,old_count,*_=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);base_draws=R/'solo-expansion-v340-draws.json';draws=json.loads(base_draws.read_text());result={}
 protocol=dict(date='2026-11-27',steps=STEPS,feedback_steps=3,implementation_sha256=sha(Path(__file__)),helper_sha256=sha(ROOT/'training/pitch_feedback_v347.py'),base_draws_sha256=sha(base_draws),vocabulary_sha256=sha(e.DATA/'train-vocabulary.json'),parents={str(seed):sha(R/f'canonical-wide-v338-seed{seed}.json') for seed in (17,29)},design='TRAIN-only extra18/step: 2perdomain old/new/solo times lengths4/8/16. Keep first600expandedv340mainbatches72, no teacherKL. Audit measured baseline and source-timed last3pitch self-feedback. Draws frozen before candidate training; no fabricated next pitches or F5 training. This revisits older multistep-exposure research in current complete-note lineage, not a novel universal cure.',installed=False)
 e.c.t.b.t.role.freeze(R/'feedback-v347-protocol.json',protocol)
 nativep=json.loads((R/'macro-native-v325-protocol.json').read_text());cases=nativep['cases'];names=set(nativep['greedy_unique_case_names']);unique=[x for x in cases if x['name'] in names]
 for seed in (17,29):
  extra=extra_draws(records,seed);path=A/f'extra-{seed}.json.gz';path.write_bytes(gzip.compress(json.dumps(extra,separators=(',',':')).encode(),mtime=0));model,parent=initial(seed,vocab);init=C/f'seed{seed}-initial.safetensors';save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(init))
  source=e.source_scores(model,records,tensors,old_count);previous=json.loads((R/f'solo-expansion-v340-expanded-{seed}.json').read_text());assert source==previous['baseline_source'] and sha(init)==previous['initial_sha256']
  assert all(source['old_TRAIN'][d]['repeat_exit']['correct']/source['old_TRAIN'][d]['repeat_exit']['n']>=.7 and source['old_TRAIN'][d]['repeat_continue']['correct']/source['old_TRAIN'][d]['repeat_continue']['n']>=.9 for d in ('old','new'))
  diag=audit(model,records,tensors,[i for row in extra[:12] for i in row]);native=e.native(model,vocab,cases,unique,A/f'seed{seed}-initial-native.json.gz');F5=t.f5_native(model,vocab,A/f'seed{seed}-initial-F5.json.gz')
  main=[x['expanded'] for x in draws[str(seed)][:STEPS]];positions={records[i]['metadata']['source_row'] for row in main+extra for i in row if records[i]['metadata']['domain']=='solo'}
  result[str(seed)]=dict(initial_sha256=sha(init),extra_archive=path.name,extra_sha256=sha(path),baseline_source=source,baseline_native=native,baseline_F5=F5,feedback_audit=diag,unique_solo_positions_in_main_and_extra=len(positions));print('AUDIT',seed,diag,'F5',F5['summaries'],flush=True)
 write(R/'feedback-v347-preparation.json',dict(complete=True,optimizer_updates=0,protocol_sha256=sha(R/'feedback-v347-protocol.json'),seeds=result,installed=False,musicality_verified=False))
if __name__=='__main__':main()
