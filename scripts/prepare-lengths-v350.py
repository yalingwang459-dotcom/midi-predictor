"""Freeze identical-position, identical-input-token-budget length controls."""
import collections,gzip,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('previous',ROOT/'scripts/prepare-feedback-v347.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)
e=p.e;t=p.t;R=p.R;A=ROOT/'training/research-archives/authentic-lengths-v350';C=Path('/workspace/pretrained-model-cache/authentic-lengths-v350');STEPS=600
from training.authentic_lengths_v350 import full_indices,crop,batches,KEYS
from training.relative_note_model_v329 import logits
from training.macro_note_model_v324 import note_arrays
sha=p.sha;write=p.write

def curve(model,records,tensors,full):
 model.eval();torch.set_num_threads(4);out={}
 for domain in ('old','new'):
  ids=[i for i,r in enumerate(records) if r['metadata']['domain']==domain and r['metadata']['split']=='development' and r['metadata']['requested_length']==16];out[domain]={}
  for length in range(1,17):
   correct=0;nll=0.;effective=collections.Counter()
   with torch.inference_mode():
    for start in range(0,len(ids),256):
     batch=ids[start:start+256];features=crop(tensors,[full[i] for i in batch],[length]*len(batch));pitch=logits(model,features,list(range(len(batch))))[1];y=tensors['y'][batch,0];correct+=int((pitch.argmax(-1)==y).sum());nll+=float(torch.nn.functional.cross_entropy(pitch,y,reduction='sum'));effective.update(features['lengths'].tolist())
   out[domain][str(length)]=dict(n=len(ids),correct=correct,pitch_nll=nll/len(ids),effective_lengths=effective)
 return out

def check_crops(records,tensors,full,main,lengths):
 positions=0;reencoded=0;source_tokens=all_tokens=0
 for step,(ids,new) in enumerate(zip(main,lengths)):
  assert all(records[i]['metadata']['split']=='train' for i in ids);original=[records[i]['metadata']['requested_length'] for i in ids];source=crop(tensors,[full[i] for i in ids],original);newfeatures=crop(tensors,[full[i] for i in ids],new)
  for k in KEYS:assert torch.equal(source[k],tensors[k][ids]),(step,k)
  assert torch.equal(tensors['y'][ids],tensors['y'][[full[i] for i in ids]]) and int(source['lengths'].sum())==int(newfeatures['lengths'].sum());assert torch.equal(source['lengths'][48:],newfeatures['lengths'][48:]);positions+=len(ids);source_tokens+=int(source['lengths'].sum());all_tokens+=int(newfeatures['lengths'].sum())
  if step%20==0:
   for j,i in enumerate(ids):
    notes=records[full[i]]['input']['notes'][-new[j]:];a,b,c,l=note_arrays(notes)
    assert torch.equal(a,newfeatures['pitch'][j]) and torch.equal(b,newfeatures['interval'][j]) and torch.equal(c,newfeatures['numeric'][j]) and l==int(newfeatures['lengths'][j]);reencoded+=1
 return dict(matched_source_positions=positions,input_note_tokens_each_arm=source_tokens,token_total_equal=source_tokens==all_tokens,source_views_bit_identical=True,labels_unchanged=True,sampled_views_reencoded_from_notes=reencoded)

def main():
 records,vocab,tensors,old_count,*_=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);full=full_indices(records);dp=R/'solo-expansion-v340-draws.json';draws=json.loads(dp.read_text())
 protocol=dict(date='2026-11-27',steps=STEPS,implementation_sha256=sha(Path(__file__)),helper_sha256=sha(ROOT/'training/authentic_lengths_v350.py'),draws_sha256=sha(dp),vocabulary_sha256=sha(e.DATA/'train-vocabulary.json'),parents={str(seed):sha(R/f'canonical-wide-v338-seed{seed}.json') for seed in (17,29)},design='Same first600v340expanded72sourcepositions/targets. First48 queries change context-length policy; final24repeatrehearsal unchanged. Control retains nominal1,2,3,4,8,16. Broad starts48-length template covering1..16 (5,5,6,6,5,5,4,4 counts1..8;1each9..16), sum272 equal nominalcontrol, shuffles and clips to availablehistory, then unitadjusts only first48lengths until actual inputtoken count exactly equals control perbatch. Adjust uses availablelengths, never target pitch/cohort labels. Not uniform1..16; aggregate measured. Authentic past suffixes only, all future labels remain original.',frozen_before_candidate_training=True,installed=False)
 e.c.t.b.t.role.freeze(R/'authentic-lengths-v350-protocol.json',protocol);result={};oldpre=json.loads((R/'feedback-v347-preparation.json').read_text())
 for seed in (17,29):
  mainb=[x['expanded'] for x in draws[str(seed)][:STEPS]];new=batches(records,tensors,full,mainb,seed);path=A/f'lengths-{seed}.json.gz';path.write_bytes(gzip.compress(json.dumps(new,separators=(',',':')).encode(),mtime=0));checks=check_crops(records,tensors,full,mainb,new);model,parent=p.initial(seed,vocab);initial=C/f'seed{seed}-initial.safetensors';save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(initial));assert sha(initial)==oldpre['seeds'][str(seed)]['initial_sha256'];baseline=e.source_scores(model,records,tensors,old_count);assert baseline==oldpre['seeds'][str(seed)]['baseline_source'];coverage=collections.Counter(x for row in new for x in row[:48]);assert all(coverage[x]>0 for x in range(1,17))
  result[str(seed)]=dict(initial_sha256=sha(initial),lengths_archive=path.name,lengths_sha256=sha(path),checks=checks,broad_first48_actual_length_counts=coverage,baseline_curve=curve(model,records,tensors,full),reference_baseline_report_sha256=sha(R/'feedback-v347-preparation.json'));print('PREPARED',seed,checks,'COVERAGE',coverage,flush=True)
 write(R/'authentic-lengths-v350-preparation.json',dict(complete=True,optimizer_updates=0,protocol_sha256=sha(R/'authentic-lengths-v350-protocol.json'),seeds=result,scope='New views of reused development positions, not fresh heldout works. No new source pieces or synthetic prefixes.',installed=False))
if __name__=='__main__':main()
