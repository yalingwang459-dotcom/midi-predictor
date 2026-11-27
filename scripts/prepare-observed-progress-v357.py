"""Neutral initialization plus genuine observed-window progress support audit."""
import collections,gzip,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('prior',ROOT/'scripts/train-added-lengths-v354.py');prior=importlib.util.module_from_spec(sp);sp.loader.exec_module(prior)
e=prior.e;t=prior.t;R=prior.R;A=ROOT/'training/research-archives/observed-progress-v357';C=Path('/workspace/pretrained-model-cache/observed-progress-v357');sha=prior.p.sha;write=prior.p.write
from training.observed_progress_v357 import ProgressNoteModel,array_progress,history_progress
from training.relative_note_model_v329 import logits
from training.macro_note_model_v324 import note_arrays

def make(vocab,state,enabled):
 model=ProgressNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']),enabled)
 if 'progress.weight' not in state:state={**state,'progress.weight':torch.zeros_like(model.progress.weight)}
 model.load_state_dict(state,strict=True);return model

def main():
 records,vocab,tensors,old_count,*_=e.setup();A.mkdir(exist_ok=True);C.mkdir(exist_ok=True);protocol=dict(date='2026-11-27',implementation_sha256=sha(Path(__file__)),model_sha256=sha(ROOT/'training/observed_progress_v357.py'),parents={str(seed):sha(R/f'added-lengths-v354-sparse-{seed}.json') for seed in (17,29)},design='Same current354sparse parent perseed, add512zero weights projecting2observedprogressfeatures into final GRUstate. Controlzeroesfeatures, treatmentuseslog1p(consecutive samepitch count),log1p(elapsedquarterswithinrun). Source queries derive only from supplied view; runtime may use complete actual past. No target/work/class input, thresholds, forbiddenpitches or inference repair.',prior='Related run-cuev255 and progressv204 failed in older representations; this revisits explicit progress in current complete-note model, not a novel cure. Native uncapped counts beyond16 differ from source windows and can be outsideTRAINsupport;64note stress required. Repeated-state persistence is distinct from onset/general musicality.',frozen_before_candidate_training=True,installed=False)
 e.c.t.b.t.role.freeze(R/'observed-progress-v357-protocol.json',protocol);results={}
 train=[i for i,r in enumerate(records) if r['metadata']['split']=='train'];support=collections.Counter();maximum=0
 for start in range(0,len(train),256):
  ids=train[start:start+256];z=array_progress(tensors['pitch'][ids],tensors['numeric'][ids],tensors['lengths'][ids]);counts=torch.expm1(z[:,0]).round().long().tolist();support.update(counts);maximum=max(maximum,max(counts))
 for seed in (17,29):
  report=json.loads((R/f'added-lengths-v354-sparse-{seed}.json').read_text());path=prior.A/report['archive'];assert sha(path)==report['archive_sha256']
  with tarfile.open(path) as tf:state=load(tf.extractfile('model.safetensors').read())
  parent=t.make(vocab,state);model=make(vocab,state,True);initial=C/f'seed{seed}-initial.safetensors';save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(initial));assert int(torch.count_nonzero(model.progress.weight))==0;parent.eval();model.eval();delta=0.
  with torch.inference_mode():
   for start in range(0,len(records),512):
    ids=list(range(start,min(start+512,len(records))));a=logits(parent,tensors,ids)[1];b=logits(model,tensors,ids)[1];assert torch.equal(a,b);delta=max(delta,float((a-b).abs().max()))
  results[str(seed)]=dict(initial_sha256=sha(initial),parent_report_sha256=sha(R/f'added-lengths-v354-sparse-{seed}.json'),all_existing_source_pitch_logits_bit_exact=True,source_queries=len(records),max_initial_pitch_logit_delta=delta);print('NEUTRAL_VERIFIED',seed,flush=True)
 write(R/'observed-progress-v357-preparation.json',dict(complete=True,optimizer_updates=0,protocol_sha256=sha(R/'observed-progress-v357-protocol.json'),seeds=results,TRAIN_observed_view_run_count_histogram=support,TRAIN_max_observed_run=maximum,scope='No synthesizedlongrunlabels. Longernativecounts are extrapolation, not provenlearnable music. Source and native progress computed from their actual observed histories.',installed=False))
if __name__=='__main__':main()
