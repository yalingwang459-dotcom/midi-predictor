"""Fresh small complete-note model; separate capacity probe and fixed candidate budget."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('prior',ROOT/'scripts/train-rehearsal-v320.py');prior=importlib.util.module_from_spec(sp);sp.loader.exec_module(prior)
from training.macro_note_model_v324 import MacroNoteModel,load_data,encode_batch,loss_batch,metrics
CACHE=Path('/workspace/pretrained-model-cache/macro-note-v324')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def setup():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(4);prep=json.loads((ROOT/'training/reports/macro-notes-v323-preparation.json').read_text());assert sha(ROOT/'training/research-archives/macro-notes-v323/rows.json.gz')==prep['dataset_sha256'];records,vocab,tensors=load_data(ROOT);lookup={(r['metadata']['domain'],r['metadata']['source_row'],r['metadata']['requested_length']):i for i,r in enumerate(records)};return records,vocab,tensors,lookup

def checkpoint(model,opt,stem,step,losses,protocol_sha):
 CACHE.mkdir(exist_ok=True);weight=CACHE/(stem+'.safetensors');state=CACHE/(stem+'-optimizer.pt');tmp=Path(str(weight)+'.tmp');save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(tmp));tmp.replace(weight);tmp=Path(str(state)+'.tmp');torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step,losses=losses,protocol_sha256=protocol_sha),tmp);tmp.replace(state);info=dict(step=step,weights=str(weight),weight_sha256=sha(weight),optimizer=str(state),optimizer_sha256=sha(state),protocol_sha256=protocol_sha);meta=CACHE/(stem+'.json');tmp=Path(str(meta)+'.tmp');tmp.write_text(json.dumps(info,indent=2)+'\n');tmp.replace(meta);return info

def evaluate(model,records,tensors):
 out={}
 for domain in ('old','new'):
  out[domain]={}
  for length in (1,2,3,4,8,16):
   ids=[i for i,r in enumerate(records) if r['metadata']['split']=='development' and r['metadata']['domain']==domain and r['metadata']['requested_length']==length];summary=metrics(model,tensors,ids);summary['cohorts']={}
   for kind in ('background','repeat_continue','repeat_exit'):
    selected=[i for i in ids if records[i]['metadata']['source_fullhistory_kind']==kind]
    if selected:summary['cohorts'][kind]=metrics(model,tensors,selected)
   out[domain][str(length)]=summary
 return out

def main():
 records,vocab,tensors,lookup=setup();probe=json.loads((ROOT/'training/reports/trainability-v319-protocol.json').read_text())['selection'];probe_ids=[lookup[e['domain'],e['row'],16] for e in probe];assert len(probe_ids)==96 and all(records[i]['metadata']['split']=='train' for i in probe_ids);draws={}
 pools={d:sorted({r['metadata']['source_row'] for r in records if r['metadata']['split']=='train' and r['metadata']['domain']==d}) for d in ('old','new')}
 for seed in (17,29):
  streams={d:prior.prev.prior.Stream(pools[d],seed+100*j) for j,d in enumerate(pools)};ls={d:prior.prev.prior.Stream([1,2,3,4,8,16],seed+1000+100*j) for j,d in enumerate(pools)};draws[str(seed)]=[[lookup[d,row,l] for d in ('old','new') for row,l in zip(streams[d].draw(36),ls[d].draw(36))] for _ in range(2000)]
 tp=ROOT/'training/reports/macro-model-v324-draws.json'
 if tp.exists():assert json.loads(tp.read_text())==draws
 else:tp.write_text(json.dumps(draws,separators=(',',':'))+'\n')
 protocol=dict(date='2026-11-26',architecture='FreshGRU2x128,absolute-pitch/observed-interval/continuous-quarter-rhythm/velocity/positioninputs;128pitch,18positive-duration,11nonnegative-wait,255intervalaux outputs. NoNotochordweights.',candidate_seeds=[17,29],candidate_updates_each=2000,batch=72,lr=.0003,loss='pitchCE+.25(durationCE+coveredwaitCE+intervalAuxCE). RhythmteacherforcingPthenD;pitchonlypast. TRAINallrhythmlabelscovered;DEVoneunseenwaitpreserved,coverageNLLreportednotfullNLL.',probe=dict(seed=0,updates=1000,lr=.001,ids=probe_ids,purpose='96TRAINcapacityonly,notcandidate',minimum_pitch_correct_to_start_candidates=90),model_sha256=sha(ROOT/'training/macro_note_model_v324.py'),implementation_sha256=sha(Path(__file__)),dataset_sha256=sha(ROOT/'training/research-archives/macro-notes-v323/rows.json.gz'),draws_sha256=sha(tp),scope='Limitedrepresentationtrialonexistingmixedvocal/duetroles;notcertifiedsolorepertoire/freshfinaltest. NoDEVselection. Modelinputlast16notesbydeclaredarchitecture;notapatchtooldmodel.',native='All128pitches,learnedpositiveTRAINduration/nonnegativewaitclasses,velocitycopiedlast;no caps/rerolls/pitchcorrection. LocalCPUarchitectureunmeasuredonMac.',installed=False)
 pp=ROOT/'training/reports/macro-model-v324-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 ph=sha(pp);results=[]
 for label,seed,steps,lr in [('diagnostic',0,1000,.001),('candidate17',17,2000,.0003),('candidate29',29,2000,.0003)]:
  torch.manual_seed(seed);model=MacroNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']));opt=torch.optim.AdamW(model.parameters(),lr=lr);losses=[];checkpoints=[];start=0
  for step in range(400,steps+1,400):
   meta=CACHE/f'{label}-step{step:04}.json'
   if meta.exists():checkpoints.append(json.loads(meta.read_text()))
  if checkpoints:
   cp=checkpoints[-1];assert cp['protocol_sha256']==ph and sha(Path(cp['weights']))==cp['weight_sha256'] and sha(Path(cp['optimizer']))==cp['optimizer_sha256'];model.load_state_dict(load_file(cp['weights']),strict=True);saved=torch.load(cp['optimizer'],map_location='cpu',weights_only=True);opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);start=saved['step'];losses=saved['losses']
  for step in range(start,steps):
   model.train();ids=probe_ids if label=='diagnostic' else draws[str(seed)][step];opt.zero_grad(set_to_none=True);loss=loss_batch(model,tensors,ids);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
   if (step+1)%100==0:print('TRAIN',label,step+1,losses[-1],flush=True)
   if (step+1)%400==0 or step+1==steps:checkpoints.append(checkpoint(model,opt,f'{label}-step{step+1:04}',step+1,losses,ph))
  probe_score=metrics(model,tensors,probe_ids);run=dict(label=label,seed=seed,updates=steps,losses=losses,checkpoints=checkpoints,parameters=sum(p.numel() for p in model.parameters()),probe_score=probe_score)
  if label=='diagnostic':
   assert probe_score['correct']>=90,'Capacity test failed; no candidate training started';run['scope']='Memorizationdiagnosticonly,notquality/deployment.'
  else:run['development']=evaluate(model,records,tensors)
  results.append(run);(ROOT/f'training/reports/macro-model-v324-{label}.json').write_text(json.dumps(run,indent=2)+'\n');print('DONE',label,flush=True)
 out=dict(complete=True,actual_diagnostic_updates=1000,actual_candidate_updates=4000,results=results,native_evaluation_pending=True,installed=False,musicality_verified=False)
 (ROOT/'training/reports/macro-model-v324-training.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
