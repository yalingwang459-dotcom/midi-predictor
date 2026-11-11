#!/usr/bin/env python3
"""Verify actual original-decoder tensors and independently count TRAIN suffixes."""
import gzip,hashlib,importlib.util,json,struct,sys
from collections import defaultdict
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,rollout
from training.causal_trace_contexts import causal_contexts

def sha(b):return hashlib.sha256(b).hexdigest()
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);manifest=json.loads((ROOT/'training/reports/residual-contexts-v126-archive.json').read_text());raw=gzip.decompress((ROOT/manifest['archive_path']).read_bytes());assert sha(raw)==manifest['uncompressed_sha256'];r=json.loads(raw);pf=ROOT/'training/reports/residual-contexts-v126-protocol.json';p=json.loads(pf.read_text());assert sha(pf.read_bytes())==r['protocol_sha256']==manifest['protocol_sha256'];t=mod('setup_verify126','scripts/train-complete-expansion-v121.py');rows,old,horn,_,new,views,_,_,_,_,_,ds,ws,hashes=t.setup();ids=old+horn+new;assert len(ids)==21933 and p['source_hashes']==hashes;pool=set()
 for i in old:
  pitches=[a['pitch'] for a in rows[i]['observed'] if a['pitch'] is not None];run=0
  for value in reversed(pitches):
   if value!=pitches[-1]:break
   run+=1
  if run>=3:pool.add(i)
 fresh=mod('fresh_verify126','scripts/evaluate-future-attacks-v113.py');fr,roster,fv,ft,fs=fresh.prepare();training=ROOT/'training/reports/repeat-replay-v125-training.json';assert sha(training.read_bytes())==p['training_report_sha256'];prior=json.loads(training.read_text());assert len(r['results'])==len(prior['results'])==len(p['models'])==4;requests={};full_requests={};source_predictions=0;native_conditionals=0
 def token(matrix,length,columns):return length,columns,sha(matrix[-length:,:columns].contiguous().numpy().tobytes())
 for arm,source,modelinfo in zip(r['results'],prior['results'],p['models']):
  assert (arm['seed'],arm['variant'])==(source['seed'],source['variant'])==(modelinfo['seed'],modelinfo['variant']);assert len(arm['cases'])==30;file=ROOT/modelinfo['weight_path'];assert sha(file.read_bytes())==modelinfo['weight_sha256'];model=RegisterWrittenModel(len(ds),len(ws));model.load_state_dict(load_file(str(file)));model.eval()
  with torch.no_grad():
   for k,(case,a,stored) in enumerate(zip(arm['cases'],roster,source['curve'][-1]['cases96'])):
    assert case['roster_index']==k;events=stored['events'];rebuilt=list(causal_contexts(fr[a['record_index']],ft[a['record_index']],fs[a['record_index']],events));at=0
    def pre_hook(_,args):
     nonlocal at,native_conditionals
     x,lengths=args;view=torch.tensor(rebuilt[at][0]);assert torch.equal(x[0,:int(lengths[0])],view);d=case['steps'][at];anchor=fr[a['record_index']]['observed'][-1]['pitch'] if at==0 else events[at-1]['pitch'];full=sha(struct.pack('<I',len(view))+view.numpy().tobytes()+struct.pack('<i',anchor));assert full==d['input_sha256'];full_requests[full]=d['full_input_support']
     for length in p['suffix_lengths']:
      for columns in [9,8,3]:
       if len(view)>=length:
        q=token(view,length,columns);stored_support=d['suffix_support'][f'{length}:{columns}']
        if q in requests:assert requests[q]==stored_support
        requests[q]=stored_support
     native_conditionals+=1
    def post_hook(_,args,heads):
     nonlocal at
     d=case['steps'][at];anchor=fr[a['record_index']]['observed'][-1]['pitch'] if at==0 else events[at-1]['pitch'];cl=torch.arange(255);z=heads[0][0].masked_fill((anchor+cl-127<0)|(anchor+cl-127>127),-1e9);prob=z.softmax(-1);nonrepeat=z.clone();nonrepeat[127]=-1e9;best=int(nonrepeat.argmax());assert int(z.argmax())-127==d['mode_delta'];assert abs(float(prob[127])-d['repeat_probability'])<1e-5 and abs(float(prob[best])-d['best_nonrepeat_probability'])<1e-5 and best-127==d['best_nonrepeat_delta'];at+=1
    h=model.register_forward_pre_hook(pre_hook);g=model.register_forward_hook(post_hook);i=a['record_index'];native=rollout(model,fr[i],ft[i],fs[i],ds,ws,True,96);h.remove();g.remove();assert native['events']==events and native['stopped']==stored['stopped'] and at==96
    ps=[e['pitch'] for e in events];first=None
    for start in range(len(ps)-23):
     if len(set(ps[start:start+24]))==1:first=dict(start_step=start+1,confirmed_step=start+24,pitch=ps[start]);break
    assert first==case['same24'];chain=sorted((row['source_target_event_index'],j) for j,row in enumerate(fr) if row['source_line']==a['line'] and row['source_target_event_index']>=a['source_target_event_index'])[:32];assert [j for _,j in chain]==[d['record_index'] for d in case['source_fed32']]
    for (_,j),d in zip(chain,case['source_fed32']):
     row=fr[j];anchor=row['observed'][-1]['pitch'];z=model(torch.tensor([fv[j]]),torch.tensor([len(fv[j])]))[0][0];cl=torch.arange(255);z=z.masked_fill((anchor+cl-127<0)|(anchor+cl-127>127),-1e9);assert anchor+int(z.argmax())-127==d['mode_pitch'] and row['target']['pitch']==d['target_pitch'];assert abs(float(z.softmax(-1)[127])-d['repeat_probability'])<1e-5;source_predictions+=1
  assert sha(file.read_bytes())==modelinfo['weight_sha256'];print('VERIFIED MODEL',arm['seed'],arm['variant'],flush=True)
 counted={q:dict(positions=0,target_repeat=0,target_exit=0,target_pool_positions=0) for q in requests};full_counted={q:dict(positions=0,target_repeat=0,target_exit=0) for q in full_requests}
 for i in ids:
  view=torch.tensor(views[i],dtype=torch.float32);anchor=rows[i]['observed'][-1]['pitch'];label='target_repeat' if rows[i]['target']['pitch']==anchor else 'target_exit';full=sha(struct.pack('<I',len(view))+view.numpy().tobytes()+struct.pack('<i',anchor))
  if full in full_counted:full_counted[full]['positions']+=1;full_counted[full][label]+=1
  for length in p['suffix_lengths']:
   for columns in [9,8,3]:
    if len(view)<length:continue
    q=token(view,length,columns)
    if q in counted:counted[q]['positions']+=1;counted[q][label]+=1;counted[q]['target_pool_positions']+=i in pool
 assert counted==requests and full_counted==full_requests
 (ROOT/'training/reports/residual-contexts-v126-verification.json').write_text(json.dumps(dict(all_checks_passed=True,archive_uncompressed_sha256=sha(raw),original_decoder96_cold_replays=120,original_decoder_input_tensors_and_conditionals=native_conditionals,source_fed_predictions=source_predictions,independent_train_suffix_counts=True,optimizer_updates=0,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
