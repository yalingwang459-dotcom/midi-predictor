#!/usr/bin/env python3
"""All fixed finals: original raw rolls and predeclared shifted-source diagnostic."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,evaluate,batch,rollout
from training.relative_written_attack import masked_heads
from training.source_transposition import transpose_batch

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def module(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);fresh=module('fresh113','scripts/evaluate-future-attacks-v113.py');rows,roster,views,timings,states=fresh.prepare();train=module('train118','scripts/train-source-transposition-v118.py');file=ROOT/'training/reports/source-transposition-v118-training.json';r=json.loads(file.read_text());assert r['complete'];p=r['protocol']['base_protocol'];ds,ws=p['durations'],p['waits'];dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};ep=ROOT/'training/reports/source-transposition-v118-evaluation-protocol.json';evaluation_protocol=json.loads(ep.read_text());assert evaluation_protocol['training_protocol_sha256']==sha(ROOT/'training/reports/source-transposition-v118-protocol.json');offsets=evaluation_protocol['offsets'];results=[]
 for arm in r['results']:
  path=ROOT/arm['weight_path'];assert sha(path)==arm['weight_sha256'];m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(load_file(str(path)));m.eval();source=evaluate(m,rows,list(range(len(rows))),views,dv,wv);raw=[dict(roster_index=k,**rollout(m,rows[a['record_index']],timings[a['record_index']],states[a['record_index']],ds,ws,True,96)) for k,a in enumerate(roster)];short=[dict(roster_index=c['roster_index'],events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None,same24=any(len({e['pitch'] for e in c['events'][i:i+24]})==1 for i in range(max(0,min(32,len(c['events']))-23)))) for c in raw];shifted=[];reference=[]
  with torch.no_grad():
   for shift in offsets:
    modes=[];targets=[]
    for start in range(0,len(rows),128):
     ids=list(range(start,min(start+128,len(rows))));x,n,y,anchors=batch(rows,ids,views,dv,wv);x,anchors=transpose_batch(x,anchors,[shift]*len(ids));assert (((anchors+y[:,0]-127)>=0)&((anchors+y[:,0]-127)<=127)).all();z=masked_heads(m,x,n,anchors,'relative')[0];modes.extend(z.argmax(-1).tolist());targets.extend(y[:,0].tolist())
    shifted.append(dict(shift=shift,n=len(rows),pitch_accuracy=sum(a==b for a,b in zip(modes,targets))/len(rows),repeat_mode_fraction=sum(x==127 for x in modes)/len(rows),modes=modes));
   reference=next(x['modes'] for x in shifted if x['shift']==0);assert next(x['pitch_accuracy'] for x in shifted if x['shift']==0)==source['pitch_accuracy']
   for item in shifted:item['same_relative_mode_as_original_fraction']=sum(a==b for a,b in zip(reference,item['modes']))/len(rows)
  assert sha(path)==arm['weight_sha256'];result=dict(seed=arm['seed'],variant=arm['variant'],source_metrics=source,summary96=train.stats(raw),summary32=train.stats(short),cases96=raw,cases32=short,shifted_sources=shifted);results.append(result);print(arm['seed'],arm['variant'],result['summary96'],flush=True);print('SHIFTED',[(s['shift'],round(s['pitch_accuracy'],4),round(s['same_relative_mode_as_original_fraction'],4)) for s in shifted],flush=True)
 (ROOT/'training/reports/source-transposition-v118-regression.json').write_text(json.dumps(dict(training_report_sha256=sha(file),evaluation_protocol_sha256=sha(ep),predeclared_offsets=offsets,results=results,optimizer_updates=0,music_quality_verified=False,installed=False,limits='v112is reused regression; shifted copies are derived versions of same heldout works, not new pieces or authentic published transpositions. All five offsets/all rows retained. Only original-key prefixes have raw32/96rollouts; shifted diagnostic is source-fed next-note agreement/equivariance, not transposed rollout musicality. Uniform register shifts do not universally preserve instrument tessitura or perceived style.'),indent=2)+'\n')
if __name__=='__main__':main()
