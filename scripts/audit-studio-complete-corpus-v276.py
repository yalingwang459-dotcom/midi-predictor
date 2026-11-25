"""Frozen endpoints on all admitted real repetition contexts, no new updates."""
import json,gzip,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import runtime_window_notes,midi_note_history
from training.studio_task_learning import sha

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-complete-corpus-v276-repeat-audit.json';assert not rp.exists(),'Frozen audit'
 p=json.loads((ROOT/'training/reports/studio-lieder-v276-protocol.json').read_text());r=json.loads((ROOT/'training/reports/studio-lieder-v276.json').read_text());v=p['vocab'];contexts=[];prepared=[];histories=[]
 for cohort,path in [('old_vocal','studio-expanded-v268/candidate-segments.json.gz'),('added_vocal','studio-corpus-v276/admitted-new-segments.json.gz')]:
  lines=json.loads(gzip.decompress((ROOT/'training/research-archives'/path).read_bytes()))
  for li,line in enumerate(lines):
   ps=[n['pitch'] for n in line['notes']]
   for i in range(3,len(ps)-1):
    if len(set(ps[i-3:i+1]))!=1:continue
    ns,_=runtime_window_notes(line['notes'],i,16,line['meter']);h=midi_note_history(ns,line['meter']);prepared.append(prepare_history(h));histories.append(h);contexts.append(dict(cohort=cohort,line=li,position=i,kind='repeat_continue' if ps[i+1]==ps[i] else 'repeat_exit',target_interval=ps[i+1]-ps[i]))
 assert len(contexts)==181;out=[];maxerror=0.
 for run in r['runs']:
  path=ROOT/f"training/research-archives/studio-lieder-v276/{run['arm']}-{run['seed']}-1024.pt";assert sha(path)==run['checkpoint_sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval()
  with torch.inference_mode():
   z=query_histories(m,prepared)[0];pred=z.argmax(-1)-127;prob=z.softmax(-1);ds=[]
   for c,h,y,ps in zip(contexts,histories,pred,prob):
    _,native=m.cache_init(h);err=float((native[0][0].softmax(-1)-ps).abs().max());maxerror=max(maxerror,err);assert err<2e-5 and int(native[0][0].argmax())-127==int(y);ds.append(dict(**c,predicted_interval=int(y),repeat_probability=float(ps[127])))
  groups={}
  for cohort in ('old_vocal','added_vocal'):
   selected=[d for d in ds if d['cohort']==cohort];groups[cohort]=dict(exits=sum(d['kind']=='repeat_exit' for d in selected),continues=sum(d['kind']=='repeat_continue' for d in selected),exit_exact=sum(d['kind']=='repeat_exit' and d['target_interval']==d['predicted_interval'] for d in selected),exit_wrongly_same=sum(d['kind']=='repeat_exit' and d['predicted_interval']==0 for d in selected),continue_exact=sum(d['kind']=='repeat_continue' and d['predicted_interval']==0 for d in selected))
  out.append(dict(seed=run['seed'],arm=run['arm'],checkpoint_sha256=sha(path),cohorts=groups,decisions=ds));print(run['seed'],run['arm'],groups,flush=True)
 rp.write_text(json.dumps(dict(context_length=16,contexts=contexts,runs=out,native_queries_verified=724,maximum_native_probability_error=maxerror,optimizer_updates=0,scope='TRAINsource fidelity only, fixed source gate fromv276protocol, not aesthetic or generalization proof.'),indent=2)+'\n')
if __name__=='__main__':main()
