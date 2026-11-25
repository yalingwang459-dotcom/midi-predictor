"""Restore all sanity endpoints, source alias ceilings, native parity and frozen parts."""
import json,gzip,tarfile,io,sys,importlib.util,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha
from training.relative_midi_model import RelativeMidiModel
from training.midi_observation import runtime_window_notes,midi_note_history
from training.batched_midi_queries import prepare_history,query_histories
s=importlib.util.spec_from_file_location('v277',ROOT/'scripts/sanity-studio-repeat-fit-v277.py');helper=importlib.util.module_from_spec(s);s.loader.exec_module(helper)
def main():
 torch.set_num_threads(1);r=json.loads((ROOT/'training/reports/studio-repeat-fit-v277.json').read_text());pp=ROOT/'training/reports/studio-repeat-fit-v277-protocol.json';p=json.loads(pp.read_text());assert sha(pp)==r['protocol_sha256'];v=p['vocab'];folder=ROOT/'training/research-archives/studio-repeat-fit-v277';archive=folder/'recoverable-v277.tar.gz';assert sha(archive)==r['archive_sha256'];old=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz').read_bytes()));new=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz').read_bytes()));pools={'old':old,'new':new};prepared=[];histories=[];groups=defaultdict(list)
 for c in p['contexts']:
  l=pools[c['cohort']][c['line']];i=c['position'];ps=[n['pitch'] for n in l['notes']];assert len(set(ps[i-3:i+1]))==1 and c['target_interval']==ps[i+1]-ps[i];ns,_=runtime_window_notes(l['notes'],i,16,l['meter']);h=midi_note_history(ns,l['meter']);q=prepare_history(h);assert helper.semantic_key(q)==c['input_sha256'];groups[c['input_sha256']].append(len(prepared));prepared.append(q);histories.append(h)
 targets=[c['target_interval'] for c in p['contexts']];ceiling=sum(max(Counter(targets[i] for i in ids).values()) for ids in groups.values())/181;assert ceiling==p['empirical_pitch_fit_ceiling'];maxerror=0.;native_queries=0;summaries=[]
 with tarfile.open(archive) as t:
  parents={seed:torch.load(io.BytesIO(t.extractfile(f'parent-{seed}.pt').read()),weights_only=False)['model'] for seed in p['parents']}
  for seed,digest in p['parents'].items():assert hashlib.sha256(t.extractfile(f'parent-{seed}.pt').read()).hexdigest()==digest
  for run in r['runs']:
   seed,arm=run['seed'],run['arm'];raw=t.extractfile(f'{arm}-{seed}-256.pt').read();assert hashlib.sha256(raw).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(raw),weights_only=False);assert ck['updates']==256 and ck['protocol_sha256']==r['protocol_sha256'];assert all(int(s['step'])==256 for s in ck['optimizer']['state'].values())
   for name,value in ck['model'].items():
    frozen=not name.startswith('heads.0.') if arm=='pitch_head_only' else name.startswith('heads.') and not name.startswith('heads.0.')
    if frozen:assert torch.equal(value,parents[str(seed)][name]),name
   m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(ck['model']);m.eval()
   with torch.inference_mode():
    z=query_histories(m,prepared)[0];probs=z.softmax(-1);pred=z.argmax(-1)-127
    for h,prob,y in zip(histories,probs,pred):
     _,native=m.cache_init(h);err=float((native[0][0].softmax(-1)-prob).abs().max());assert err<2e-5 and int(native[0][0].argmax())-127==int(y);maxerror=max(maxerror,err);native_queries+=1
    for ids in groups.values():assert len({int(pred[i]) for i in ids})==1
    for i,d in enumerate(run['final']['decisions']):assert d['target']==targets[i] and d['predicted']==int(pred[i])
   summaries.append(dict(seed=seed,arm=arm,pitch_accuracy=run['final']['pitch_accuracy'],exit_exact=run['final']['exit_exact'],exit_wrongly_same=run['final']['exit_wrongly_same'],continued_exact=run['final']['continued_exact'],complete24=sum(s['complete24'] for s in run['sketches']),same8=sum(s['same8'] for s in run['sketches']),alternating8=sum(s['alternating8'] for s in run['sketches']),direction12=sum(s['same_direction12'] for s in run['sketches'])))
 assert native_queries==724 and r['actual_new_optimizer_updates']==1024;out=dict(complete=True,actual_optimizer_updates_verified=1024,all4finals_and2parents_recoverable=True,frozen_parameter_sets_verified=True,source_contexts_verified=181,exact_semantic_groups=len(groups),empirical_pitch_fit_ceiling=ceiling,native_queries_verified=native_queries,maximum_native_probability_error=maxerror,summaries=summaries,production_candidate=False,music_quality_verified=False)
 (ROOT/'training/reports/studio-repeat-fit-v277-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
