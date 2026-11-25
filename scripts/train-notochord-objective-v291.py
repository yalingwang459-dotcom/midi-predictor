"""Finite pitch-projection adaptation; frozen teacher-forced features, no promotion."""
import contextlib,gzip,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
import torch,numpy as np
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1);cache=Path('/workspace/pretrained-model-cache/notochord-v282');fp=cache/'v289-source-features.safetensors';baseline=json.loads((ROOT/'training/reports/notochord-v289-source-baseline.json').read_text());assert sha(fp)==baseline['features_sha256'];f=load_file(str(fp));records=baseline['decisions'];assert f['row_ids'].tolist()==[d['row'] for d in records];features=f['features'];targets=f['targets'];pools={k:[i for i,d in enumerate(records) if d['split']=='train' and d['kind']==k] for k in ('repeat_continue','repeat_exit','background')}
 protocol=dict(arms=['ce_control','ce_plus_repeat'],auxiliary_weight=0.5,seeds=[17,29],updates_per_seed=64,batch_size=48,draws_per_update=dict(repeat_continue=12,repeat_exit=12,background=24),learning_rate=0.0001,optimizer='AdamW defaults, clip_grad_norm1',feature_sha256=sha(fp),baseline_sha256=sha(ROOT/'training/reports/notochord-v289-source-baseline.json'),train_row_ids={k:[records[i]['row'] for i in v] for k,v in pools.items()},design='Only pitch projection trained with conditional source CE; backbone, embeddings, rhythm and shared projection frozen. GOLD target time/velocity in frozen features, not raw native prediction. Fixed final step, no best checkpoint selection. Matched CE control versus CE+0.5 binary aggregate repeat/exit loss on24repeat rows per batch; same data, exact row draws, native decoding and64updates. No inference gate; inference probability mass remains learned. Source still reused vocal material, not broad instrumental retraining.',validation='All frozen v289 source rows evaluated, no validation gradients; original v282 native fixtures compared after training, no decoding changes.',installed=False)
 (ROOT/'training/reports/notochord-v291-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');obj,_=loader.safe_checkpoint();source=loader.core_module();results=[]
 for arm in ('ce_control','ce_plus_repeat'):
  for seed in protocol['seeds']:
   torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval()
   for param in m.parameters():param.requires_grad_(False)
   head=m.projection('p')
   for param in head.parameters():param.requires_grad_(True)
   opt=torch.optim.AdamW(head.parameters(),lr=protocol['learning_rate']);rng=random.Random(seed);losses=[];draws=[]
   for step in range(64):
    ids=[]
    for kind,count in protocol['draws_per_update'].items():ids.extend(rng.choices(pools[kind],k=count))
    draws.append([records[i]['row'] for i in ids]);opt.zero_grad(set_to_none=True);logits=head(features[ids]);loss=torch.nn.functional.cross_entropy(logits,targets[ids]);
    if arm=='ce_plus_repeat':
     previous=torch.tensor([records[i]['previous'] for i in ids[:24]]);repeat_logits=logits[:24].gather(1,previous[:,None]).flatten();others=logits[:24].clone();others.scatter_(1,previous[:,None],-torch.inf);binary_logits=repeat_logits-others.logsumexp(-1);labels=torch.tensor([float(records[i]['kind']=='repeat_continue') for i in ids[:24]]);loss=loss+0.5*torch.nn.functional.binary_cross_entropy_with_logits(binary_logits,labels)
    loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step();losses.append(float(loss.detach()))
   assert all(not p.requires_grad for name,p in m.named_parameters() if not name.startswith('projections.1.'))
   with torch.inference_mode():
    logits=head(features);lp=logits.log_softmax(-1);pred=logits.argmax(-1);summaries=[]
    for split in ('train','validation'):
     for kind in pools:
      ids=[i for i,d in enumerate(records) if d['split']==split and d['kind']==kind];summaries.append(dict(split=split,kind=kind,count=len(ids),conditional_top1=float((pred[ids]==targets[ids]).float().mean()),target_nll=float(-lp[ids,targets[ids]].mean()),wrong_same_exits=sum(kind=='repeat_exit' and int(pred[i])==records[i]['previous'] for i in ids)))
   changed=[k for k,v in m.state_dict().items() if not torch.equal(v,obj['model_state'][k])];assert changed and all(k.startswith('projections.1.') for k in changed)
   hp=cache/f'v291-{arm}-seed{seed}-pitch-head.safetensors';save_file({k:v.detach().contiguous() for k,v in head.state_dict().items()},str(hp));op=cache/f'v291-{arm}-seed{seed}-optimizer.pt';torch.save(dict(optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),sampler_rng=rng.getstate(),updates=64),op)
   traces=json.loads(gzip.decompress((ROOT/'training/research-archives/notochord-v282/traces.json.gz').read_bytes()));cases=json.loads((ROOT/'training/reports/notochord-v282-benchmark-protocol.json').read_text())['cases'];cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);native=[]
   from training.notochord_event_prefix import encode_event_prefix
   from training.studio_task_learning import flags
   with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
    for old in traces:
     if old['case'] not in (10,12):continue
     events=encode_event_prefix(cases[old['case']]['prefix'],len(cases[old['case']]['prefix'])-1,80)['events'];m.reset()
     for e in events:m.feed(**e)
     torch.manual_seed(old['actual_sampling_seed']);np.random.seed(old['actual_sampling_seed']);random.seed(old['actual_sampling_seed']);pairs=[];stop=None
     try:
      for i in range(24):
       on=m.sample(cons=cons,order='vtip',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='vtip',predict_end=True).as_dict();m.feed(**off);assert on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off))
     except Exception as e:stop=type(e).__name__+': '+str(e)
     native.append(dict(case=old['case'],stream=old['base_sampling_seed'],pairs=pairs,stop=stop,flags=flags([p['on']['pitch'] for p in pairs]),parent_flags=old['flags']))
   results.append(dict(arm=arm,seed=seed,updates=64,head_sha256=sha(hp),optimizer_sha256=sha(op),checkpoint_backup='External cache only; not Git-backed or commercially cleared',changed_state_keys=changed,losses=losses,training_row_draws=draws,source=summaries,native_four_fixture_diagnostics=native));print('SEED',seed,json.dumps(summaries),flush=True)
 out=dict(complete=True,optimizer_updates=256,results=results,scope='Expanded-background frozen-feature pitch-head experiment; conditional source metrics are not raw quality. Four native trajectories per trained head, not full76baseline. No checkpoint/seed selection; no promotion.',installed=False,music_quality_verified=False)
 (ROOT/'training/reports/notochord-v291-adaptation.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
