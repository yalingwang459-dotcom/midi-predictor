"""Matched uniform source corpus trial; personal research, no inference repairs."""
import contextlib,gzip,hashlib,importlib.util,io,json,random,sys
from pathlib import Path
import numpy as np,torch
from safetensors.torch import load_file,save_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('loader',ROOT/'scripts/probe-notochord-load-v282.py');loader=importlib.util.module_from_spec(s);s.loader.exec_module(loader)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summarize(lp,targets,records,ids):
 pred=lp.argmax(-1);out=[]
 for kind in ('background','repeat_continue','repeat_exit'):
  selected=[i for i in ids if records[i]['kind']==kind]
  if not selected:continue
  out.append(dict(kind=kind,n=len(selected),correct=int((pred[selected]==targets[selected]).sum()),mean_nll=float(-lp[selected,targets[selected]].mean()),wrong_same=sum(int(pred[i])==records[i]['previous'] for i in selected) if kind=='repeat_exit' else None))
 return out

def main():
 torch.set_num_threads(1);cache=Path('/workspace/pretrained-model-cache/notochord-v282');datasets={}
 for label,version,trainlabel,devlabel in [('vocal',289,'train','validation'),('instrumental',298,'train_Torinesi','development_Rieding')]:
  reportpath=ROOT/f'training/reports/notochord-v{version}-source-baseline.json';base=json.loads(reportpath.read_text());fp=cache/f'v{version}-source-features.safetensors';assert sha(fp)==base['features_sha256'];data=load_file(str(fp));records=base['decisions'];assert data['row_ids'].tolist()==[r['row'] for r in records];datasets[label]=dict(features=data['features'],targets=data['targets'],records=records,train=[i for i,r in enumerate(records) if r['split']==trainlabel],development=[i for i,r in enumerate(records) if r['split']==devlabel],features_sha256=sha(fp))
 assert len(datasets['vocal']['train'])==4774 and len(datasets['instrumental']['train'])==4541
 admission=json.loads((ROOT/'training/reports/instrument-adaptation-v297-verification.json').read_text());assert admission['complete'];protocol=dict(date='2026-11-26',samplers=['replacement','complete_permutation'],arms=['vocal','instrumental'],seeds=[17,29],updates_per_run=200,batch_size=48,learning_rate=1e-4,loss='Pitch CE only; paired replacement vs complete shuffled-permutation schedules, NO repetition-class oversampling.',optimizer='AdamW defaults, clip1, model.eval',design='Same original parent, frozen context features and pitch projection only. Corpus domain is experimental factor. Both domains normalized to piano1/80BPM, original source pitch/rhythm untouched. Source CE conditional on GOLD target time/velocity; source evaluation not raw next-note or musicality certification.',sampling='Random(seed).choices vs independent shuffled full-pool permutations, batches cross epoch boundaries without dropped tails.200updates*48=9600targets ensures at least2complete epochs per corpus in permutation arm; equal updates/queries, not equal epochs. Fixed final200, no tuning/seed selection.',development='Old vocal development1240rows plus Rieding527rows, wholeRieding excluded from both TRAIN arms. Repeated development/Lakh exposure unknown; no independent final claim.',datasets={k:dict(features_sha256=v['features_sha256'],train_row_ids=v['train'],development_row_ids=v['development']) for k,v in datasets.items()},acceptance='Require both instrumental seeds improve exact source exits versus parent/control, retain legitimate repeats and old background, Rieding general pitch not regress, and raw loop diagnostics not worsen. No automatic promotion or Mac/quality certification.',optimizer_updates_planned=1600,installed=False)
 (ROOT/'training/reports/instrument-corpus-v299-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');obj,_=loader.safe_checkpoint();source=loader.core_module();traces=json.loads(gzip.decompress((ROOT/'training/research-archives/notochord-v282/traces.json.gz').read_bytes()));oldcases=json.loads((ROOT/'training/reports/notochord-v282-benchmark-protocol.json').read_text())['cases'];cases=[]
 from training.notochord_event_prefix import encode_event_prefix
 from training.studio_task_learning import flags
 for d in traces:
  if d['case'] in (10,12):cases.append(dict(name=f"old{d['case']}-stream{d['base_sampling_seed']}",seed=d['actual_sampling_seed'],events=encode_event_prefix(oldcases[d['case']]['prefix'],len(oldcases[d['case']]['prefix'])-1,80)['events']))
 newsource=json.loads(gzip.decompress((ROOT/'training/research-archives/rieding-v293/candidate-events.json.gz').read_bytes()))
 for d in newsource:
  for seed in (17,29):cases.append(dict(name=f"Rieding-movement{d['movement']}-stream{seed}",seed=seed+100000*d['movement'],events=[dict(e,inst=1) for e in d['native_events_at80bpm'][:32]]))
 assert len(cases)==8
 (ROOT/'training/reports/instrument-corpus-v299-native-protocol.json').write_text(json.dumps(cases,indent=2)+'\n');cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1)
 def native(m):
  outcomes=[]
  with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
   for c in cases:
    m.reset()
    for e in c['events']:m.feed(**e)
    torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed']);pairs=[];error=None
    try:
     for _ in range(24):
      on=m.sample(cons=cons,order='vtip',predict_end=True).as_dict();m.feed(**on);off=m.sample(cons=cons,order='vtip',predict_end=True).as_dict();m.feed(**off);assert on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0;pairs.append(dict(on=on,off=off))
    except Exception as ex:error=type(ex).__name__+': '+str(ex)
    outcomes.append(dict(name=c['name'],pairs=pairs,error=error,flags=flags([p['on']['pitch'] for p in pairs])))
  return outcomes
 def evaluate(head):
  result={}
  with torch.inference_mode():
   for label,d in datasets.items():result[label]=summarize(head(d['features']).log_softmax(-1),d['targets'],d['records'],d['development'])
  return result
 parent=source.Notochord(**obj['kw']['model']);parent.load_state_dict(obj['model_state'],strict=True);parent.eval();parent_source=evaluate(parent.projection('p'));parent_native=native(parent);del parent;results=[]
 for sampler in protocol['samplers']:
  for arm in protocol['arms']:
   for seed in protocol['seeds']:
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval()
    for p in m.parameters():p.requires_grad_(False)
    head=m.projection('p')
    for p in head.parameters():p.requires_grad_(True)
    opt=torch.optim.AdamW(head.parameters(),lr=1e-4);rng=random.Random(seed);d=datasets[arm];draws=[];losses=[];order=[];cursor=0;epochs=0
    for step in range(200):
     ids=[]
     if sampler=='replacement':ids=rng.choices(d['train'],k=48)
     else:
      while len(ids)<48:
       if cursor==len(order):order=list(d['train']);rng.shuffle(order);cursor=0
       take=min(48-len(ids),len(order)-cursor);ids.extend(order[cursor:cursor+take]);cursor+=take
       if cursor==len(order):epochs+=1
     draws.append(ids);opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(head(d['features'][ids]),d['targets'][ids]);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1);opt.step();losses.append(float(loss.detach()))
    changed=[name for name,p in m.named_parameters() if not torch.equal(p,obj['model_state'][name])];assert changed and all(k.startswith('projections.1.') for k in changed);hp=cache/f'v299-{sampler}-{arm}-{seed}-head.safetensors';save_file({k:v.detach().contiguous() for k,v in head.state_dict().items()},str(hp));op=cache/f'v299-{sampler}-{arm}-{seed}-optimizer.pt';torch.save(dict(optimizer=opt.state_dict(),updates=200,sampler_rng=rng.getstate(),permutation_order=order,permutation_cursor=cursor,complete_epochs=epochs,torch_rng=torch.get_rng_state()),op);metrics=evaluate(head);natives=native(m);results.append(dict(sampler=sampler,arm=arm,seed=seed,updates=200,complete_epochs=epochs,unique_source_targets=len(set(sum(draws,[]))),head_sha256=sha(hp),optimizer_sha256=sha(op),losses=losses,row_draws=draws,source_development=metrics,native=natives));print(sampler,arm,seed,json.dumps(metrics),flush=True)
 out=dict(complete=True,optimizer_updates=1600,parent_development=parent_source,parent_native=parent_native,results=results,checkpoint_scope='Head/optimizer binaries in externalcache only, NOT Git-backed or commercially cleared.',music_quality_verified=False,installed=False)
 (ROOT/'training/reports/instrument-corpus-v299-training.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
