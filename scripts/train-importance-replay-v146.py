#!/usr/bin/env python3
"""Genuine-source rare-transition replay, with matched ordinary input slots."""
import gzip, hashlib, io, json, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file, save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.genuine_context_suffix import suffix_batch,half_short_requests
from training.observed_meter import vector
from collections import Counter
from training.transition_replay import transition_pools,replay_batch,REPLACEMENT_SLOTS
from training.replay_sampling_weights import importance_by_source
from training.register_written_attack import batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches
import importlib.util

def module(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 t=module('data146','scripts/train-prefix-memory-v131.py')
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=t.setup()
 refpath=ROOT/'training/reports/relative-code-v136-training.json';ref=json.loads(refpath.read_text());assert ref['complete'] and hashes==ref['protocol']['source_hashes']
 base_ref=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text());pool=base_ref['protocol']['pool_indices'];remainder=[i for i in old if i not in set(pool)]
 from training.source_motion_categories import observed_motion
 long=[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8]
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 fresh=module('fresh146','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare()
 train_indices=old+horn+new+vocals;silence_pool,duration_pool=transition_pools(rows,train_indices)
 assert len(silence_pool)==480 and len(duration_pool)==3303
 ratios=importance_by_source([old,horn,new,pool,vocals],silence_pool,duration_pool)
 assert {rows[i]['split_group'] for i in train_indices}.isdisjoint({rows[i]['split_group'] for i in val}|{r['split_group'] for r in fr})
 stats=module('stats146','scripts/train-vocal-expansion-v128.py').summary
 fit=module('fit146','scripts/fit-source-repeat-subset-v124.py')
 archive=ROOT/'training/research-archives/importance-replay-v146';archive.mkdir(exist_ok=False)
 prototype=RelativePitchCodeModel(len(nd),len(nw),'wide')
 frozen_names=[k for k,_ in prototype.named_parameters() if not k.startswith('memory_')]
 coveragefile=ROOT/'training/reports/work-contour-v139-context-coverage.json';coldfile=ROOT/'training/reports/work-contour-v139-cold-protocol.json';cold=json.loads(coldfile.read_text())
 protocol=dict(experiment='v146 TRAIN-only source-mixture importance weighting versus unweighted v144 replay',
 seeds=[17,29],updates=512,checkpoints=[0,256,512],batch_size=128,
 reference_path=str(refpath.relative_to(ROOT)),reference_sha256=sha(refpath.read_bytes()),context_audit_sha256=sha(coveragefile.read_bytes()),cold_protocol_sha256=sha(coldfile.read_bytes()),cold_pitches=cold['pitches'],
 cached_control='Both completed unweighted v144replay runs. Identical actual128source ID/input schedules, initial tensors, architecture, optimizer settings and source labels; two NEW512update trials, not continuation of a selected parent.', matched_control_path='training/reports/transition-replay-v144-training.json', matched_control_sha256=sha((ROOT/'training/reports/transition-replay-v144-training.json').read_bytes()), audit_sha256=sha((ROOT/'training/reports/pause-duration-exposure-v145.json').read_bytes()), risk_reference_path='training/reports/context-suffix-v140-training.json', risk_reference_sha256=sha((ROOT/'training/reports/context-suffix-v140-training.json').read_bytes()), comparison_evaluation_path='training/reports/transition-replay-v144-evaluation.json', comparison_evaluation_sha256=sha((ROOT/'training/reports/transition-replay-v144-evaluation.json').read_bytes()), loss_weights=[1,.3,.3,.3], importance_weights={str(i):v for i,v in ratios.items()}, importance_min=min(ratios.values()), importance_max=max(ratios.values()), silence_indices=silence_pool,duration_change_indices=duration_pool,replacement_slots=list(REPLACEMENT_SLOTS),retained_slots=[i for i in range(128) if i not in REPLACEMENT_SLOTS], source_pool_works=dict(silence=len({rows[i]['canonical_work'] for i in silence_pool}),duration_change=len({rows[i]['canonical_work'] for i in duration_pool})),
 frozen_parameter_names=frozen_names,source_hashes=hashes,durations=nd,waits=nw,
 change='Only TRAIN per-example total four-head CE is multiplied by p0(row)/q(row). p0original v140mixture32old+32horn+32complete+16repeat+16Purcell; qv144mixture20old+20horn+24complete+16repeat+16Purcell+16silence+16duration_change, all divided128and each source pool size. Membership overlaps add probabilities. No per-batch self normalization. Exactly same v144source/input schedule, no target or runtime output modification.',
 prefix_integrity='Recompute adjacent features within the visible suffix so first retained attack interval255cannot disclose a removed predecessor. Preserve actual role/duration/clock/register at each retained token. Different occurrences of the same source row can have different visible lengths; do not mutate source rows/views. Last anchor/target/intervening timing identical.',
 causality='Actual source suffix ending at the same known final attack, not a generated or altered-pitch history. True source successor is one legitimate conditional completion of partially observed past, not a unique artistic gold standard. Do not reset known clock or infer key/style.',
 history_schedule='Original v140128slot/background and half-short requests retained before source replacement. Silence stream full_batches(pool,seed+900000,512,16), duration-change stream seed+1000000. Each rare pool gets8full and8short-request slots. Both preserve ordinary16repeat+16Purcell streams exactly. Actual source-ID/input hashes equal the matched v144control exactly; they differ from the v140risk-reference source sampler. Separate original-background full/common and retained96slot hashes remain archived. Input requests equal cached v140/v144schedules. No new vocabulary or source.',
 initialization='Same210880wide-code model/180960memory trainable/29920original frozen. All23774original full source logits plus3raw96prefixes match cached initial model. No inference/architecture change; usual full available prefix at generation.',
 optimizer='Same AdamW lr.001 decay.01 clip1 memory_ only and CEhead weights1,.3,.3,.3. Multiply each per-example joint CE by fixed TRAIN-only marginal p0/q then ordinary128mean. Expected un-clipped loss under stochastic source mixture equals v140target risk, not natural musical prevalence or aesthetic quality. Finite carried-pass schedules, gradient clipping, reduction rounding and Adam mean optimizer trajectories need not equal v140. Same half full/half short distribution per source stratum. No runtime prior correction or weighted output scoring.',
 evaluation='Both seeds/all0,256,512. Full-source retention/Purcell repeats+exits, old/reused validation, same30real-prefix raw32/96plus same15synthetic one-note96starts. All same24/cycles/directional/bounds/stops/coverage and achieved context histograms. After completion assess old-validation silence/duration-change source-label metrics and prediction precision/recall with true full histories, compared with both matched cached v144controls and v140risk reference; no preferred seed selection. No bestseed/checkpoint, new heldout works or installer.',
 prior_art='v144replay increased pause exposure but introduced false pauses and cold register drift. v145posthoc contingency: quarter-note to pause sampling rose about15to60percent; observational evidence, not exclusive cause proof. v118small transposition andv138work balancing/v139contour replay were already mixed/negative. This tests TRAIN risk correction while holding exposure fixed, not a claim that importance weighting is novel or sufficient.',
 hardware='Same bounded64event v136wide/about0.83MiBarchitecture; existing Linux warm forward only, not Mac/full-request500mscertification.',
 production='Studio/backend/installer/source files unchanged. No runtime cutoff, note correction/turn/repeat rule, source retrieval, output reweighting/switching/reranking/resampling or background job.',installed=False)
 protocol_path=ROOT/'training/reports/importance-replay-v146-protocol.json'
 assert not protocol_path.exists();protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
 results=[];started=time.time()
 silence_set=set(silence_pool);duration_set=set(duration_pool)
 for seed in protocol['seeds']:
  matched=json.loads((ROOT/protocol['matched_control_path']).read_text());assert matched['complete'];matched_arm=next(a for a in matched['results'] if a['seed']==seed)
  control=next(a for a in ref['results'] if a['seed']==seed and a['variant']=='wide')
  initial=load_file(str(ROOT/f'training/research-archives/relative-code-v136/initial-seed{seed}.safetensors'))
  assert sha(save(initial))==control['initial_state_sha256']
  model=RelativePitchCodeModel(len(nd),len(nw),'wide');model.load_state_dict(initial)
  for name,param in model.named_parameters():param.requires_grad_(name.startswith('memory_'))
  learned=[p for p in model.parameters() if p.requires_grad];assert len(learned)>0
  check=RelativePitchCodeModel(len(nd),len(nw),'wide');check.load_state_dict(initial);check.eval();model.eval()
  with torch.no_grad():
   for at in range(0,len(rows),128):
    x,n,_,_=batch(rows,list(range(at,min(at+128,len(rows)))),views,dv,wv)
    for a,b in zip(model(x,n),check(x,n)):assert torch.equal(a,b)
  with torch.no_grad():
   for k in (0,10,20):
    i=rr[k]['record_index'];out=rollout(model,fr[i],ft[i],fs[i],nd,nw,True,96);expected=control['curve'][0]['cases96'][k];assert out['events']==expected['events'] and out['stopped']==expected['stopped']
  del check
  print('INITIAL VERIFIED',seed,len(rows),'trainable',sum(p.numel() for p in learned),flush=True)
  opt=torch.optim.AdamW(learned,lr=.001,weight_decay=.01)
  rare_wait=list(full_batches(silence_pool,seed+900000,512,16));rare_duration=list(full_batches(duration_pool,seed+1000000,512,16));control_digest=hashlib.sha256();retained_digest=hashlib.sha256();work_exposures=Counter();domain_exposures=Counter();transition_exposures=Counter();importance_sum=0.
  common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)))
  supp=list(full_batches(vocals,seed+400000,512,16));digest=hashlib.sha256();cdigest=hashlib.sha256();input_digest=hashlib.sha256();shorts=list(full_batches([1,2,4,8,16,32],seed+800000,512,64));actual_lengths=Counter();requested_lengths=Counter();curve=[];logs=[]
  for step in range(513):
   if step in protocol['checkpoints']:
    model.eval();expected=next(p for p in control['curve'] if p['updates']==step)
    assert control_digest.hexdigest()==expected['schedule_sha256'] and cdigest.hexdigest()==expected['common_schedule_sha256']
    matched_point=next(a for a in matched_arm['curve'] if a['updates']==step)
    assert digest.hexdigest()==matched_point['schedule_sha256'] and input_digest.hexdigest()==matched_point['input_schedule_sha256'] and dict(requested_lengths)=={int(k):v for k,v in matched_point['requested_context_lengths'].items()}
    for name in frozen_names:assert torch.equal(model.state_dict()[name],initial[name])
    path=ROOT/f'training/weights/research/importance-replay-v146-seed{seed}-step{step}.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(architecture='relative-code-v136',encoding='wide',training='importance-replay-v146'))
    buf=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),seed=seed,updates=step,protocol=protocol),buf)
    resume=archive/f'seed{seed}-step{step}-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0))
    if step==0:
     keys=['pool','purcell_long','purcell','old_train_remainder','horn_train','complete_train','old_validation','reserved_source','cases96','summary96','summary32'];metrics={k:expected[k] for k in keys}
    else:
     cases=[dict(roster_index=k,**rollout(model,fr[a['record_index']],ft[a['record_index']],fs[a['record_index']],nd,nw,True,96)) for k,a in enumerate(rr)]
     short=[dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in cases]
     metrics=dict(pool=fit.subset_metrics(model,rows,pool,views,dv,wv),purcell_long=fit.subset_metrics(model,rows,long,views,dv,wv),purcell=evaluate(model,rows,vocals,views,dv,wv),old_train_remainder=evaluate(model,rows,remainder,views,dv,wv),horn_train=evaluate(model,rows,horn,views,dv,wv),complete_train=evaluate(model,rows,new,views,dv,wv),old_validation=evaluate(model,rows,val,views,dv,wv),reserved_source=evaluate(model,fr,list(range(len(fr))),fv,dv,wv),cases96=cases,summary96=stats(cases),summary32=stats(short))
    cold_cases=[dict(start_pitch=pitch,**rollout(model,dict(observed=[dict(role='note',pitch=pitch,written_duration_quarters='1/2')]),[vector((4,4),'0')],dict(meter=(4,4),phase_quarters='0'),nd,nw,True,96)) for pitch in protocol['cold_pitches']]
    metrics=dict(metrics,cold_cases96=cold_cases,cold_summary96=stats(cold_cases))
    curve.append(dict(updates=step,**metrics,weight_path=str(path.relative_to(ROOT)),weight_sha256=sha(path.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=digest.hexdigest(),control_schedule_sha256=control_digest.hexdigest(),control_common_schedule_sha256=cdigest.hexdigest(),retained_schedule_sha256=retained_digest.hexdigest(),input_schedule_sha256=input_digest.hexdigest(),work_exposures=dict(work_exposures),domain_exposures=dict(domain_exposures),transition_exposures=dict(transition_exposures),importance_weight_sum=importance_sum,achieved_context_lengths=dict(actual_lengths),requested_context_lengths=dict(requested_lengths)))
    print('POINT',seed,step,metrics['purcell_long']['confusion'],metrics['summary96'],'COLD',metrics['cold_summary96'],flush=True)
   if step==512:break
   (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];background=a+b+c+d+e;control_digest.update(json.dumps(background,separators=(',',':')).encode()+b'\n');ids=replay_batch(background,rare_wait[step][1],rare_duration[step][1]);retained_digest.update(json.dumps([ids[i] for i in protocol['retained_slots']],separators=(',',':')).encode()+b'\n');work_exposures.update(rows[i]['canonical_work'] for i in ids);domain_exposures.update(rows[i].get('domain','UNSPECIFIED') for i in ids);transition_exposures.update(positive_wait=sum(i in silence_set for i in ids),duration_changed=sum(i in duration_set for i in ids))
   digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');cdigest.update(json.dumps(a+b+c+d,separators=(',',':')).encode()+b'\n')
   requests=half_short_requests(shorts[step][1]);input_digest.update(json.dumps(list(zip(ids,requests)),separators=(',',':')).encode()+b'\n');requested_lengths.update(requests)
   model.train();x,n,y,anchors=suffix_batch(rows,ids,views,requests,dv,wv);actual_lengths.update(n.tolist());heads=masked_heads(model,x,n,anchors,'relative')
   weights=torch.tensor([ratios[i] for i in ids],dtype=x.dtype);importance_sum+=sum(ratios[i] for i in ids)
   loss=(weights*sum(protocol['loss_weights'][k]*F.cross_entropy(h,y[:,k],reduction='none') for k,h in enumerate(heads))).mean();assert torch.isfinite(loss)
   opt.zero_grad();loss.backward();assert all(p.grad is None for name,p in model.named_parameters() if name in frozen_names)
   torch.nn.utils.clip_grad_norm_(learned,1);opt.step()
   if (step+1)%128==0:logs.append(dict(updates=step+1,loss=float(loss.detach())));print('UPDATE',seed,logs[-1],flush=True)
  results.append(dict(seed=seed,variant='importance_replay',parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in learned),initial_state_sha256=sha(save(initial)),initial_source_logits_checked=len(rows),initial_native96_checks=3,curve=curve,loss_logs=logs))
  (ROOT/'training/reports/importance-replay-v146-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==2,optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
