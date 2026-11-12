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
from training.register_written_attack import batch,evaluate,rollout
from training.relative_written_attack import masked_heads
from training.fixed_size_batches import full_batches
import importlib.util

def module(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 t=module('data144','scripts/train-prefix-memory-v131.py')
 rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals=t.setup()
 refpath=ROOT/'training/reports/relative-code-v136-training.json';ref=json.loads(refpath.read_text());assert ref['complete'] and hashes==ref['protocol']['source_hashes']
 base_ref=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text());pool=base_ref['protocol']['pool_indices'];remainder=[i for i in old if i not in set(pool)]
 from training.source_motion_categories import observed_motion
 long=[i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks']>=8]
 dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 fresh=module('fresh144','scripts/evaluate-future-attacks-v113.py');fr,rr,fv,ft,fs=fresh.prepare()
 train_indices=old+horn+new+vocals;silence_pool,duration_pool=transition_pools(rows,train_indices)
 assert len(silence_pool)==480 and len(duration_pool)==3303
 assert {rows[i]['split_group'] for i in train_indices}.isdisjoint({rows[i]['split_group'] for i in val}|{r['split_group'] for r in fr})
 stats=module('stats144','scripts/train-vocal-expansion-v128.py').summary
 fit=module('fit144','scripts/fit-source-repeat-subset-v124.py')
 archive=ROOT/'training/research-archives/transition-replay-v144';archive.mkdir(exist_ok=False)
 prototype=RelativePitchCodeModel(len(nd),len(nw),'wide')
 frozen_names=[k for k,_ in prototype.named_parameters() if not k.startswith('memory_')]
 coveragefile=ROOT/'training/reports/work-contour-v139-context-coverage.json';coldfile=ROOT/'training/reports/work-contour-v139-cold-protocol.json';cold=json.loads(coldfile.read_text())
 protocol=dict(experiment='v144 genuine TRAIN silence/duration-change replay versus cached v140 source sampler',
 seeds=[17,29],updates=512,checkpoints=[0,256,512],batch_size=128,
 reference_path=str(refpath.relative_to(ROOT)),reference_sha256=sha(refpath.read_bytes()),context_audit_sha256=sha(coveragefile.read_bytes()),cold_protocol_sha256=sha(coldfile.read_bytes()),cold_pitches=cold['pitches'],
 cached_control='Both completed v140 suffix-mixture trials, same initial tensors, input-length requests and96retained source slots.32source slots intentionally replaced per batch; actual full input/source schedules differ. Two NEW512update trials, not four new runs. v136 verifies initialization and the untouched background schedule.', matched_control_path='training/reports/context-suffix-v140-training.json', matched_control_sha256=sha((ROOT/'training/reports/context-suffix-v140-training.json').read_bytes()), audit_sha256=sha((ROOT/'training/reports/conditional-changes-v143.json').read_bytes()), loss_weights=[1,.3,.3,.3], silence_indices=silence_pool,duration_change_indices=duration_pool,replacement_slots=list(REPLACEMENT_SLOTS),retained_slots=[i for i in range(128) if i not in REPLACEMENT_SLOTS], source_pool_works=dict(silence=len({rows[i]['canonical_work'] for i in silence_pool}),duration_change=len({rows[i]['canonical_work'] for i in duration_pool})),
 frozen_parameter_names=frozen_names,source_hashes=hashes,durations=nd,waits=nw,
 change='Replace32of128training slots only:16uniform TRAIN-source positive-wait rows and16uniform TRAIN-source changed-duration rows; pools may overlap.96original source slots and all32repeat/Purcellslots retained. No work-uniform replay, output rule or changed target. Ordinary retained counts20old+20horn+24complete+16oldrepeat+16Purcell. Replayed cases can belong to any TRAIN cohort; report actual work/domain/prior shifts.',
 prefix_integrity='Recompute adjacent features within the visible suffix so first retained attack interval255cannot disclose a removed predecessor. Preserve actual role/duration/clock/register at each retained token. Different occurrences of the same source row can have different visible lengths; do not mutate source rows/views. Last anchor/target/intervening timing identical.',
 causality='Actual source suffix ending at the same known final attack, not a generated or altered-pitch history. True source successor is one legitimate conditional completion of partially observed past, not a unique artistic gold standard. Do not reset known clock or infer key/style.',
 history_schedule='Original v140128slot/background and half-short requests retained before source replacement. Silence stream full_batches(pool,seed+900000,512,16), duration-change stream seed+1000000. Each rare pool gets8full and8short-request slots. Both preserve ordinary16repeat+16Purcell streams exactly. Source-ID/input hashes differ intentionally from control; separate control full/common and unchanged96slot hashes are archived. Input requests themselves equal cached v140 schedule. No new vocabulary or source.',
 initialization='Same210880wide-code model/180960memory trainable/29920original frozen. All23774original full source logits plus3raw96prefixes match cached initial model. No inference/architecture change; usual full available prefix at generation.',
 optimizer='Same as v140: fresh AdamW lr.001 decay.01 clip1 memory_ only; CE coefficients1,.3,.3,.3. No v142timing-weight increase. TRAIN rare-event priors/domain mixture change; probabilities are not calibrated to natural prevalence or aesthetic quality. No runtime prior correction.',
 evaluation='Both seeds/all0,256,512. Full-source retention/Purcell repeats+exits, old/reused validation, same30real-prefix raw32/96plus same15synthetic one-note96starts. All same24/cycles/directional/bounds/stops/coverage and achieved context histograms. After completion assess old-validation silence/duration-change source-label metrics and prediction precision/recall with true full histories, compared with all cached v143controls; no preferred seed selection. No bestseed/checkpoint, new heldout works or installer.',
 prior_art='v138work balancing andv139observed contour replay worsened some collapses;v142timing-weight change failed. v143shows source-conditioned validation waits fail before self-fed drift. This narrowly tests genuine timing-transition replay, not proof that replay is novel or sufficient. No phrase/cadence labels, invented nonrepeat targets, category-driven inference or seed selection.',
 hardware='Same bounded64event v136wide/about0.83MiBarchitecture; existing Linux warm forward only, not Mac/full-request500mscertification.',
 production='Studio/backend/installer/source files unchanged. No runtime cutoff, note correction/turn/repeat rule, source retrieval, output reweighting/switching/reranking/resampling or background job.',installed=False)
 protocol_path=ROOT/'training/reports/transition-replay-v144-protocol.json'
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
  rare_wait=list(full_batches(silence_pool,seed+900000,512,16));rare_duration=list(full_batches(duration_pool,seed+1000000,512,16));control_digest=hashlib.sha256();retained_digest=hashlib.sha256();work_exposures=Counter();domain_exposures=Counter();transition_exposures=Counter()
  common=list(zip(full_batches(old,seed,512,32),full_batches(horn,seed+100000,512,32),full_batches(new,seed+200000,512,32),full_batches(pool,seed+300000,512,16)))
  supp=list(full_batches(vocals,seed+400000,512,16));digest=hashlib.sha256();cdigest=hashlib.sha256();input_digest=hashlib.sha256();shorts=list(full_batches([1,2,4,8,16,32],seed+800000,512,64));actual_lengths=Counter();requested_lengths=Counter();curve=[];logs=[]
  for step in range(513):
   if step in protocol['checkpoints']:
    model.eval();expected=next(p for p in control['curve'] if p['updates']==step)
    assert control_digest.hexdigest()==expected['schedule_sha256'] and cdigest.hexdigest()==expected['common_schedule_sha256']
    matched_point=next(a for a in matched_arm['curve'] if a['updates']==step)
    assert control_digest.hexdigest()==matched_point['schedule_sha256'] and dict(requested_lengths)=={int(k):v for k,v in matched_point['requested_context_lengths'].items()}
    for name in frozen_names:assert torch.equal(model.state_dict()[name],initial[name])
    path=ROOT/f'training/weights/research/transition-replay-v144-seed{seed}-step{step}.safetensors'
    save_file(model.state_dict(),str(path),metadata=dict(architecture='relative-code-v136',encoding='wide',training='transition-replay-v144'))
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
    curve.append(dict(updates=step,**metrics,weight_path=str(path.relative_to(ROOT)),weight_sha256=sha(path.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),resume_uncompressed_sha256=sha(buf.getvalue()),schedule_sha256=digest.hexdigest(),control_schedule_sha256=control_digest.hexdigest(),control_common_schedule_sha256=cdigest.hexdigest(),retained_schedule_sha256=retained_digest.hexdigest(),input_schedule_sha256=input_digest.hexdigest(),work_exposures=dict(work_exposures),domain_exposures=dict(domain_exposures),transition_exposures=dict(transition_exposures),achieved_context_lengths=dict(actual_lengths),requested_context_lengths=dict(requested_lengths)))
    print('POINT',seed,step,metrics['purcell_long']['confusion'],metrics['summary96'],'COLD',metrics['cold_summary96'],flush=True)
   if step==512:break
   (_,a),(_,b),(_,c),(_,d)=common[step];_,e=supp[step];background=a+b+c+d+e;control_digest.update(json.dumps(background,separators=(',',':')).encode()+b'\n');ids=replay_batch(background,rare_wait[step][1],rare_duration[step][1]);retained_digest.update(json.dumps([ids[i] for i in protocol['retained_slots']],separators=(',',':')).encode()+b'\n');work_exposures.update(rows[i]['canonical_work'] for i in ids);domain_exposures.update(rows[i].get('domain','UNSPECIFIED') for i in ids);transition_exposures.update(positive_wait=sum(i in silence_set for i in ids),duration_changed=sum(i in duration_set for i in ids))
   digest.update(json.dumps(ids,separators=(',',':')).encode()+b'\n');cdigest.update(json.dumps(a+b+c+d,separators=(',',':')).encode()+b'\n')
   requests=half_short_requests(shorts[step][1]);input_digest.update(json.dumps(list(zip(ids,requests)),separators=(',',':')).encode()+b'\n');requested_lengths.update(requests)
   model.train();x,n,y,anchors=suffix_batch(rows,ids,views,requests,dv,wv);actual_lengths.update(n.tolist());heads=masked_heads(model,x,n,anchors,'relative')
   loss=sum(protocol['loss_weights'][k]*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss)
   opt.zero_grad();loss.backward();assert all(p.grad is None for name,p in model.named_parameters() if name in frozen_names)
   torch.nn.utils.clip_grad_norm_(learned,1);opt.step()
   if (step+1)%128==0:logs.append(dict(updates=step+1,loss=float(loss.detach())));print('UPDATE',seed,logs[-1],flush=True)
  results.append(dict(seed=seed,variant='transition_replay',parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in learned),initial_state_sha256=sha(save(initial)),initial_source_logits_checked=len(rows),initial_native96_checks=3,curve=curve,loss_logs=logs))
  (ROOT/'training/reports/transition-replay-v144-training.json').write_text(json.dumps(dict(protocol=protocol,results=results,complete=len(results)==2,optimizer_updates=512*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
