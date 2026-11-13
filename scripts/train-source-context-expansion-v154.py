#!/usr/bin/env python3
"""Prespecified paired source-Voice expansion pilot, not production training."""
import gzip,hashlib,importlib.util,io,json,sys,time
from fractions import Fraction as Q
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file,save
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_timing_expansion import expand_relative_state
from training.genuine_context_suffix import suffix_batch,half_short_requests
from training.fixed_size_batches import full_batches
from training.register_written_attack import evaluate,rollout
from training.relative_written_attack import masked_heads
from training.observed_meter import vector

def module(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);started=time.time();rows,old,horn,val,complete,views,_,_,_,_,_,od,ow,hashes,purcell=module('data154','scripts/train-prefix-memory-v131.py').setup();old_count=len(rows)
 sourcepath=ROOT/'training/research-archives/source-contexts-v153/candidates.json.gz';raw=sourcepath.read_bytes();assert sha(raw)==json.loads((ROOT/'training/reports/source-contexts-v153.json').read_text())['archive_sha256'];items=json.loads(gzip.decompress(raw));assert json.loads((ROOT/'training/reports/source-contexts-v153-verification.json').read_text())['targets_independently_verified']==7077
 for item in items:
  candidate=item['candidate'];events=candidate['contract']['raw_events'];groups=candidate['contract']['groups']
  for record in candidate['contexts']:
   if record['target'] is None:continue
   x=record['input'];t=record['target'];index=record['current_group'];end=Q(groups[index]['onset_quarters'])+Q(groups[index]['written_durations'][0]);next_at=Q(groups[index+1]['onset_quarters']);silences=[dict(role=e['kind'],pitch=None,written_duration_quarters=e['duration_quarters']) for e in events if e['kind'] in ('rest','skip','multirest') and end<=Q(e['onset_quarters'])<next_at and Q(e['duration_quarters'])>0];assert sum((Q(e['written_duration_quarters']) for e in silences),Q(0))==Q(t['wait_quarters'])
   rows.append(dict(canonical_work='BachJS:BWV1002',split_group='BachJS:BWV1002:all-editions',source_line=f"BWV1002:{item['movement']}:{item['source_voice_id']}",observed=x['observed'],target=dict(role='note',pitch=t['pitch'],written_duration_quarters=t['written_duration_quarters']),target_intervening_timing=silences,training_admitted=True));views.append(x['features'])
 added=list(range(old_count,len(rows)));assert len(added)==7077;fr,rr,fv,ft,fs=module('fresh154','scripts/evaluate-future-attacks-v113.py').prepare();assert 'BachJS:BWV1002:all-editions' not in {r['split_group'] for r in fr}|{rows[i]['split_group'] for i in val};nd=od+sorted({rows[i]['target']['written_duration_quarters'] for i in added}-set(od),key=Q);nw=ow+sorted({str(sum((Q(t['written_duration_quarters']) for t in rows[i]['target_intervening_timing']),Q(0))) for i in added}-set(ow),key=Q);dv={v:i for i,v in enumerate(nd)};wv={v:i for i,v in enumerate(nw)}
 pool=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text())['protocol']['pool_indices'];cold=json.loads((ROOT/'training/reports/work-contour-v139-cold-protocol.json').read_text())['pitches'];stats=module('stats154','scripts/train-vocal-expansion-v128.py').summary;archive=ROOT/'training/research-archives/source-context-expansion-v154';archive.mkdir(exist_ok=False)
 protocol=dict(date='2026-11-13',experiment='v154 source-defined within-Voice next attack expansion; not verified lead-melody training',seeds=[17,29],arms=['control','source_voice_expansion'],updates=256,checkpoints=[0,128,256],batch_size=128,admission='All7077v153unique scalar source-Voice targets, whole BWV1002 all editions assigned TRAIN; no chord extraction, END labels or claimed independent repeated works. Other protected split groups remain unchanged.',source_sha256=sha(raw),source_hashes=hashes,new_work='BachJS:BWV1002:all-editions',added_rows=len(added),durations=nd,waits=nw,old_durations=od,old_waits=ow,sampling='Common32old+32horn+16complete+16repeat+16Purcell; remaining16complete(control) vs16BWV1002(experiment). Same half-short genuine suffix requests, same two initial seeds.',initialization='Preserved v136 initial seed tensors, shared TRAIN-only semantic timing-head expansion in BOTH arms; new timing rows zero. Initial old-vocabulary logits preserved but new classes may change normalized probabilities/argmax, so no equivalence claim to unexpanded v140.',optimizer='Only memory_ parameters AdamW lr.001 decay.01 clip1; CE weights1,.3,.3,.3. No output repair.',evaluation='All30reused reserved real prefixes96/32 plus all15fixed cold pitches96; old1673validation and all7077TRAINsource fits. Both seeds/final arms retained. No untouched generalization or musicality claim.',installed=False,background_scheduler=False)
 pp=ROOT/'training/reports/source-context-expansion-v154-protocol.json';assert not pp.exists();pp.write_text(json.dumps(protocol,indent=2)+'\n');results=[]
 for seed in [17,29]:
  initial_state=load_file(str(ROOT/f'training/research-archives/relative-code-v136/initial-seed{seed}.safetensors'));prototype=expand_relative_state(initial_state,od,ow,nd,nw);initial=prototype.state_dict();save_file(initial,str(archive/f'initial-seed{seed}.safetensors'));initial_hash=sha(save(initial));common=[list(full_batches(ids,seed+offset,256,size)) for ids,offset,size in [(old,0,32),(horn,100000,32),(complete,200000,16),(pool,300000,16),(purcell,400000,16)]];shorts=list(full_batches([1,2,4,8,16,32],seed+800000,256,64))
  for arm in protocol['arms']:
   model=expand_relative_state(initial_state,od,ow,nd,nw);assert sha(save(model.state_dict()))==initial_hash
   for name,p in model.named_parameters():p.requires_grad_(name.startswith('memory_'))
   opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.01);extra=list(full_batches(complete if arm=='control' else added,seed+500000,256,16));digest=hashlib.sha256();checkpoints=[];losses=[]
   for step in range(257):
    if step in protocol['checkpoints']:
     wp=ROOT/f'training/weights/research/source-context-expansion-v154-{arm}-seed{seed}-step{step}.safetensors';save_file(model.state_dict(),str(wp));buf=io.BytesIO();torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),updates=step,seed=seed,arm=arm,protocol=protocol),buf);resume=archive/f'{arm}-seed{seed}-step{step}-resume.pt.gz';resume.write_bytes(gzip.compress(buf.getvalue(),mtime=0));checkpoints.append(dict(updates=step,weight_path=str(wp.relative_to(ROOT)),weight_sha256=sha(wp.read_bytes()),resume_archive=str(resume.relative_to(ROOT)),schedule_sha256=digest.hexdigest()))
    if step==256:break
    a,b,c,d,e=[stream[step][1] for stream in common];ids=a+b+c+extra[step][1]+d+e;requests=half_short_requests(shorts[step][1]);digest.update(json.dumps(dict(ids=ids,requests=requests),separators=(',',':')).encode()+b'\n');model.train();x,n,y,anchor=suffix_batch(rows,ids,views,requests,dv,wv);assert (y[:,2:]!=0).all();heads=masked_heads(model,x,n,anchor,'relative');loss=sum((1 if k==0 else .3)*F.cross_entropy(h,y[:,k]) for k,h in enumerate(heads));assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1);opt.step()
    if (step+1)%64==0:losses.append(dict(updates=step+1,loss=float(loss.detach())));print('UPDATE',seed,arm,losses[-1],flush=True)
   assert all(torch.equal(model.state_dict()[k],v) for k,v in initial.items() if not k.startswith('memory_'));model.eval();cases=[dict(roster_index=k,**rollout(model,fr[r['record_index']],ft[r['record_index']],fs[r['record_index']],nd,nw,True,96)) for k,r in enumerate(rr)];cc=[dict(start_pitch=p,**rollout(model,dict(observed=[dict(role='note',pitch=p,written_duration_quarters='1/2')]),[vector((4,4),'0')],dict(meter=(4,4),phase_quarters='0'),nd,nw,True,96)) for p in cold];result=dict(seed=seed,arm=arm,initial_state_sha256=initial_hash,checkpoints=checkpoints,loss_logs=losses,cases96=cases,cold_cases96=cc,summary96=stats(cases),cold_summary96=stats(cc),summary32=stats([dict(c,events=c['events'][:32],stopped=c['stopped'] if len(c['events'])<32 else None) for c in cases]),old_validation=evaluate(model,rows,val,views,dv,wv),new_train_source=evaluate(model,rows,added,views,dv,wv));results.append(result);print('FINAL',seed,arm,result['summary96'],'COLD',result['cold_summary96'],flush=True);(ROOT/'training/reports/source-context-expansion-v154-training.json').write_text(json.dumps(dict(protocol_sha256=sha(pp.read_bytes()),results=results,complete=len(results)==4,optimizer_updates=256*len(results),seconds=time.time()-started,music_quality_verified=False,installed=False,decision='RESEARCH_ONLY_NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
