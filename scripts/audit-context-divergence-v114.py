#!/usr/bin/env python3
"""Paired source-fed and self-fed conditional diagnostics, all frozen v113 models."""
import gzip,hashlib,importlib.util,json,sys
from pathlib import Path
from collections import Counter
from fractions import Fraction
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.context_divergence_audit import interval_tail,describe_forward,probability_js,summarize
from training.register_written_attack import RegisterWrittenModel,rollout
from training.pitch_distribution_audit import trajectory_onsets

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def module(name,file):
 spec=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def prepare():
 train=module('train113','scripts/train-future-attacks-v113.py');_,_,rows,old,val,new,views,_,_,_,ds,ws,_=train.setup();support={k:Counter(interval_tail(views[i],k) for i in old+new if interval_tail(views[i],k) is not None) for k in [2,4,8]};fresh=module('fresh113','scripts/evaluate-future-attacks-v113.py');fr,roster,fv,ft,fs=fresh.prepare();return rows,old+new,views,support,fr,roster,fv,ft,fs,ds,ws

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rows,train,views,support,fr,roster,fv,ft,fs,ds,ws=prepare();prior=ROOT/'training/reports/future-attacks-v113-training.json';reg=ROOT/'training/reports/future-attacks-v113-reserved-regression.json';p=json.loads(prior.read_text());r=json.loads(reg.read_text());assert p['complete'] and len(p['results'])==4
 protocol=dict(experiment='v114 read-only paired source-fed/self-fed context audit',training_report_sha256=sha(prior),regression_report_sha256=sha(reg),models=[{k:a[k] for k in ['seed','variant','weight_path','weight_sha256']} for a in p['results']],roster_sha256=sha(ROOT/'training/evaluation-reserved/fresh-melodies-v112/roster.json'),selection='All four fixed final models and all30reserved prefixes. Self-fed96 must exactly replay archived raw outputs; source-fed32 guaranteed reference attacks. No favorable failures selected.',alignment='Same ordinal attack from identical initial prefix, not matched elapsed time after divergence. Original-source continuation is not the unique correct answer to an altered generated prefix.',support='TRAIN-only counts of last2/4/8observed pitch intervals, with same64notation-event window; excludes missing interval sentinel, preserves real zero intervals and intervals across observed silence. Diagnostic only, never queried by generation.',probes='All96self predictions and32source predictions; report onset and16steps into first same24window when present. No intervention or truncation.',optimizer_updates=0,installed=False)
 outpath=ROOT/'training/reports/context-divergence-v114-protocol.json'
 if outpath.exists():assert json.loads(outpath.read_text())==protocol
 else:outpath.write_text(json.dumps(protocol,indent=2)+'\n')
 byline={key:sorted([i for i,a in enumerate(fr) if a['source_line']==key],key=lambda i:fr[i]['source_target_event_index']) for key in {a['source_line'] for a in fr}};results=[]
 for arm in p['results']:
  spec=next(a for a in r['results'] if a['seed']==arm['seed'] and a['variant']==arm['variant']);expected=next(a for a in spec['rollouts'] if a['attacks']==96)['cases'];path=ROOT/arm['weight_path'];assert sha(path)==arm['weight_sha256'];model=RegisterWrittenModel(len(ds),len(ws));model.load_state_dict(load_file(str(path)));model.eval();cases=[]
  for k,item in enumerate(roster):
   i=item['record_index'];captured=[];probabilities=[]
   def observe(m,args,heads):
    info,prob=describe_forward(*args,heads,support);captured.append(info);probabilities.append(prob)
   handle=model.register_forward_hook(observe)
   try:actual=rollout(model,fr[i],ft[i],fs[i],ds,ws,True,attacks=96)
   finally:handle.remove()
   assert all(actual[key]==expected[k][key] for key in actual) and len(captured)==96
   for event,info in zip(actual['events'],captured):
    modes=info['head_modes'];assert info['mode_pitch']==event['pitch'] and ds[modes[2]]==event['written_duration_quarters'] and ws[modes[3]]==event['wait_quarters'] and ('grace' if modes[1] else 'note')==event['role']
   ids=byline[item['line']];start=ids.index(i);source_ids=ids[start:start+32];assert len(source_ids)==32;source=[];reference=[];js=[]
   with torch.no_grad():
    for step,j in enumerate(source_ids):
     row=fr[j];x=torch.tensor([fv[j]]);n=torch.tensor([len(fv[j])]);heads=model(x,n);info,prob=describe_forward(x,n,heads,support);source.append(info);wait=str(sum((Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']),Fraction(0)));reference.append(dict(**row['target'],wait_quarters=wait));js.append(probability_js(probabilities[step],prob))
   assert captured[0]==source[0] and js[0]==0
   onsets=trajectory_onsets(actual['events']);same=onsets['first_same24_window_start'];probes=[]
   if same is not None:
    for step in [same+1,same+16]:probes.append(dict(step=step,self_fed=captured[step],source_fed=source[step] if step<32 else None))
   first_pitch=next((step for step,(a,b) in enumerate(zip(actual['events'],reference)) if a['pitch']!=b['pitch']),None);first_event=next((step for step,(a,b) in enumerate(zip(actual['events'],reference)) if a!=b),None)
   cases.append(dict(roster_index=k,work=item['work'],domain=item['domain'],first_pitch_difference_within32=first_pitch,first_full_event_difference_within32=first_event,onsets=onsets,source_fed32=source,self_fed96=captured,absolute_pitch_js_first32=js,same24_probes=probes));
  assert sha(path)==arm['weight_sha256'];result=dict(seed=arm['seed'],variant=arm['variant'],cases=cases,source_fed32=summarize([x for c in cases for x in c['source_fed32']]),self_fed_first32=summarize([x for c in cases for x in c['self_fed96'][:32]]),self_fed_last32=summarize([x for c in cases for x in c['self_fed96'][64:]]),same24_cases=sum(c['onsets']['first_same24_window_start'] is not None for c in cases),same24_probe_summary=summarize([a['self_fed'] for c in cases for a in c['same24_probes']]),pitch_diff_at_first=sum(c['first_pitch_difference_within32']==0 for c in cases),full_event_diff_at_first=sum(c['first_full_event_difference_within32']==0 for c in cases));results.append(result);print(arm['seed'],arm['variant'],'repeat modes source/first/last',*[round(result[key]['repeat_mode_fraction'],3) for key in ['source_fed32','self_fed_first32','self_fed_last32']],flush=True)
 train_summary=dict(n=len(train),zero_interval_tail_counts={str(k):support[k][(0,)*k] for k in [2,4,8]},distinct_tails={str(k):len(support[k]) for k in [2,4,8]});report=dict(protocol_sha256=sha(outpath),results=results,training_contexts=train_summary,all120raw_replays_exact=True,all120initial_conditionals_exact=True,weights_unchanged=True,optimizer_updates=0,installed=False,music_quality_verified=False,limitations='Repeated regression data, ordinal alignment after timing/pitch divergence. Tail support ignores rhythm, harmony, key and dynamics; novelty and confidence are diagnostics, not cause or musical quality. No counterfactual correct-note labels inferred. No runtime correction or source retrieval.');(ROOT/'training/reports/context-divergence-v114-audit.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
