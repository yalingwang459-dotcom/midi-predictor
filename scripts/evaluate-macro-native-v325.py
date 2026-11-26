"""Raw complete-note rollouts: learned categorical heads, no repeat correction."""
import importlib.util,json,sys,time
from pathlib import Path
from fractions import Fraction
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('train',ROOT/'scripts/train-macro-notes-v324.py');t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
from training.macro_note_model_v324 import MacroNoteModel,note_arrays,qfloat
from training.studio_task_learning import flags

def generate(model,case,vocab,mode='sample'):
 history=[]
 for on,off in zip(case['events'][::2],case['events'][1::2]):
  assert on['pitch']==off['pitch'] and on['vel']>0 and off['vel']==0 and off['time']>0
  history.append(dict(pitch=on['pitch'],velocity=on['vel'],wait_quarters=str(Fraction(str(on['time']))*Fraction(4,3)) if history else '0',duration_quarters=str(Fraction(str(off['time']))*Fraction(4,3))))
 rng=torch.Generator().manual_seed(case['seed']);pairs=[]
 with torch.inference_mode():
  for _ in range(24):
   p,i,n,l=note_arrays(history);h=model.encode(p[None],i[None],n[None],torch.tensor([l]))
   if mode=='sample':pitch,d,w=model.sample_heads(h,rng)
   else:
    pitch=int(model.pitch(h).argmax());c=h+model.next_pitch(torch.tensor([pitch]));d=int(model.duration(c.tanh()).argmax());w=int(model.wait((c+model.duration_emb(torch.tensor([d]))).tanh()).argmax())
   duration=vocab['duration_quarters'][d];wait=vocab['wait_quarters'][w];velocity=history[-1]['velocity'];on=dict(inst=1,pitch=pitch,vel=velocity,time=qfloat(wait)*.75);off=dict(inst=1,pitch=pitch,vel=0,time=qfloat(duration)*.75);assert 0<=pitch<128 and on['time']>=0 and off['time']>0;pairs.append(dict(on=on,off=off));history.append(dict(pitch=pitch,velocity=velocity,wait_quarters=wait,duration_quarters=duration))
 return dict(name=case['name'],suite=case['suite'],mode=mode,pairs=pairs,flags=flags([p['on']['pitch'] for p in pairs]))

def main():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(1);vocab=json.loads((ROOT/'training/research-archives/macro-notes-v323/train-vocabulary.json').read_text());cases,_=t.prior.prev.prior.cases_and_parent();unique=[];seen=set()
 for c in cases:
  key=tuple((e['pitch'],e['vel'],0. if j==0 else e['time']) for j,e in enumerate(c['events']))
  if key not in seen:seen.add(key);unique.append(c)
 protocol=dict(date='2026-11-26',frozen_before_inspecting_candidate_metrics=True,training_already_completed_before_this_eval_protocol=True,cases=cases,greedy_unique_case_names=[c['name'] for c in unique],sampling='24notes,seededfullsoftmax1.0PthenpositiveDurationthenWait,all128pitches,velocitycopiedlast. Greedyseparateunique-inputdiagnostic,notprimarysampler.',representation='Statelesslast16complete-noteinput,firstwait0/intervalNone,pos0..15;learnedquarter-duration/waittokens. NoNoteOffhead,rhythmfloor,cap,reroll,pitchbanorrepair.',acceptance='Systemcomparison,differentarchitecturefromNotochord:bothseedsretainpretrainedknownNoteOnparentPcorrect/NLLat1/2/16andoldL16cohorts;rawsampleprimary80/short30Same8/AB8notregressvsparent;all110complete. Greedyauditreportedseparately. OOVwaitcoverageexplicit;nomusicality/Maclatency/solorepertoirecertification.',training_sha256=t.sha(ROOT/'training/reports/macro-model-v324-training.json'),model_sha256=t.sha(ROOT/'training/macro_note_model_v324.py'),implementation_sha256=t.sha(Path(__file__)),optimizer_updates=0,installed=False)
 pp=ROOT/'training/reports/macro-native-v325-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 trained=json.loads((ROOT/'training/reports/macro-model-v324-training.json').read_text());baseline=json.loads((ROOT/'training/reports/noteon-task-v317-parent.json').read_text());results=[];gates=[]
 for run in trained['results']:
  if run['label']=='diagnostic':continue
  cp=run['checkpoints'][-1];assert t.sha(Path(cp['weights']))==cp['weight_sha256'];model=MacroNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']));model.load_state_dict(load_file(cp['weights']),strict=True);model.eval();sample=[generate(model,c,vocab) for c in cases];greedy=[generate(model,c,vocab,'greedy') for c in unique];summary=[];fail=[]
  for domain,old_domain in [('old','vocal'),('new','instrumental')]:
   for length in ('1','2','16'):
    a=run['development'][domain][length];b=baseline['source']['native128'][old_domain][length]
    if a['correct']<b['correct']:fail.append(domain+'/L'+length+'/correct')
    if a['pitch_nll']>b['mean_nll']+1e-7:fail.append(domain+'/L'+length+'/P_NLL')
  for b in baseline['source']['native128']['vocal']['16']['source_fullhistory_cohorts']:
   if run['development']['old']['16']['cohorts'][b['kind']]['correct']<b['correct']:fail.append('old/L16/'+b['kind'])
  for suite in ('primary80','short30'):
   rows=[r for r in sample if r['suite']==suite];counts={k:sum(r['flags'][k] for r in rows) for k in ('same4','same8','alternating8')};summary.append(dict(mode='sample',suite=suite,n=len(rows),flags=counts))
   for k in ('same8','alternating8'):
    if counts[k]>sum(r['flags'][k] for r in baseline['native'] if r['suite']==suite):fail.append(suite+'/'+k)
   rows=[r for r in greedy if r['suite']==suite];summary.append(dict(mode='greedy_unique',suite=suite,n=len(rows),flags={k:sum(r['flags'][k] for r in rows) for k in counts}))
  # Cloud CPU timing only; include tensor construction, exclude loading/network.
  measured=[]
  with torch.inference_mode():
   history=[dict(pitch=60+j%7,velocity=80,wait_quarters='0',duration_quarters='1/2') for j in range(16)]
   for j in range(110):
    start=time.perf_counter();p,i,n,l=note_arrays(history);h=model.encode(p[None],i[None],n[None],torch.tensor([l]));model.sample_heads(h,torch.Generator().manual_seed(100+j));elapsed=(time.perf_counter()-start)*1000
    if j>=10:measured.append(elapsed)
  results.append(dict(seed=run['seed'],parameters=run['parameters'],sample=sample,greedy=greedy,summaries=summary,cloud_cpu_warm_median_ms=sorted(measured)[50],cloud_cpu_warm_p95_ms=sorted(measured)[94],Mac_latency_certified=False));gates.append(dict(seed=run['seed'],passes_all=not fail,failures=fail));print('EVALUATED',run['seed'],summary,flush=True)
 out=dict(complete=True,optimizer_updates=0,primary_native_pairs=2*110*24,greedy_native_pairs=2*len(unique)*24,results=results,acceptance=gates,both_seeds_pass=all(g['passes_all'] for g in gates),installed=False,musicality_verified=False)
 (ROOT/'training/reports/macro-native-v325-evaluation.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
