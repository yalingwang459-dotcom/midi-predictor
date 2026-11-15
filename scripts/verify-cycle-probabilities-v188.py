#!/usr/bin/env python3
"""Independent source/feedback identity, partition and aggregate checks."""
import gzip,hashlib,json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cycle8(p):return len(p)==8 and len(set(p))==2 and all(a==b for a,b in zip(p[2:],p[:-2]))
def check_distribution(d,current,previous):
 assert 0<=d['invalid_pitch_mass']<=1 and 0<=d['entropy_bits']<=math.log2(255)+1e-6
 assert d['argmax_pitch']==d['top5'][0]['pitch']
 assert all(a['probability']>=b['probability'] for a,b in zip(d['top5'],d['top5'][1:]))
 if previous is not None:
  assert d['argmax_returns_previous']==(d['argmax_pitch']==previous)
  if previous!=current:assert abs(sum(d[k] for k in ('invalid_pitch_mass','same_pitch_probability','return_previous_pitch_probability','valid_outside_pair_mass'))-1)<1e-6
def check_aggregate(items,aggregate):
 assert len(items)==aggregate['count'];assert sum(d['argmax_returns_previous'] for d in items)==aggregate['argmax_returns_previous']
 for k in ('return_previous_pitch_probability','valid_outside_pair_mass','entropy_bits','invalid_pitch_mass'):
  assert abs(math.fsum(d[k] for d in items)/len(items)-aggregate[k]['mean'])<1e-10
  assert abs(statistics.median(d[k] for d in items)-aggregate[k]['median'])<1e-10
def main():
 import importlib.util,sys
 sys.path.insert(0,str(ROOT));s=importlib.util.spec_from_file_location('trial187',ROOT/'scripts/train-four-work-v187.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);_,lines,_,_,_,_=m.data();byline={x['line']:x for x in lines}
 report=json.loads((ROOT/'training/reports/cycle-probabilities-v188.json').read_text());folder=ROOT/'training/research-archives/cycle-probabilities-v188';oldfolder=ROOT/'training/research-archives/four-work-v187';checks=[]
 for result in report['results']:
  name=f"{result['arm']}-{result['seed']}";path=folder/(name+'.json.gz');assert sha(path)==result['raw_sha256'];raw=json.loads(gzip.decompress(path.read_bytes()));groups=[[],[]]
  for d in raw['source_contexts']:
   line=byline[d['line']];i=d['source_index'];p=line['seq']['pitch'].tolist();assert p[i]==p[i-2] and p[i]!=p[i-1];truth=line['rows'][i]['target']['pitch'];assert d['true_next_pitch']==truth and d['genuine_extension']==(truth==p[i-1]);check_distribution(d,p[i],p[i-1]);groups[int(d['genuine_extension'])].append(d)
  check_aggregate(groups[0],result['source_exits']);check_aggregate(groups[1],result['source_genuine_extensions']);original=[]
  for suffix in ('feedback','other-feedback'):original.extend(json.loads(gzip.decompress((oldfolder/(name+'-'+suffix+'.json.gz')).read_bytes())))
  assert len(original)==len(raw['feedback'])==result['raw_probes'];loop=[];cases=[]
  for old,new in zip(original,raw['feedback']):
   assert (old.get('line','op50'),old['candidate_index'],old['stop'])==(new['line'],new['candidate_index'],new['stop']);assert len(old['events'])==new['generated_attacks'];assert len(old['decisions'])==len(new['decisions']);i=new['candidate_index'];source=byline[new['line']]['seq']['pitch'].tolist();generated=[e['pitch'] for e in old['events']];onloop=[]
   for step,d in enumerate(new['decisions']):
    current=source[i] if step==0 else generated[step-1];previous=(source[i-1] if i else None) if step==0 else (source[i] if step==1 else generated[step-2]);check_distribution(d,current,previous);assert d['argmax_pitch']==old['decisions'][step]['raw_classes'][0]-127+current;assert d['on_loop']==cycle8(generated[max(0,step-8):step])
    if d['on_loop']:loop.append(d);onloop.append(d)
   if onloop:cases.append(onloop)
  check_aggregate(loop,result['generated_on_loop']);assert len(cases)==result['on_loop_cases']
  for case,summary in zip(cases,result['case_means']):
   assert len(case)==summary['on_loop_decisions'];assert abs(math.fsum(d['return_previous_pitch_probability'] for d in case)/len(case)-summary['return_probability_mean'])<1e-10
  checks.append(dict(seed=result['seed'],arm=result['arm'],source_contexts=len(raw['source_contexts']),raw_probes=len(original),probability_records=len(raw['source_contexts'])+sum(len(x['decisions']) for x in raw['feedback'])));print(checks[-1])
 (ROOT/'training/reports/cycle-probabilities-v188-verification.json').write_text(json.dumps(dict(checks=checks,optimizer_updates=0,scope='Independent source labels, raw output identity, loop membership, probability partitions and aggregation. Not new training or listening approval.'),indent=2)+'\n')
if __name__=='__main__':main()
