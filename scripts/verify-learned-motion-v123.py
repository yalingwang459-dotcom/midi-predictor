#!/usr/bin/env python3
"""Independent whole-pool category reconstruction and cold probability verification."""
import gzip,hashlib,importlib.util,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.register_written_attack import RegisterWrittenModel,batch

def sha(b):return hashlib.sha256(b).hexdigest()
def module(n,p):
 s=importlib.util.spec_from_file_location(n,ROOT/p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);a=module('audit_verify123','scripts/audit-learned-motion-v123.py');rows,old,horn,_,new,views,_,_,_,_,_,ds,ws,hashes=a.setup();ids=old+horn+new;summary=ROOT/'training/reports/learned-motion-v123-audit.json';report=json.loads(summary.read_text());raw=gzip.decompress((ROOT/report['details_archive']).read_bytes());assert sha(raw)==report['details_uncompressed_sha256'];r=json.loads(raw);pf=ROOT/'training/reports/learned-motion-v123-protocol.json';p=json.loads(pf.read_text());assert sha(pf.read_bytes())==r['protocol_sha256']==report['protocol_sha256'];assert p['source_hashes']==hashes and len(ids)==21933;assert sha((ROOT/'training/reports/complete-expansion-v121-training.json').read_bytes())==p['training_report_sha256'];assert len(r['results'])==len(p['models'])==4;dv={v:i for i,v in enumerate(ds)};wv={v:i for i,v in enumerate(ws)};total=0;maxdiff=0.
 def cat(d,s):return 'same_pitch' if d==0 else 'opposite_direction' if d*s<0 else 'same_direction_step' if abs(d)<=2 else 'same_direction_larger_interval'
 for result,modelinfo,compact in zip(r['results'],p['models'],report['results']):
  assert {k:result[k] for k in modelinfo}==modelinfo;assert {k:v for k,v in result.items() if k!='details'}==compact;assert [d['record_index'] for d in result['details']]==ids;path=ROOT/modelinfo['weight_path'];assert sha(path.read_bytes())==modelinfo['weight_sha256'];m=RegisterWrittenModel(len(ds),len(ws));m.load_state_dict(load_file(str(path)));m.eval();details={d['record_index']:d for d in result['details']}
  with torch.no_grad():
   for first in range(0,len(ids),256):
    selected=ids[first:first+256];x,n,y,anchors=batch(rows,selected,views,dv,wv);logits=m(x,n)[0];classes=torch.arange(255)[None,:];logits=logits.masked_fill((anchors[:,None]+classes-127<0)|(anchors[:,None]+classes-127>127),-1e9);probabilities=logits.softmax(-1).tolist();pred=(logits.argmax(-1)-127).tolist()
    for j,i in enumerate(selected):
     row=rows[i];d=details[i];ps=[t['pitch'] for t in row['observed'] if t['pitch'] is not None];same=1
     for prev in ps[-2::-1]:
      if prev!=ps[-1]:break
      same+=1
     direction=0 if len(ps)<2 else (ps[-1]>ps[-2])-(ps[-1]<ps[-2]);run=0
     for offset in range(len(ps)-1,0,-1):
      delta=ps[offset]-ps[offset-1]
      if abs(delta) in (1,2) and ((delta>0)-(delta<0))==direction:run+=1
      else:break
     assert d['motion']==dict(anchor=ps[-1],direction=direction,step_intervals=run,equal_attacks=same);assert d['target_delta']==row['target']['pitch']-ps[-1];assert d['mode_delta']==pred[j];assert (d['work'],d['line'],d['source_target_event_index'])==(row['canonical_work'],row['source_line'],row['source_target_event_index']);computed=defaultdict(float)
     if direction:
      for c,prob in enumerate(probabilities[j]):computed[cat(c-127,direction)]+=prob
     assert set(computed)==set(d['direction_mass'])
     for key,value in computed.items():maxdiff=max(maxdiff,abs(value-d['direction_mass'][key]));assert abs(value-d['direction_mass'][key])<1e-5
     assert abs(probabilities[j][127]-d['equal_mass']['repeat'])<1e-5 and abs(sum(probabilities[j])-1)<1e-5;assert abs(d['equal_mass']['exit']+d['equal_mass']['repeat']-1)<1e-12;total+=1
  for cohort,pool in dict(old=old,horn=horn,complete=new).items():
   for family,cutoffs in [('direction',p['step_tail_thresholds']),('equal',p['equal_attack_thresholds'])]:
    for threshold in cutoffs:
     sub=[details[i] for i in pool if details[i]['motion']['step_intervals' if family=='direction' else 'equal_attacks']>=threshold];actual=Counter();modes=Counter();matrix=Counter();sums=Counter();winners=Counter();disagreements=0
     for d in sub:
      truth=cat(d['target_delta'],d['motion']['direction']) if family=='direction' else ('repeat' if d['target_delta']==0 else 'exit');mode=cat(d['mode_delta'],d['motion']['direction']) if family=='direction' else ('repeat' if d['mode_delta']==0 else 'exit');mass=d['direction_mass' if family=='direction' else 'equal_mass'];actual[truth]+=1;modes[mode]+=1;matrix[truth+' -> '+mode]+=1
      for k,v in mass.items():sums[k]+=v
      win=max(mass,key=mass.get);winners[win]+=1;disagreements+=win!=mode
     expected=result['cohorts'][cohort][family][str(threshold)];assert expected['n']==len(sub) and expected['actual']==dict(actual) and expected['pitch_mode_categories']==dict(modes) and expected['confusion']==dict(matrix);assert expected['largest_probability_group_counts']==dict(winners) and expected['single_pitch_mode_differs_from_largest_group']==disagreements
     assert expected['mean_category_probability']==({k:v/len(sub) for k,v in sums.items()} if sub else {})
  print('VERIFIED',result['seed'],result['variant'],flush=True)
 (ROOT/'training/reports/learned-motion-v123-verification.json').write_text(json.dumps(dict(all_checks_passed=True,audit_summary_sha256=sha(summary.read_bytes()),independent_source_context_predictions=total,max_probability_group_difference=maxdiff,all_category_confusions_reconstructed=True,models_unchanged=True,optimizer_updates=0,installed=False),indent=2)+'\n')
if __name__=='__main__':main()
