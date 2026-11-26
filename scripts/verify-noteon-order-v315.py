"""Verify all order comparison structures and reproduce selected pairs."""
import contextlib,importlib.util,io,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('study',ROOT/'scripts/compare-noteon-order-v315.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s);prev=s.prev
from training.studio_task_learning import flags

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);r=json.loads((ROOT/'training/reports/noteon-order-v315-comparison.json').read_text());p=json.loads((ROOT/'training/reports/noteon-order-v315-protocol.json').read_text());assert prev.sha(ROOT/'scripts/compare-noteon-order-v315.py')==p['implementation_sha256'];cases,parent=prev.prior.cases_and_parent();assert cases==p['cases'];pairs=0
 for row in r['records']:
  assert len(row['pairs'])==24 and row['flags']==flags([x['on']['pitch'] for x in row['pairs']])
  if row['order']=='ipvt':assert row['pairs']==next(x for x in parent if x['name']==row['name'])['pairs']
  for pair in row['pairs']:assert pair['on']['inst']==pair['off']['inst']==1 and pair['on']['pitch']==pair['off']['pitch'] and pair['on']['vel']>0 and pair['off']['vel']==0 and pair['off']['time']>0;pairs+=1
 for summary in r['summaries']:
  rows=[x for x in r['records'] if x['order']==summary['order'] and x['suite']==summary['suite']];assert len(rows)==summary['n'];assert {k:sum(x['flags'][k] for x in rows) for k in summary['flags']}==summary['flags']
 obj,_=prev.prior.previous.prior.loader.safe_checkpoint();core=prev.prior.previous.prior.loader.core_module();model=core.Notochord(**obj['kw']['model']);model.load_state_dict(obj['model_state'],strict=True);model.eval();count=0
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for order in ('ipvt','ivpt'):
   for c in cases:
    if c['name'] not in ('legacy-case10-stream17','short1-input0-stream17','short2-input9-stream17','Rieding-movement1-stream17'):continue
    actual=s.generate(model,c,core,order);assert actual==next(x for x in r['records'] if x['name']==c['name'] and x['order']==order);count+=24
 assert pairs==5280 and count==192;out=dict(complete=True,optimizer_updates=0,all_pairs_structurally_checked=pairs,selected_pairs_regenerated_exact=count,other5088pairs_not_independently_regenerated=True,ipvt_baseline_pairs_exact=2640,installed=False,musicality_verified=False)
 (ROOT/'training/reports/noteon-order-v315-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
