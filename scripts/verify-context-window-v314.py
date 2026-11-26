"""Check all controls/structures, reexecute selected context interventions."""
import importlib.util,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('study',ROOT/'scripts/compare-context-window-v314.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s);prev=s.prev
from training.studio_task_learning import flags

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);r=json.loads((ROOT/'training/reports/context-window-v314-comparison.json').read_text());p=json.loads((ROOT/'training/reports/context-window-v314-protocol.json').read_text());assert prev.sha(ROOT/'scripts/compare-context-window-v314.py')==p['implementation_sha256'] and prev.sha(ROOT/'training/reports/context-clock-v313-audit.json')==p['frozen_audit_sha256'];cases={x['name']:x for x in p['cases']};specs=[x for x in s.audit.model_specs() if x['label'] in ('parent','retention17','phase29')];lookup={(x['model'],x['name'],x['mode']):x for x in r['records']};assert len(lookup)==72;total=0;exact=0;baseline=0;prefix=0
 for spec in specs:
  for name,c in cases.items():
   full=lookup[spec['label'],name,'continuous_full_zero'];reset=lookup[spec['label'],name,'reset_full_zero'];window=lookup[spec['label'],name,'window16_zero'];assert full['pairs']==reset['pairs'];exact+=24
   if c['events'][0]['time']==0:assert full['pairs']==next(x for x in spec['records'] if x['name']==name)['pairs'];baseline+=24
   count=sum((len(c['events'])//2+step)<=16 for step in range(24));assert full['pairs'][:count]==window['pairs'][:count];prefix+=count
   for row in (full,reset,window):
    assert len(row['pairs'])==24 and row['flags']==flags([pair['on']['pitch'] for pair in row['pairs']])
    assert row['observed_context_notes']==[min(len(c['events'])//2+step,16) if row['mode']=='window16_zero' else len(c['events'])//2+step for step in range(24)]
    for pair in row['pairs']:assert pair['on']['inst']==pair['off']['inst']==1 and pair['on']['pitch']==pair['off']['pitch'] and 0<=pair['on']['pitch']<128 and pair['on']['vel']>0 and pair['off']['vel']==0 and pair['on']['time']>=0 and pair['off']['time']>0;total+=1
 for summary in r['summaries']:
  rows=[row for row in r['records'] if row['model']==summary['model'] and row['mode']==summary['mode']];assert len(rows)==summary['n']==8;assert {k:sum(x['flags'][k] for x in rows) for k in summary['flags']}==summary['flags']
 assert (total,exact,baseline,prefix)==(1728,576,432,276);obj,_=prev.prior.previous.prior.loader.safe_checkpoint();core=prev.prior.previous.prior.loader.core_module();replayed=0
 with torch.inference_mode():
  for spec in specs:
   state=dict(obj['model_state'])
   if spec['delta']:
    cp=spec['delta'];assert prev.sha(Path(cp['delta']))==cp['delta_sha256'];state.update(prev.load_file(cp['delta']))
   model=core.Notochord(**obj['kw']['model']);model.load_state_dict(state,strict=True);model.eval()
   for name in ('legacy-case10-stream17','short2-input9-stream17'):
    for mode in p['modes']:
     actual=s.generate(model,cases[name],core,mode);expected=lookup[spec['label'],name,mode];assert actual=={k:v for k,v in expected.items() if k!='model'};replayed+=24
   assert all(torch.equal(value,state[name]) for name,value in model.named_parameters())
 out=dict(complete=True,optimizer_updates=0,main_counterfactual_sampled_pairs=1728,independently_regenerated_verification_pairs=replayed,other1296main_pairs_not_independently_regenerated=True,all_main_pairs_structurally_checked=total,full_reset_control_pairs_exact=exact,frozen_zero_clock_pairs_exact=baseline,pretruncation_pairs_exact=prefix,all_parameters_unchanged=True,installed=False,musicality_verified=False)
 (ROOT/'training/reports/context-window-v314-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
