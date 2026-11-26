"""Recheck all raw macro outcomes and regenerate selected sampled/greedy cases."""
import importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sp=importlib.util.spec_from_file_location('e',ROOT/'scripts/evaluate-macro-native-v325.py');e=importlib.util.module_from_spec(sp);sp.loader.exec_module(e);t=e.t
from training.macro_note_model_v324 import MacroNoteModel
from training.studio_task_learning import flags

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);p=json.loads((ROOT/'training/reports/macro-native-v325-protocol.json').read_text());assert t.sha(ROOT/'scripts/evaluate-macro-native-v325.py')==p['implementation_sha256'];trained=json.loads((ROOT/'training/reports/macro-model-v324-training.json').read_text());r=json.loads((ROOT/'training/reports/macro-native-v325-evaluation.json').read_text());vocab=json.loads((ROOT/'training/research-archives/macro-notes-v323/train-vocabulary.json').read_text());cases={c['name']:c for c in p['cases']};checked=0;regenerated=0
 for run in r['results']:
  for row in run['sample']+run['greedy']:
   assert len(row['pairs'])==24 and row['flags']==flags([x['on']['pitch'] for x in row['pairs']]);velocity=cases[row['name']]['events'][-2]['vel']
   for pair in row['pairs']:assert pair['on']['pitch']==pair['off']['pitch'] and 0<=pair['on']['pitch']<128 and pair['on']['inst']==pair['off']['inst']==1 and pair['on']['vel']==velocity and pair['off']['vel']==0 and pair['on']['time']>=0 and pair['off']['time']>0;checked+=1
  for summary in run['summaries']:
   rows=[x for x in run['sample' if summary['mode']=='sample' else 'greedy'] if x['suite']==summary['suite']];assert len(rows)==summary['n'];assert {k:sum(x['flags'][k] for x in rows) for k in summary['flags']}==summary['flags']
  cp=next(x for x in trained['results'] if x['seed']==run['seed'])['checkpoints'][-1];assert t.sha(Path(cp['weights']))==cp['weight_sha256'];model=MacroNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']));model.load_state_dict(load_file(cp['weights']),strict=True);model.eval()
  with torch.inference_mode():
   for mode,key in [('sample','sample'),('greedy','greedy')]:
    for name in ('legacy-case10-stream17','short1-input0-stream17','short2-input9-stream17','Rieding-movement1-stream17'):
     actual=e.generate(model,cases[name],vocab,mode);assert actual==next(x for x in run[key] if x['name']==name);regenerated+=24
 out=dict(complete=True,optimizer_updates=0,all_native_pairs_structurally_checked=checked,selected_pairs_regenerated_exact=regenerated,other_native_pairs_not_independently_regenerated=True,zero_or_negative_generated_durations=0,scope='Positive-durationlabelspaceguaranteesvalidity,notmusicality. Maclatencynotcertified.',installed=False)
 (ROOT/'training/reports/macro-native-v325-verification.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
