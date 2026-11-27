"""Check every extended pair and its24-step prefix; regenerate selected exact cases."""
import gzip,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('audit',ROOT/'scripts/audit-exact-prefix64-v359.py');a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a);n=a.n
vp=importlib.util.spec_from_file_location('checks',ROOT/'scripts/verify-lengths-v351.py');v=importlib.util.module_from_spec(vp);vp.loader.exec_module(v)

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);report=json.loads((n.R/'exact-prefix64-v359-audit.json').read_text());protocol=json.loads((n.R/'exact-prefix64-v359-protocol.json').read_text());assert protocol['implementation_sha256']==n.p.sha(ROOT/'scripts/audit-exact-prefix64-v359.py') and protocol['native_implementation_sha256']==n.p.sha(ROOT/'scripts/train-observed-progress-v358.py');assert protocol['training_sha256']==n.p.sha(n.R/'observed-progress-v358-training.json');np=json.loads((n.R/'macro-native-v325-protocol.json').read_text());names=set(np['greedy_unique_case_names']);cases={x['name']:x for x in np['cases'] if x['name'] in names};vocab=json.loads((n.e.DATA/'train-vocabulary.json').read_text());pairs=prefixpairs=regen=0
 for item in report['results']:
  r=json.loads((n.R/f"observed-progress-v358-{'zero' if item['arm']=='initial' else item['arm']}-{item['seed']}.json").read_text());path=a.A/item['archive'];assert n.p.sha(path)==item['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));assert len(rows)==55 and {x['name'] for x in rows}==set(cases)
  info=r['baseline_native'] if item['arm']=='initial' else r['native'];original=json.loads(gzip.decompress((n.A/info['archive']).read_bytes()))['greedy'];original={x['name']:x for x in original};maximum=bad=same8=ab8=0
  for row in rows:
   ps=[x['on']['pitch'] for x in row['pairs']];assert len(ps)==64 and row['pairs'][:24]==original[row['name']]['pairs'];prefixpairs+=24;assert row['flags']==v.v.flags(ps) and row['visible']==v.v.checks.independent_visible([x['pitch'] for x in cases[row['name']]['events'][::2]],ps);m=max(len(list(g)) for _,g in n.itertools.groupby(ps));maximum=max(maximum,m);bad+=int(m>=24);same8+=int(row['flags']['same8']);ab8+=int(row['flags']['alternating8'])
   for pair in row['pairs']:
    x,y=pair['on'],pair['off'];assert x['inst']==y['inst']==1 and x['pitch']==y['pitch'] and 0<=x['pitch']<128 and x['vel']>0 and y['vel']==0 and x['time']>=0 and y['time']>0;pairs+=1
  assert maximum==item['max_generated_same'] and bad==item['cases_generated24'] and same8==item['Same8'] and ab8==item['AB8']
  with tarfile.open(n.A/r['archive']) as tf:model=n.p.make(vocab,load(tf.extractfile('initial.safetensors' if item['arm']=='initial' else 'model.safetensors').read()),item['arm']!='zero')
  model.eval();selected=[rows[0],rows[-1],next(x for x in rows if x['name']=='short2-input9-stream17')]
  for row in selected:assert n.e.attach(n.generate(model,cases[row['name']],vocab,'greedy',64),cases[row['name']])==row;regen+=64
  print('VERIFIED',item['arm'],item['seed'],flush=True)
 assert pairs==21120 and prefixpairs==7920 and regen==1152;n.p.write(n.R/'exact-prefix64-v359-verification.json',dict(complete=True,optimizer_updates=0,all_extended_pairs_checked=pairs,all24step_prefix_pairs_match_frozen_originals=prefixpairs,selected_extended_pairs_regenerated_exact=regen,other_extended_pairs_not_independently_regenerated=True,exact_pitch_duration_gap_velocity_inputs_preserved=True,installed=False,musicality_verified=False))
if __name__=='__main__':main()
