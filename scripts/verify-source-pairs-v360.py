"""Audit rejected preference-mining data without relaxing its five-group coverage gate."""
import gzip,importlib.util,json,sys,tarfile,collections
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('prep',ROOT/'scripts/prepare-source-pairs-v360.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)
def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);report=json.loads((p.R/'source-pairs-v360-preparation.json').read_text());protocol=json.loads((p.R/'source-pairs-v360-protocol.json').read_text());assert protocol['implementation_sha256']==p.sha(ROOT/'scripts/prepare-source-pairs-v360.py');path=p.n.e.DATA/'positions.json.gz';assert p.sha(path)==protocol['source_sha256'];positions=json.loads(gzip.decompress(path.read_bytes()));lookup={(r['group'],r['line'],r['target_index']):r for r in positions};vocab=json.loads((p.n.e.DATA/'train-vocabulary.json').read_text());verified=0;stats={}
 for seed in (17,29):
  info=report['results'][str(seed)];path=p.A/info['archive'];assert p.sha(path)==info['sha256'];pairs=json.loads(gzip.decompress(path.read_bytes()));counts=collections.Counter();unique=collections.defaultdict(set);patterncounts=collections.Counter();parent=json.loads((p.R/f'observed-progress-v358-progress-{seed}.json').read_text())
  assert protocol['parents'][str(seed)]==p.sha(p.R/f'observed-progress-v358-progress-{seed}.json') and p.sha(p.n.A/parent['archive'])==parent['archive_sha256']
  with tarfile.open(p.n.A/parent['archive']) as tf:model=p.n.p.make(vocab,load(tf.extractfile('model.safetensors').read()),True)
  model.eval()
  for pair in pairs:
   source=positions[pair['source_position']];assert pair['prefix']==source['input'][-pair['requested_length']:];assert len(pair['positive'])==len(pair['negative'])==24
   for j,note in enumerate(pair['positive']):assert note==lookup[pair['group'],pair['line'],pair['target_index']+j]['target']
   assert not any(p.pattern([x['pitch'] for x in pair['positive']])[k] for k in ('same16','alternating16'));flags=p.pattern([x['pitch'] for x in pair['negative']]);assert flags==pair['negative_pattern'] and (flags['same16'] or flags['alternating16']);counts[pair['group']]+=1;unique[pair['group']].add((pair['source_position'],tuple(p.identity(x) for x in pair['prefix'])));patterncounts['same16']+=int(flags['same16']);patterncounts['alternating16']+=int(flags['alternating16'])
   case=p.case(pair['prefix'],pair['id']);trace=p.n.generate(model,case,vocab,'greedy',24)
   for note,z in zip(pair['negative'],trace['pairs']):assert note['pitch']==z['on']['pitch'] and float(p.Q(note['duration_quarters']))*.75==z['off']['time'] and float(p.Q(note['wait_quarters']))*.75==z['on']['time']
   verified+=1
  assert dict(counts)=={k:v for k,v in info['counts'].items() if v} and len(pairs)==info['pairs'];assert info['passes_coverage']==all(v>=8 for v in info['counts'].values());stats[str(seed)]=dict(views=info['counts'],unique_position_prefix_pairs={k:len(v) for k,v in unique.items()},patterns=patterncounts)
 assert report['all_coverage_pass'] is False;p.write(p.R/'source-pairs-v360-verification.json',dict(complete=True,optimizer_updates=0,all_pairs_source_and_frozen_negative_verified=verified,all_negative_notes_regenerated_exact=verified*24,five_group_coverage_pass=False,original_preference_trial_not_trained=True,results=stats,installed=False))
if __name__=='__main__':main()
