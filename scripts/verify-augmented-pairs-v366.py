"""Independent exact transform/source and frozen-negative verification before preference training."""
import collections,gzip,importlib.util,json,sys,tarfile
from fractions import Fraction as Q
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('shared',ROOT/'scripts/prepare-shared-pairs-v366.py');s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
p=s.p;n=p.n

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);pre=json.loads((p.R/'augmented-pairs-v365-preparation.json').read_text());proto=json.loads((p.R/'augmented-pairs-v365-protocol.json').read_text());assert proto['implementation_sha256']==n.sha(ROOT/'scripts/mine-augmented-pairs-v365.py');source=n.p.n.e.DATA/'positions.json.gz';assert n.sha(source)==proto['source_sha256'];positions=json.loads(gzip.decompress(source.read_bytes()));future=json.loads((p.R/'real-future-v361-preparation.json').read_text());path=n.p.chain.A/future['rows_archive'];assert n.sha(path)==future['rows_sha256'];lookup={r['source_position']:r for r in json.loads(gzip.decompress(path.read_bytes()))};vocab=json.loads((n.p.n.e.DATA/'train-vocabulary.json').read_text());items=[];verified=0
 for seed in (17,29):
  parent=json.loads((p.R/f'forecast-fusion-v363-forecast-{seed}.json').read_text());assert proto['parents'][str(seed)]==n.sha(p.R/f'forecast-fusion-v363-forecast-{seed}.json');path=n.A/parent['archive'];assert n.sha(path)==parent['archive_sha256']
  with tarfile.open(path) as tf:model=p.make(vocab,load(tf.extractfile('model.safetensors').read()),seed,'forecast')
  model.eval();info=pre['results'][str(seed)];path=p.A/info['archive'];assert n.sha(path)==info['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));counts=collections.Counter();per=collections.Counter();same=0;samegroups=set()
  for row in rows:
   raw=positions[row['source_position']];real=lookup[row['source_position']];assert (row['group'],row['line'],row['target_index'])==(raw['group'],raw['line'],raw['target_index']);assert row['shift'] in proto['shifts'] and row['scale'] in proto['time_scales'] and row['length']==len(row['prefix']);original=raw['input'][-row['length']:]+real['future'];changed=row['prefix']+row['positive'];assert len(original)==len(changed)
   for a,b in zip(original,changed):assert b['pitch']-a['pitch']==row['shift'] and b['velocity']==a['velocity'] and Q(b['duration_quarters'])==Q(a['duration_quarters'])*Q(row['scale']) and Q(b['wait_quarters'])==Q(a['wait_quarters'])*Q(row['scale']) and 0<=b['pitch']<128
   assert not any(p.old.pattern([x['pitch'] for x in row['positive']])[k] for k in ('same16','alternating16'));flags=p.old.pattern([x['pitch'] for x in row['negative']]);assert flags==row['negative_pattern'] and (flags['same16'] or flags['alternating16']);trace=n.p.n.generate(model,p.old.case(row['prefix'],row['id']),vocab,'greedy',24)
   for a,b in zip(row['negative'],trace['pairs']):assert a['pitch']==b['on']['pitch'] and float(Q(a['duration_quarters']))*.75==b['off']['time'] and float(Q(a['wait_quarters']))*.75==b['on']['time']
   counts[row['group']]+=1;per[row['source_position']]+=1;same+=int(flags['same16']);samegroups|={row['group']} if flags['same16'] else set();items.append((seed,row));verified+=1
  assert dict(counts)==info['counts'] and max(per.values())<=2 and same==info['same16_pairs'] and sorted(samegroups)==info['same16_groups'];assert info['passes_coverage']==(all(x>=8 for x in counts.values()) and same>=4 and len(samegroups)>=2)
 shared=json.loads((s.R/'shared-pairs-v366-preparation.json').read_text());sp=json.loads((s.R/'shared-pairs-v366-protocol.json').read_text());assert sp['implementation_sha256']==n.sha(ROOT/'scripts/prepare-shared-pairs-v366.py') and sp['input_preparation_sha256']==n.sha(s.R/'augmented-pairs-v365-preparation.json');path=s.A/shared['archive'];assert n.sha(path)==shared['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));assert rows==s.prepare(items);counts=collections.Counter(r['group'] for r in rows);per=collections.Counter(r['source_position'] for r in rows);assert len({s.query_key(r) for r in rows})==len(rows) and max(per.values())<=2 and all(counts[g]>=8 for g in shared['counts']);same=[r for r in rows if r['negative_pattern']['same16']];assert len(same)>=4 and len({r['group'] for r in same})>=2 and shared['passes_coverage']
 n.write(s.R/'shared-pairs-v366-verification.json',dict(complete=True,optimizer_updates=0,all_raw_pairs_source_transform_and_negative_verified=verified,negative_note_pairs_regenerated_exact=verified*24,shared_unique_pairs=len(rows),all_shared_source_intervals_and_rhythm_ratios_preserved=True,same_unison_and_group_coverage_criteria_retained=True,same_shared_dataset_for_all_training_seeds=True,per_seed_mining_gate_still_failed=not pre['all_coverage_pass'],shared_gate_passes=True,installed=False))
 print('VERIFIED_SHARED',len(rows),'raw',verified,flush=True)
if __name__=='__main__':main()
