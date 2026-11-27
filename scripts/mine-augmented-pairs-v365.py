"""Prospective TRAIN-only transposed/time-scaled real continuations and frozen loop negatives."""
import collections,gzip,hashlib,importlib.util,json,sys,tarfile
from fractions import Fraction as Q
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('parent',ROOT/'scripts/train-forecast-fusion-v363.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
from training.forecast_fusion_v363 import make
cp=importlib.util.spec_from_file_location('oldmine',ROOT/'scripts/prepare-source-pairs-v360.py');old=importlib.util.module_from_spec(cp);cp.loader.exec_module(old)
R=n.R;A=ROOT/'training/research-archives/augmented-pairs-v365';SHIFTS=(-12,-7,-5,-2,0,2,5,7,12);SCALES=('1/2','1','2')
def transform(note,shift,scale):return dict(pitch=note['pitch']+shift,velocity=note['velocity'],duration_quarters=str(Q(note['duration_quarters'])*Q(scale)),wait_quarters=str(Q(note['wait_quarters'])*Q(scale)))
def pools(positions,rows):
 groups=collections.defaultdict(lambda:collections.defaultdict(list))
 for row in rows:
  positive=row['future'];p=positions[row['source_position']]
  if any(old.pattern([x['pitch'] for x in positive])[k] for k in ('same16','alternating16')):continue
  groups[row['group']][row['line']].append(row)
 out={}
 for group,lines in groups.items():
  for line,items in lines.items():items.sort(key=lambda x:hashlib.sha256(f"{group}:{line}:{x['target_index']}".encode()).hexdigest())
  bases=[];depth=0
  while len(bases)<64:
   added=False
   for line in sorted(lines):
    if depth<len(lines[line]):bases.append(lines[line][depth]);added=True
    if len(bases)==64:break
   if not added:break
   depth+=1
  variants=[]
  for row in bases:
   items=[];past=positions[row['source_position']]['input']
   for length in (2,4,8,16):
    if len(past)<length:continue
    for shift in SHIFTS:
     for scale in SCALES:
      prefix=[transform(x,shift,scale) for x in past[-length:]];positive=[transform(x,shift,scale) for x in row['future']]
      if not all(0<=x['pitch']<128 for x in prefix+positive):continue
      items.append(dict(source_position=row['source_position'],group=group,line=row['line'],target_index=row['target_index'],length=length,shift=shift,scale=scale,prefix=prefix,positive=positive))
   items.sort(key=lambda x:hashlib.sha256(f"{row['source_position']}:{x['length']}:{x['shift']}:{x['scale']}".encode()).hexdigest());variants.append(items)
  ordered=[];depth=0
  while len(ordered)<512:
   added=False
   for items in variants:
    if depth<len(items):ordered.append(items[depth]);added=True
    if len(ordered)==512:break
   if not added:break
   depth+=1
  out[group]=ordered
 return out

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);A.mkdir(exist_ok=True);source=n.p.n.e.DATA/'positions.json.gz';positions=json.loads(gzip.decompress(source.read_bytes()));prep=json.loads((R/'real-future-v361-preparation.json').read_text());futurepath=n.p.chain.A/prep['rows_archive'];assert n.sha(futurepath)==prep['rows_sha256'];rows=json.loads(gzip.decompress(futurepath.read_bytes()));pool=pools(positions,rows);assert len(pool)==5;vocab=json.loads((n.p.n.e.DATA/'train-vocabulary.json').read_text());protocol=dict(date='2026-11-27',optimizer_updates=0,implementation_sha256=n.sha(Path(__file__)),source_sha256=n.sha(source),future_data_sha256=n.sha(R/'real-future-v361-preparation.json'),parents={str(seed):n.sha(R/f'forecast-fusion-v363-forecast-{seed}.json') for seed in (17,29)},shifts=list(SHIFTS),time_scales=list(SCALES),lengths=[2,4,8,16],max_bases_per_group=64,max_candidates_per_group=512,max_selected_pairs_per_group=16,max_pairs_per_original_position=2,min_unique_pairs_per_group=8,min_same16_pairs_per_seed=4,min_groups_with_same16_per_seed=2,
  design='AllTRAINsamefivegroups, verified24realfuture notes, fullprefixavailable, noArban/DEV/testprimers or test-specificpitch. Transpose ALLpast+future pitches bysameoffset, scale ALLdurations/gaps bysamepositivefactor. No modulo pitchwrapping, no changed intervals or rhythmratios; this is dataaugmentation, not newpieces/originaltiming. Mixed source voices allmodeledasinst1. Line/positionhashroundrobin then augmentationhashroundrobin, fixed512cap. Frozenparent greedy24negative selected onlysame16/AB16 versus sourcepositivewithoutthatpattern. Strongpattern-based weakpreference, not arbitrarynegativeornext-noteoracle. Preservev360eight-pairs-per-group condition AND add explicitunisoncoverage; no gate relaxation. Laterpathloss may score pitches only: augmented timing need not be output-vocab class.',frozen_before_mining=True,installed=False)
 n.e.c.t.b.t.role.freeze(R/'augmented-pairs-v365-protocol.json',protocol);result={}
 for seed in (17,29):
  parent=json.loads((R/f'forecast-fusion-v363-forecast-{seed}.json').read_text());archive=n.A/parent['archive'];assert n.sha(archive)==parent['archive_sha256']
  with tarfile.open(archive) as tf:model=make(vocab,load(tf.extractfile('model.safetensors').read()),seed,'forecast')
  model.eval();accepted=[];counts={};attempts={};samegroups=set();samecount=0
  for group in sorted(pool):
   count=attempt=0;perposition=collections.Counter()
   for row in pool[group]:
    if perposition[row['source_position']]>=2:continue
    attempt+=1;name=f"s{row['source_position']}:L{row['length']}:T{row['shift']}:Q{row['scale']}";case=old.case(row['prefix'],name);trace=n.p.n.generate(model,case,vocab,'greedy',24);pattern=old.pattern([x['on']['pitch'] for x in trace['pairs']])
    if not(pattern['same16'] or pattern['alternating16']):continue
    negative=[dict(pitch=z['on']['pitch'],velocity=z['on']['vel'],duration_quarters=str(Q(str(z['off']['time']))*Q(4,3)),wait_quarters=str(Q(str(z['on']['time']))*Q(4,3))) for z in trace['pairs']];accepted.append(dict(**row,id=f'{seed}:{name}',negative=negative,negative_pattern=pattern));count+=1;perposition[row['source_position']]+=1
    if pattern['same16']:samegroups.add(group);samecount+=1
    if count==16:break
   counts[group]=count;attempts[group]=attempt;print('MINED',seed,group,count,'attempts',attempt,'same16total',samecount,flush=True)
  path=A/f'pairs-{seed}.json.gz';path.write_bytes(gzip.compress(json.dumps(accepted,separators=(',',':')).encode(),mtime=0));passed=all(v>=8 for v in counts.values()) and samecount>=4 and len(samegroups)>=2;result[str(seed)]=dict(archive=path.name,sha256=n.sha(path),counts=counts,attempts=attempts,pairs=len(accepted),same16_pairs=samecount,same16_groups=sorted(samegroups),passes_coverage=passed)
 n.write(R/'augmented-pairs-v365-preparation.json',dict(complete=True,optimizer_updates=0,protocol_sha256=n.sha(R/'augmented-pairs-v365-protocol.json'),results=result,all_coverage_pass=all(x['passes_coverage'] for x in result.values()),installed=False,musicality_verified=False))
if __name__=='__main__':main()
