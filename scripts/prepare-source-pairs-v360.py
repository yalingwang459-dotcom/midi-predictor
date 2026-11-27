"""TRAIN-only real continuation versus frozen-parent long-loop preference pairs."""
import collections,gzip,hashlib,importlib.util,json,sys,tarfile
from fractions import Fraction as Q
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('parent',ROOT/'scripts/train-observed-progress-v358.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
R=n.R;A=ROOT/'training/research-archives/source-pairs-v360';H=24;sha=n.p.sha;write=n.p.write

def identity(note):return (note['pitch'],note['velocity'],str(Q(note['duration_quarters'])),str(Q(note['wait_quarters'])))
def pattern(pitches):
 longest=max(len(list(g)) for _,g in n.itertools.groupby(pitches));alternating=max([0]+[j-i for i in range(len(pitches)) for j in range(i+16,len(pitches)+1) if len(set(pitches[i:j]))==2 and all(pitches[k]==pitches[k-2] for k in range(i+2,j))]);return dict(same16=longest>=16,alternating16=alternating>=16,longest_same=longest)

def candidates(positions):
 lookup={(r['group'],r['line'],r['target_index']):r for r in positions};assert len(lookup)==len(positions);out=collections.defaultdict(lambda:collections.defaultdict(list))
 for index,r in enumerate(positions):
  if len(r['input'])<2:continue
  chain=[lookup.get((r['group'],r['line'],r['target_index']+j)) for j in range(H)]
  if any(x is None for x in chain):continue
  history=list(r['input']);future=[]
  for nextrow in chain:
   width=min(len(history),len(nextrow['input']));assert [identity(x) for x in history[-width:]]==[identity(x) for x in nextrow['input'][-width:]];future.append(nextrow['target']);history.append(nextrow['target'])
  if any(pattern([x['pitch'] for x in future])[k] for k in ('same16','alternating16')):continue
  out[r['group']][r['line']].append(dict(source_position=index,group=r['group'],line=r['line'],target_index=r['target_index'],full_past=r['input'],positive=future))
 result={}
 for group,lines in out.items():
  for line,rows in lines.items():rows.sort(key=lambda x:hashlib.sha256(f"{group}:{line}:{x['target_index']}".encode()).hexdigest())
  names=sorted(lines);ordered=[];depth=0
  while len(ordered)<64:
   added=False
   for line in names:
    if depth<len(lines[line]):ordered.append(lines[line][depth]);added=True
    if len(ordered)==64:break
   if not added:break
   depth+=1
  result[group]=ordered
 return result

def case(prefix,name):
 events=[]
 for j,x in enumerate(prefix):events.extend([dict(inst=1,pitch=x['pitch'],vel=x['velocity'],time=0. if j==0 else float(Q(x['wait_quarters']))*.75),dict(inst=1,pitch=x['pitch'],vel=0,time=float(Q(x['duration_quarters']))*.75)])
 return dict(name=name,suite='TRAIN_pair',seed=17,events=events)

def main():
 torch.use_deterministic_algorithms(True);torch.set_num_threads(1);A.mkdir(exist_ok=True);path=n.e.DATA/'positions.json.gz';positions=json.loads(gzip.decompress(path.read_bytes()));pool=candidates(positions);assert len(pool)==5 and all(pool.values());vocab=json.loads((n.e.DATA/'train-vocabulary.json').read_text());protocol=dict(date='2026-11-27',optimizer_updates=0,implementation_sha256=sha(Path(__file__)),source_sha256=sha(path),vocab_sha256=sha(n.e.DATA/'train-vocabulary.json'),parents={str(seed):sha(R/f'observed-progress-v358-progress-{seed}.json') for seed in (17,29)},horizon=24,max_positions_per_group=64,lengths=[2,4,8,16],max_pairs_per_group=16,min_pairs_per_group=8,
 design='Only admittedsoloTRAIN fivegroups, neverArban/DEV/testprefixes. Link24real targets by exact(group,line,target_index+j), verify overlappingpast/fullnotedurations/gaps/pitches. Source-positive cannot contain same16/AB16. Frozen358progressparent greedily produces24notes from exact sourcepast suffix2/4/8/16. Mine only modelnegative same16 orAB16; prefer authentic source continuation as weak corpus+user-pattern preference, not unique musical gold. Deterministic group/line roundrobin positionselection, fixed limit; no test-specific pitch or transposition. Both future training arms must share samepairs. Related v35trajectory margin failed in older representation; no newalgorithm/cure claim.',frozen_before_mining=True,installed=False)
 n.e.c.t.b.t.role.freeze(R/'source-pairs-v360-protocol.json',protocol);results={}
 for seed in (17,29):
  parent=json.loads((R/f'observed-progress-v358-progress-{seed}.json').read_text());archive=n.A/parent['archive'];assert sha(archive)==parent['archive_sha256']
  with tarfile.open(archive) as tf:model=n.p.make(vocab,load(tf.extractfile('model.safetensors').read()),True)
  model.eval();pairs=[];counts={};attempts={}
  for group in sorted(pool):
   count=attempt=0
   for source in pool[group]:
    for length in (2,4,8,16):
     prefix=source['full_past'][-length:];name=f"{source['line']}:{source['target_index']}:L{length}";c=case(prefix,name);trace=n.generate(model,c,vocab,'greedy',24);attempt+=1;ps=[x['on']['pitch'] for x in trace['pairs']];flags=pattern(ps)
     if not(flags['same16'] or flags['alternating16']):continue
     negative=[]
     for z in trace['pairs']:negative.append(dict(pitch=z['on']['pitch'],velocity=z['on']['vel'],wait_quarters=str(Q(str(z['on']['time']))*Q(4,3)),duration_quarters=str(Q(str(z['off']['time']))*Q(4,3))))
     pairs.append(dict(id=f'{seed}:{name}',source_position=source['source_position'],group=group,line=source['line'],target_index=source['target_index'],requested_length=length,prefix=prefix,positive=source['positive'],negative=negative,negative_pattern=flags));count+=1
     if count==16:break
    if count==16:break
   counts[group]=count;attempts[group]=attempt;print('MINED',seed,group,count,'attempts',attempt,flush=True)
  out=A/f'pairs-{seed}.json.gz';out.write_bytes(gzip.compress(json.dumps(pairs,separators=(',',':')).encode(),mtime=0));results[str(seed)]=dict(archive=out.name,sha256=sha(out),counts=counts,attempts=attempts,pairs=len(pairs),passes_coverage=all(x>=8 for x in counts.values()))
 write(R/'source-pairs-v360-preparation.json',dict(complete=True,optimizer_updates=0,protocol_sha256=sha(R/'source-pairs-v360-protocol.json'),results=results,all_coverage_pass=all(x['passes_coverage'] for x in results.values()),installed=False,musicality_verified=False))
if __name__=='__main__':main()
