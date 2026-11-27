"""Unfiltered genuine24-note source chains for TRAIN-only future supervision."""
import gzip,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('mining',ROOT/'scripts/prepare-source-pairs-v360.py');p=importlib.util.module_from_spec(sp);sp.loader.exec_module(p)
R=p.R;A=ROOT/'training/research-archives/real-future-v361'
def main():
 A.mkdir(exist_ok=True);path=p.n.e.DATA/'positions.json.gz';positions=json.loads(gzip.decompress(path.read_bytes()));lookup={(x['group'],x['line'],x['target_index']):x for x in positions};assert len(lookup)==len(positions);out=[];counts={}
 for index,r in enumerate(positions):
  if len(r['input'])<2:continue
  chain=[lookup.get((r['group'],r['line'],r['target_index']+j)) for j in range(24)]
  if any(x is None for x in chain):continue
  history=list(r['input']);future=[]
  for x in chain:
   w=min(len(history),len(x['input']));assert [p.identity(n) for n in history[-w:]]==[p.identity(n) for n in x['input'][-w:]];future.append(x['target']);history.append(x['target'])
  out.append(dict(source_position=index,group=r['group'],line=r['line'],target_index=r['target_index'],future=future));counts[r['group']]=counts.get(r['group'],0)+1
 assert len(counts)==5 and all(v>=32 for v in counts.values());dest=A/'rows.json.gz';dest.write_bytes(gzip.compress(json.dumps(out,separators=(',',':')).encode(),mtime=0));p.write(R/'real-future-v361-preparation.json',dict(complete=True,optimizer_updates=0,implementation_sha256=p.sha(Path(__file__)),source_sha256=p.sha(path),rows_archive=dest.name,rows_sha256=p.sha(dest),positions=len(out),by_group=counts,horizons=[2,4,8,16],labels='Only actual target_index+j within same admittedTRAINgroup andline; all24targets and overlapping past checked. No generatednegative, patternfilter, invented successor or DEV future. Legitimate repeated notes retained. This differs from failedfivegroupnegativecoveragev360; no relaxed negative criterion.',installed=False));print('PREPARED',len(out),counts,flush=True)
if __name__=='__main__':main()
