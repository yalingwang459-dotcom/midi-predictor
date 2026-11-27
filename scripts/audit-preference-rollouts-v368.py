"""Read-only stale-negative check: likelihood learning versus fresh closed-loop TRAIN rollouts."""
import gzip,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def imp(name,file):
 sp=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
n=imp('trial367','scripts/train-trajectory-preference-v367.py');s=imp('shared366','scripts/prepare-shared-pairs-v366.py')
from training.forecast_fusion_v363 import make
A=ROOT/'training/research-archives/preference-audit-v368'
def main():
 torch.set_num_threads(1);A.mkdir(exist_ok=True);index=json.loads((n.R/'trajectory-preference-v367-training.json').read_text());protocol=json.loads((n.R/'trajectory-preference-v367-protocol.json').read_text());path=s.A/'pairs.json.gz';assert n.sha(path)==protocol['pair_sha256'];pairs=json.loads(gzip.decompress(path.read_bytes()));vocab=json.loads((n.p.p.n.e.DATA/'train-vocabulary.json').read_text());out=[]
 for item in index['results']:
  report=json.loads((n.R/item['report']).read_text());path=n.A/report['archive'];assert n.sha(path)==report['archive_sha256']
  with tarfile.open(path) as tf:model=make(vocab,load(tf.extractfile('model.safetensors').read()),report['seed'],'forecast')
  model.eval();rows=[]
  for j,pair in enumerate(pairs):
   case=s.p.old.case(pair['prefix'],pair['id']);trace=n.p.p.n.generate(model,case,vocab,'greedy',24);new=[x['on']['pitch'] for x in trace['pairs']];old=[x['pitch'] for x in pair['negative']];flags=s.p.old.pattern(new);row=dict(pair_index=j,id=pair['id'],source_position=pair['source_position'],group=pair['group'],old_pitches=old,new_trace=trace,new_pattern=flags,same_pitch_trajectory=new==old)
   with torch.inference_mode():z=n.scores(model,n.paths(pair))
   row['fixed_positive_loglikelihood']=float(z[0]);row['fixed_negative_loglikelihood']=float(z[1]);assert all(x['on']['pitch'] in range(128) and x['off']['time']>0 for x in trace['pairs']);rows.append(row)
  bad=[r for r in rows if r['new_pattern']['same16'] or r['new_pattern']['alternating16']];changed=[r for r in bad if not r['same_pitch_trajectory']];path=A/f"{report['label']}.json.gz";path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));summary=dict(label=report['label'],TRAIN_queries=len(rows),fresh_same16=sum(r['new_pattern']['same16'] for r in rows),fresh_AB16=sum(r['new_pattern']['alternating16'] for r in rows),fresh_any_loop=len(bad),fresh_loop_changed_from_mined_negative=len(changed),unchanged_pitch_trajectory=sum(r['same_pitch_trajectory'] for r in rows),TRAIN_relative_margin=report['mean_TRAIN_relative_margin'],archive=path.name,sha256=n.sha(path));out.append(summary);print('AUDIT',summary,flush=True)
 n.write(n.R/'preference-rollouts-v368-audit.json',dict(complete=True,optimizer_updates=0,implementation_sha256=n.sha(Path(__file__)),source_training_summary_sha256=n.sha(n.R/'trajectory-preference-v367-training.json'),pair_sha256=protocol['pair_sha256'],scope='All77TRAINqueries, same greedy24 engine no repair. Descriptive read-only full rollout versus fixed mined negative. Not independent DEV/listening pass, no extra training or selection. All trajectories regenerated now; fixed score terms recomputed, source identities verifiedv366.',results=out,installed=False,musicality_verified=False))
if __name__=='__main__':main()
