"""Post-trial exact original-prefix extension, preserving rhythm/velocity as well as pitch."""
import gzip,importlib.util,json,sys,tarfile
from pathlib import Path
from safetensors.torch import load
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-observed-progress-v358.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
R=n.R;A=ROOT/'training/research-archives/exact-prefix64-v359'

def main():
 A.mkdir(exist_ok=True);torch.use_deterministic_algorithms(True);torch.set_num_threads(1);np=json.loads((R/'macro-native-v325-protocol.json').read_text());names=set(np['greedy_unique_case_names']);cases=[x for x in np['cases'] if x['name'] in names];assert len(cases)==55;protocol=dict(date='2026-11-27',optimizer_updates=0,implementation_sha256=n.p.sha(Path(__file__)),native_implementation_sha256=n.p.sha(ROOT/'scripts/train-observed-progress-v358.py'),training_sha256=n.p.sha(R/'observed-progress-v358-training.json'),case_sha256=n.p.sha(R/'macro-native-v325-protocol.json'),scope='Supplementary post-trial64step extension of ALL55 original ordinarygreedyinputs, exact pitch/duration/gap/velocity. Earlier8probe family used.75secondnotes, originalC4case.375secondnotes; it cannot stand in for exact prefix. Frozen after354/358results, before these extended outputs. Not revised preregistered gates or newblindworks. No labels or training.',frozen_before_extended_queries=True,installed=False);n.e.c.t.b.t.role.freeze(R/'exact-prefix64-v359-protocol.json',protocol);vocab=json.loads((n.e.DATA/'train-vocabulary.json').read_text());results=[]
 for seed in (17,29):
  for arm in ('initial','zero','progress'):
   r=json.loads((R/f"observed-progress-v358-{'zero' if arm=='initial' else arm}-{seed}.json").read_text());path=n.A/r['archive'];assert n.p.sha(path)==r['archive_sha256']
   with tarfile.open(path) as tf:state=load(tf.extractfile('initial.safetensors' if arm=='initial' else 'model.safetensors').read())
   model=n.p.make(vocab,state,arm!='zero');model.eval();rows=[n.e.attach(n.generate(model,c,vocab,'greedy',64),c) for c in cases];path=A/f'{arm}-{seed}.json.gz';path.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0));maximum=max(max(len(list(g)) for _,g in n.itertools.groupby([x['on']['pitch'] for x in row['pairs']])) for row in rows);bad=sum(any(len(list(g))>=24 for _,g in n.itertools.groupby([x['on']['pitch'] for x in row['pairs']])) for row in rows);c4=next(x for x in rows if x['name']=='short2-input9-stream17');ps=[x['on']['pitch'] for x in c4['pairs']];runs=[dict(pitch=p,length=len(list(g))) for p,g in n.itertools.groupby(ps)];summary=dict(seed=seed,arm=arm,archive=path.name,sha256=n.p.sha(path),n=55,max_generated_same=maximum,cases_generated24=bad,Same8=sum(r['flags']['same8'] for r in rows),AB8=sum(r['flags']['alternating8'] for r in rows),exact_C4_prefix_runs=runs);results.append(summary);print(arm,seed,'max',maximum,'24cases',bad,'C4',runs,flush=True)
 n.p.write(R/'exact-prefix64-v359-audit.json',dict(complete=True,optimizer_updates=0,new_evaluation_note_pairs=21120,results=results,installed=False,musicality_verified=False))
if __name__=='__main__':main()
