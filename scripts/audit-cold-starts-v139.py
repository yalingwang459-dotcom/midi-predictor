#!/usr/bin/env python3
"""Frozen synthetic single-note starts for all eight factorial finals; no targets/training."""
import argparse,gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.relative_pitch_code import RelativePitchCodeModel
from training.register_written_attack import rollout
from training.observed_meter import vector

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true');args=ap.parse_args()
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
 file=ROOT/'training/reports/work-contour-v139-training.json';r=json.loads(file.read_text());assert r['complete'];p=r['protocol'];refs={}
 for name,item in p['references'].items():
  path=ROOT/item['path'];assert sha(path.read_bytes())==item['sha256'];refs[name]=json.loads(path.read_text())
 models=[]
 for seed in (17,29):
  parents={name:next(a for a in v['results'] if a['seed']==seed and (name=='balanced' or a['variant']=='wide')) for name,v in refs.items()}
  parents.update({a['variant']:a for a in r['results'] if a['seed']==seed})
  for name,arm in parents.items():models.append(dict(seed=seed,cell=name,weight_path=arm['curve'][-1]['weight_path'],weight_sha256=arm['curve'][-1]['weight_sha256']))
 protocol=dict(experiment='v139 supplementary single-note cold-start diagnostic',models=models,pitches=sorted(set(range(48,85,3))|{76,77}),observed_role='note',observed_duration_quarters='1/2',meter=[4,4],observed_phase_quarters='0',attacks=96,limits='Synthetic15starts,13regular MIDI48..84step3plus76/77(E5/F5underC4=60). Not actual user-project replay, new heldout music or a unique correct-next-note test. No key/style/future target supplied. Same all-four-head argmax/physical mask; report coverage/stops with loop flags. No sampling knob, optimization or promotion.',source_training_sha256=sha(file.read_bytes()),installed=False)
 out=ROOT/'training/reports/work-contour-v139-cold-protocol.json'
 if args.verify:assert json.loads(out.read_text())==protocol
 else:
  assert not out.exists();out.write_text(json.dumps(protocol,indent=2)+'\n')
 spec=importlib.util.spec_from_file_location('stats_cold139',ROOT/'scripts/train-vocal-expansion-v128.py');stats=importlib.util.module_from_spec(spec);spec.loader.exec_module(stats)
 results=[]
 with torch.inference_mode():
  for entry in models:
   path=ROOT/entry['weight_path'];assert sha(path.read_bytes())==entry['weight_sha256'];model=RelativePitchCodeModel(len(p['durations']),len(p['waits']),'wide');model.load_state_dict(load_file(str(path)));model.eval();cases=[]
   for pitch in protocol['pitches']:
    row=dict(observed=[dict(role='note',pitch=pitch,written_duration_quarters='1/2')])
    result=rollout(model,row,[vector((4,4),'0')],dict(meter=(4,4),phase_quarters='0'),p['durations'],p['waits'],True,96)
    cases.append(dict(start_pitch=pitch,**result))
   result=dict(**entry,cases=cases,summary=stats.summary(cases));results.append(result);print('COLD',entry['seed'],entry['cell'],result['summary'],flush=True)
 totals={name:{key:sum(a['summary'][key] for a in results if a['cell']==name) for key in ('n','same24','cycles','directional24','bounds','full96','unknown_stops')} for name in ('position','balanced','position_contour','balanced_contour')}
 report=dict(protocol_sha256=sha(out.read_bytes()),results=results,totals=totals,optimizer_updates=0,installed=False)
 payload=json.dumps(report,sort_keys=True,separators=(',',':')).encode();archive=ROOT/'training/research-archives/work-contour-v139/cold-starts.json.gz';summary=ROOT/'training/reports/work-contour-v139-cold.json';compact=dict(protocol_sha256=sha(out.read_bytes()),results=[{k:v for k,v in a.items() if k!='cases'} for a in results],totals=totals,archive_path=str(archive.relative_to(ROOT)),uncompressed_sha256=sha(payload),optimizer_updates=0,installed=False)
 if args.verify:
  assert gzip.decompress(archive.read_bytes())==payload and json.loads(summary.read_text())==compact;print('ALL120COLD96REPLAYS EXACT',flush=True)
 else:
  assert not archive.exists() and not summary.exists();archive.write_bytes(gzip.compress(payload,mtime=0));summary.write_text(json.dumps(compact,indent=2)+'\n')
if __name__=='__main__':main()
