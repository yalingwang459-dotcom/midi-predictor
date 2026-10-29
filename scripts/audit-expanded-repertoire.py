#!/usr/bin/env python3
"""Reproduce final stored feedback trajectories and checkpoint provenance."""
import hashlib,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.capacity_note_model import CapacityNoteModel
from training.indexed_note_data import IndexedNotes
ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('experiment',Path(__file__).with_name('train-expanded-repertoire.py'));experiment=importlib.util.module_from_spec(spec);spec.loader.exec_module(experiment)

def main():
 torch.set_num_threads(1);report=json.loads((ROOT/'training/reports/expanded-repertoire-v46-evaluation.json').read_text());folder=ROOT/'training/data/repertoire-cleared-personal-v45';manifest=json.loads((folder/'manifest.json').read_text());index=IndexedNotes(folder/'validation.jsonl',manifest['files']['validation.jsonl']);fixed=json.loads((ROOT/'training/runs/expanded-repertoire-v46/frozen-prompts.json').read_text());assert fixed==experiment.prompts(index)
 assert experiment.sha(ROOT/'training/REPERTOIRE-TRAINING-PERSONAL-V46.md')==report['protocol_sha256']
 assert experiment.sha(folder/'test.jsonl')==manifest['files']['test.jsonl']
 ids=[i for i,meta in enumerate(index.meta) if meta[2]==1];repeat=0
 for start in range(0,len(ids),128):
  _,targets,*_=index.batch(ids[start:start+128]);repeat+=int((targets[:,0]==127).sum())
 baseline=dict(one_note_context_examples=len(ids),source_next_pitch_equals_last=repeat,source_repeat_rate=repeat/len(ids),scope='Source context length1 includes segmentation resets, not only song beginnings; descriptive baseline, no optimizer update.')
 (ROOT/'training/reports/expanded-repertoire-v46-one-note-context.json').write_text(json.dumps(baseline,indent=2)+'\n')
 checks=[]
 for item in report['results']:
  seed,arm=item['seed'],item['arm'];p=ROOT/f'training/runs/expanded-repertoire-v46/{seed}-{arm}.pt';state=torch.load(p,weights_only=True)
  assert state['updates']==512 and state['seed']==seed and state['arm']==arm and state['initial_sha256']==report['initial_sha256'] and state['protocol_sha256']==report['protocol_sha256']
  m=CapacityNoteModel(160);m.load_state_dict(state['model'],strict=True);m.eval()
  for prompt in item['new_raw'][:3]:assert experiment.rollout(m,index.row(prompt['index']))==prompt['result']
  checks.append(dict(seed=seed,arm=arm,checkpoint_sha256=experiment.sha(p),updates=512,reproduced_trajectories=3))
 assert len(checks)==6 and report['total_optimizer_updates']==sum(c['updates'] for c in checks)
 out=dict(checkpoints=checks,frozen_source_prompts_reproduced=True,protocol_hash_matches=True,new_test_file_unchanged_and_not_inferred=True,optimizer_updates=3072,scope='Stored final weight provenance and raw greedy trajectory reproduction. Not musicality, Mac latency, or full fuzzy source isolation certification.')
 (ROOT/'training/reports/expanded-repertoire-v46-integrity.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
