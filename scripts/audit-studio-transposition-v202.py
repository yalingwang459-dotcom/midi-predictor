#!/usr/bin/env python3
"""Read-only transfer diagnostic; transformed development is never TRAIN."""
import sys,json
from pathlib import Path
import torch
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root));candidate='--candidate' in sys.argv;folder='studio-transposition-v202' if candidate else 'studio-corpus-v201'
from training.studio_task_learning import load_candidates,prepare_line,source_scores
from training.capacity_studio_model import CapacityStudioModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import runtime_window_notes,midi_note_history
torch.set_num_threads(1);train,dev,_=load_candidates(root);vocab=json.loads((root/'training/reports/studio-corpus-v201-protocol.json').read_text())['vocab'];works={};report=[]
for line in train:prepare_line(line,vocab);works.setdefault(line['work'],[]).append(line)
for seed in (17,29):
 model=CapacityStudioModel(len(vocab['durations']),len(vocab['waits']),len(vocab['deltas']),48);model.load_state_dict(torch.load(root/f'training/research-archives/{folder}/seed-{seed}-1024.pt',weights_only=False)['model']);model.eval()
 with torch.no_grad():
  scores={work:source_scores(model,lines) for work,lines in works.items()};shifted=[]
  for shift in (-12,-5,0,5,12):
   prepared=[];truth=[]
   for i,t in enumerate(dev['targets']):
    notes,_=runtime_window_notes(dev['notes'],i,4,dev['meter'])
    if not all(0<=n['pitch']+shift<=127 for n in notes) or not 0<=t['pitch']+shift<=127:continue
    for n in notes:n['pitch']+=shift
    prepared.append(prepare_history(midi_note_history(notes,dev['meter'])));truth.append(t['pitch_interval']+127)
   z=query_histories(model,prepared)[0];target=torch.tensor(truth);shifted.append(dict(shift=shift,positions=len(truth),accuracy=float((z.argmax(-1)==target).float().mean()),CE=float(torch.nn.functional.cross_entropy(z,target))))
 report.append(dict(seed=seed,train_works=scores,development_transpositions=shifted));print(json.dumps(report[-1]),flush=True)
(root/('training/reports/studio-transposition-v202-candidate-diagnostic.json' if candidate else 'training/reports/studio-transposition-v202-diagnostic.json')).write_text(json.dumps(dict(scope='Read-only TRAIN per-work and transformed historically reused development; transformed variants are correlated diagnostic queries, not independent test music or acceptance scores.',results=report),indent=2)+'\n')
