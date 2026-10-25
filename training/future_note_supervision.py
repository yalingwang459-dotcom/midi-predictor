"""Future-pitch TRAIN labels from observed within-source edges; never model inputs."""
from collections import defaultdict
import torch
from torch import nn
from .interval_note_model import unpack
from .exposure_note_model import ExposureNoteModel
from .temporal_note_model import TemporalNoteModel


def future_labels(rows,horizons=3):
 if horizons<1:raise ValueError('Invalid target horizon')
 successors=defaultdict(set);starts=[]
 for row in rows:
  notes,target=unpack(row);events=[*notes,target];times=[*row['source_context_onsets'],row['source_target_start']]
  if len(events)!=len(times):raise ValueError('Source onset alignment')
  nodes=[(row['song_id'],round(t,8),event[2]) for t,event in zip(times,events)]
  for a,b in zip(nodes,nodes[1:]):
   if a[1]>=b[1]:raise ValueError('Noncausal source edge')
   successors[a].add(b)
  starts.append(nodes[-1])
 labels=torch.full((len(rows),horizons),-100,dtype=torch.long)
 for i,node in enumerate(starts):
  for j in range(horizons):
   options=successors.get(node,set())
   if len(options)!=1:break
   node=next(iter(options));labels[i,j]=node[2]
 return labels,dict(source_rows=len(rows),unique_source_nodes=len(successors),conflicting_successors=sum(len(v)>1 for v in successors.values()),labels_per_horizon=[int((labels[:,i]!=-100).sum()) for i in range(horizons)],scope='Only edges observed within TRAINsource windows; stop at missing/ambiguous edge; no invented loops or held-out targets')


class FutureNoteModel(ExposureNoteModel):
 def __init__(self,state):
  super().__init__();self.load_state_dict(state,strict=True);self.future_heads=nn.ModuleList(nn.Linear(128,128) for _ in range(3))
 def forward(self,x,return_future=False):
  out,hidden=TemporalNoteModel.forward(self,x,return_hidden=True)
  return (out,[head(hidden) for head in self.future_heads]) if return_future else out
