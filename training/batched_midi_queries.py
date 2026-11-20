"""Training-only batching of exact runtime MIDI histories; no decoder changes."""
import torch
from torch.nn.utils.rnn import pad_sequence,pack_padded_sequence
from .persistent_attack_memory import completed_features
from .visible_current_note import visible_vector

def prepare_history(history):
 return dict(sequence=completed_features(history),visible=visible_vector(history[-1]))

def query_histories(model,prepared):
 if not prepared:raise ValueError('Empty history batch')
 lengths=[len(p['sequence']['pitch']) for p in prepared]
 combined={key:torch.cat([p['sequence'][key] for p in prepared]) for key in ('pitch','role','timing')}
 embedded=model.embed(combined);rows=[]
 for x,p in zip(embedded.split(lengths),prepared):
  x=x.clone();x[-1,31:33]=0;x[-1,33:35]=x.new_tensor(p['visible']);rows.append(x)
 padded=pad_sequence(rows,batch_first=True);packed=pack_padded_sequence(padded,lengths,batch_first=True,enforce_sorted=False);_,state=model.rnn(packed)
 return [head(state[-1]) for head in model.heads]
