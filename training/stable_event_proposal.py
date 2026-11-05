"""Research one-note proposal: exact model distribution, stable observed-prefix seed."""
import hashlib,json
import torch
from .temporal_note_model import features
from .decoder_probe import event_choices

VERSION='stable-event-distribution-v1'

def prefix_seed(notes,timing,seed):
 payload=json.dumps([VERSION,int(seed),notes,timing],separators=(',',':'),allow_nan=False).encode();digest=hashlib.sha256(payload).hexdigest()
 return int(digest[:16],16)%(2**63-1),digest

@torch.inference_mode()
def propose(model,notes,timing,seed=0):
 if model.training:raise ValueError('Research inference requires eval mode')
 if not notes or len(notes)!=len(timing):raise ValueError('Invalid observed context')
 if any(not (0<=n[2]<=127 and 1<=n[3]<=768 and 1<=n[4]<=127) for n in notes):raise ValueError('Invalid MIDI context')
 if any(b[0]<a[0]+a[3] for a,b in zip(notes,notes[1:])):raise ValueError('Overlapping source context')
 local_seed,digest=prefix_seed(notes,timing,seed);g=torch.Generator().manual_seed(local_seed);z=model(torch.tensor([features(notes,timing,64)]));pitch,gap,duration,velocity=event_choices(z,'event_sample',g);note=(notes[-1][0]+notes[-1][3]+gap,0,pitch,duration,velocity);probs=torch.softmax(z[0][0],dim=-1);top=torch.topk(probs,5)
 return note,dict(decoder=VERSION,context_sha256=digest,selected_pitch_probability=float(probs[pitch]),pitch_candidates=[dict(pitch=int(p),probability=float(v)) for v,p in zip(top.values,top.indices)],weights_updated=False,source_memory_used=False,scope='Exact model distribution at temperature1; valid duration/rest conditioning only. Stable suggestion until observed context changes. No musicality certification.')
