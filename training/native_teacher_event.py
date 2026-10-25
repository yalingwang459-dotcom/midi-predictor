"""Verified full model's native one-event greedy decoder. No repetition correction."""
import torch
from transformers import DynamicCache


def next_native_event(engine,events,quarter,last_end):
 tok=engine.tokenizer;context=[[tok.bos_id]+[tok.pad_id]*(tok.max_token_seq-1)]
 for event in events:
  encoded=tok.event2tokens(event)
  if not encoded:raise ValueError('Unrepresentable observed native event')
  context.append(encoded)
 with torch.inference_mode():
  hidden=engine.model(torch.tensor([context],dtype=torch.long,device=engine.device))[:,-1];cache=DynamicCache();sequence=[];a={}
  for name in ('event',*tok.events['note']):
   inp=None if not sequence else torch.tensor([[sequence[-1]]],dtype=torch.long,device=engine.device)
   z=engine.model.forward_token(hidden if not sequence else None,inp,cache=cache)[0,-1]
   if name=='event':allowed=[tok.event_ids['note']]
   else:
    if name=='time1':values=range(last_end//16-quarter,min(127,(last_end+32)//16-quarter)+1)
    elif name=='time2':
     base=(quarter+a['time1'])*16;values=range(max(0,last_end-base),min(15,last_end+32-base)+1)
    elif name=='track':values=[1]
    elif name=='channel':values=[0]
    elif name=='pitch':values=range(128)
    elif name=='velocity':values=range(1,128)
    elif name=='duration':values=range(1,65)
    else:raise ValueError('Unexpected note attribute')
    allowed=[tok.parameter_ids[name][v] for v in values]
   if not allowed:raise ValueError('No legal event attribute')
   chosen=allowed[int(z[allowed].argmax())];sequence.append(chosen)
   if name!='event':a[name]=chosen-tok.parameter_ids[name][0]
 event=['note',*[a[n] for n in tok.events['note']]];new_quarter=quarter+a['time1'];onset=new_quarter*16+a['time2']
 return event,new_quarter,onset+a['duration'],(onset,0,a['pitch'],a['duration'],a['velocity'])
